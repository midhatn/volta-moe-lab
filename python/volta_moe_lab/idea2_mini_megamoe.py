"""Idea 2: Volta Mini-MegaMoE (On-GPU LLEP Planner + Dual-Stream & Persistent Split-SM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .config import LabTopologyConfig
from .idea1_roofline import unpack_w4a16
from .native_lib import ExpertRoutePlanC, VML_MAX_FOREIGN_SLOTS, VoltaMoeNative


@dataclass
class PyRoutePlan:
    world_size: int
    num_experts: int
    capacity_per_rank: int
    expert_total_load: List[int]
    home_tokens: List[int]
    rank_total_load: List[int]
    # Per helper rank: list of (expert_id, src_rank, tok_offset, tok_count, relay_parent)
    foreign_slots: Dict[int, List[Tuple[int, int, int, int, int]]]


def plan_llep_reference(
    count_matrix: List[List[int]],
    topo: LabTopologyConfig,
) -> PyRoutePlan:
    """Exact CPU mirror of volta_llep_plan_kernel (for simulation & numerical parity)."""
    world_size = len(count_matrix)
    num_experts = len(count_matrix[0])
    expert_load = [sum(count_matrix[r][e] for r in range(world_size)) for e in range(num_experts)]
    total = sum(expert_load)
    avg = (total + world_size - 1) // max(1, world_size)
    cap = max(1, int(avg * topo.capacity_factor))

    home_tokens = [0] * num_experts
    rank_load = [0] * world_size
    foreign_slots: Dict[int, List[Tuple[int, int, int, int, int]]] = {r: [] for r in range(world_size)}
    exp_per_rank = (num_experts + world_size - 1) // max(1, world_size)

    order = sorted(range(num_experts), key=lambda e: (-expert_load[e], e))
    for e in order:
        load_e = expert_load[e]
        if load_e <= 0:
            continue
        home = e // exp_per_rank
        room_home = max(0, cap - rank_load[home])
        keep = min(load_e, room_home)
        rest = load_e - keep
        if 0 < rest < topo.min_spill_tokens:
            keep += rest
            rest = 0
        home_tokens[e] = keep
        rank_load[home] += keep
        cursor = keep
        first_helper = -1

        while rest > 0:
            if rest < topo.min_spill_tokens:
                home_tokens[e] += rest
                rank_load[home] += rest
                rest = 0
                break
            best_h = -1
            best_parent = -1
            best_load = 1 << 30
            home_nbrs = set(topo.adjacency_1hop.get(home, []))
            for h in range(world_size):
                if h == home or len(foreign_slots[h]) >= topo.shared_foreign_slots:
                    continue
                if rank_load[h] >= cap:
                    continue
                parent = -1
                if h not in home_nbrs:
                    if topo.max_relay_hops < 2 or first_helper < 0:
                        continue
                    if h not in topo.adjacency_1hop.get(first_helper, []):
                        continue
                    parent = first_helper
                if rank_load[h] < best_load:
                    best_load = rank_load[h]
                    best_h = h
                    best_parent = parent

            if best_h < 0:
                home_tokens[e] += rest
                rank_load[home] += rest
                rest = 0
                break

            room_h = cap - rank_load[best_h]
            chunk = min(rest, room_h)
            if chunk < topo.min_spill_tokens <= rest and room_h >= topo.min_spill_tokens:
                chunk = topo.min_spill_tokens
            if chunk <= 0:
                home_tokens[e] += rest
                rank_load[home] += rest
                rest = 0
                break

            foreign_slots[best_h].append((e, home, cursor, chunk, best_parent))
            rank_load[best_h] += chunk
            if first_helper < 0 and best_parent < 0:
                first_helper = best_h
            cursor += chunk
            rest -= chunk

    return PyRoutePlan(
        world_size=world_size,
        num_experts=num_experts,
        capacity_per_rank=cap,
        expert_total_load=expert_load,
        home_tokens=home_tokens,
        rank_total_load=rank_load,
        foreign_slots=foreign_slots,
    )


class VoltaMiniMegaMoERunner:
    """Executes Option A (Dual-Stream Overlap) and Option B (Persistent Split-SM Megakernel)."""

    def __init__(self, native: VoltaMoeNative, topo: LabTopologyConfig) -> None:
        self.native = native
        self.topo = topo
        self.topo_c = topo.to_c_struct()

    def build_plan_on_gpu(
        self,
        local_count_table,
        local_count_flags,
        plan_buf,
        epoch: int,
        stream=None,
    ) -> None:
        num_experts = int(local_count_table.shape[1])
        self.native.llep_plan(
            world_size=self.topo.world_size,
            num_experts=num_experts,
            num_foreign_slots=min(self.topo.shared_foreign_slots, VML_MAX_FOREIGN_SLOTS),
            min_spill_tokens=self.topo.min_spill_tokens,
            capacity_factor=self.topo.capacity_factor,
            local_count_table=local_count_table,
            local_count_flags=local_count_flags,
            epoch=epoch,
            topo=self.topo_c,
            plan_out=plan_buf,
            stream=stream,
        )

    def run_dual_stream_overlap(
        self,
        my_rank: int,
        plan_buf,
        A_native,
        native_ids,
        native_offsets,
        native_counts,
        local_wq,
        local_scales,
        local_zeros,
        C_native,
        A_foreign,
        foreign_slot_ids,
        foreign_offsets,
        foreign_counts,
        local_foreign_wq,
        local_foreign_scales,
        local_foreign_zeros,
        C_foreign,
        peer_foreign_wq,
        peer_foreign_scales,
        peer_foreign_zeros,
        local_slot_ready_flags,
        peer_slot_ready_flags,
        experts_per_rank: int,
        N: int,
        K: int,
        group_size: int,
        epoch: int,
        compute_stream,
        copy_stream,
    ) -> None:
        wq_bytes = int(local_wq[0].numel() * local_wq.element_size())
        sc_bytes = int(local_scales[0].numel() * local_scales.element_size())

        # Copy stream pushes lent weights + sets .sys READY flag in parallel with native expert compute
        self.native.push_foreign_weights_p2p(
            my_rank=my_rank,
            plan_buf=plan_buf,
            local_wq=local_wq,
            local_scales=local_scales,
            local_zeros=local_zeros,
            peer_foreign_wq=peer_foreign_wq,
            peer_foreign_scales=peer_foreign_scales,
            peer_foreign_zeros=peer_foreign_zeros,
            peer_slot_ready_flags=peer_slot_ready_flags,
            experts_per_rank=experts_per_rank,
            wq_bytes_per_expert=wq_bytes,
            sc_bytes_per_expert=sc_bytes,
            epoch=epoch,
            stream=copy_stream,
        )

        # Compute stream runs native experts first
        self.native.w4a16_grouped_gemm_fp16(
            A_native, local_wq, local_scales, local_zeros, C_native,
            native_ids, native_offsets, native_counts,
            num_active_slots=experts_per_rank, N=N, K=K, group_size=group_size,
            stream=compute_stream,
        )

        # Wait on .sys READY flags only right before executing borrowed slots
        self.native.wait_foreign_slot(
            local_slot_ready_flags=local_slot_ready_flags,
            plan_buf=plan_buf,
            my_rank=my_rank,
            epoch=epoch,
            stream=compute_stream,
        )
        self.native.w4a16_grouped_gemm_fp16(
            A_foreign, local_foreign_wq, local_foreign_scales, local_foreign_zeros, C_foreign,
            foreign_slot_ids, foreign_offsets, foreign_counts,
            num_active_slots=self.topo.shared_foreign_slots, N=N, K=K, group_size=group_size,
            stream=compute_stream,
        )

    def run_persistent_split_sm(
        self,
        my_rank: int,
        epoch: int,
        plan_buf,
        A_native,
        native_offsets,
        native_counts,
        local_wq,
        local_scales,
        local_zeros,
        C_native,
        A_foreign,
        local_foreign_wq,
        local_foreign_scales,
        local_foreign_zeros,
        C_foreign,
        peer_foreign_wq,
        peer_foreign_scales,
        peer_foreign_zeros,
        local_slot_ready_flags,
        peer_slot_ready_flags,
        tile_work_counters,
        experts_per_rank: int,
        N: int,
        K: int,
        group_size: int = 128,
        stream=None,
    ) -> None:
        self.native.persistent_split_sm_megamoe(
            my_rank=my_rank,
            total_sms=self.topo.sm_count,
            num_comm_sms=self.topo.comm_sms,
            epoch=epoch,
            plan_buf=plan_buf,
            A_native=A_native,
            native_offsets=native_offsets,
            native_counts=native_counts,
            local_wq=local_wq,
            local_scales=local_scales,
            local_zeros=local_zeros,
            C_native=C_native,
            A_foreign=A_foreign,
            local_foreign_wq=local_foreign_wq,
            local_foreign_scales=local_foreign_scales,
            local_foreign_zeros=local_foreign_zeros,
            C_foreign=C_foreign,
            peer_foreign_wq=peer_foreign_wq,
            peer_foreign_scales=peer_foreign_scales,
            peer_foreign_zeros=peer_foreign_zeros,
            local_slot_ready_flags=local_slot_ready_flags,
            peer_slot_ready_flags=peer_slot_ready_flags,
            tile_work_counters=tile_work_counters,
            experts_per_rank=experts_per_rank,
            N=N,
            K=K,
            group_size=group_size,
            stream=stream,
        )


def reference_w4a16_linear_fp16(A, packed_wq, scales, zeros, group_size: int = 128):
    """Exact PyTorch FP32-accumulated reference matching w4a16_sm70_gemm.cuh."""
    import torch

    w_dq = unpack_w4a16(packed_wq, scales, zeros, group_size=group_size)
    return torch.matmul(A.float(), w_dq.float().t()).to(torch.float16)
