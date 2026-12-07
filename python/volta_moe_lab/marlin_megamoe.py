# SPDX-License-Identifier: Apache-2.0
"""Option 1: MarlinOptionAMegaMoELayer — GPU LLEP + Shared Foreign Slots + Option A Dual-Stream over 1Cat-vLLM sm_70 Marlin."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .config import LabTopologyConfig
from .native_lib import ExpertRoutePlanC, VML_MAX_FOREIGN_SLOTS, VoltaMoeNative

VALID_P2P_BACKENDS: Tuple[str, ...] = ("sm_kernel", "ce_async")


def validate_p2p_backend(p2p_backend: str) -> str:
    """Validate Option A P2P weight-transfer backend (`sm_kernel` or `ce_async`)."""
    if p2p_backend not in VALID_P2P_BACKENDS:
        raise ValueError(
            f"Unsupported p2p_backend={p2p_backend!r}; expected one of {VALID_P2P_BACKENDS}"
        )
    return p2p_backend


def build_ce_async_p2p_copy_plan(
    plan: Any,
    world_size: int,
    experts_per_rank: int,
) -> List[Tuple[int, int, int, int]]:
    """Build `(src_rank, local_eid, dst_rank, dst_slot)` copy tuples from an `ExpertRoutePlanC`.

    Used by `p2p_backend='ce_async'` to drive hardware Copy Engine `cudaMemcpyPeerAsync`
    with 0% SM contention instead of SM-based warp copy kernels.
    """
    if world_size <= 0 or experts_per_rank <= 0:
        raise ValueError(
            f"world_size ({world_size}) and experts_per_rank ({experts_per_rank}) must be positive"
        )
    total_experts = world_size * experts_per_rank
    ops: List[Tuple[int, int, int, int]] = []
    for dst in range(world_size):
        used = int(plan.foreign_used[dst])
        for slot in range(used):
            eid = int(plan.foreign_expert_id[dst][slot])
            if eid < 0:
                continue
            if eid >= total_experts:
                raise ValueError(f"Foreign expert id {eid} out of range [0, {total_experts})")
            raw_src = int(plan.foreign_src_rank[dst][slot])
            src = raw_src if 0 <= raw_src < world_size else (eid // experts_per_rank)
            local_eid = eid - src * experts_per_rank
            if not (0 <= local_eid < experts_per_rank):
                src = eid // experts_per_rank
                local_eid = eid - src * experts_per_rank
            ops.append((src, local_eid, dst, slot))
    return ops


def _import_vllm_marlin():
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_make_workspace_new,
        marlin_permute_scales,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
    from vllm.scalar_type import scalar_types
    return fused_marlin_moe, marlin_make_workspace_new, marlin_quantize, marlin_permute_scales, scalar_types


@dataclass
class MarlinExpertBank:
    """Stacked Marlin uint4b8 weights for one rank or one expert tier."""

    w1_q: object      # [E, K//16, 4*I] int32
    w1_s: object      # [E, K//gs, 2*I] float16
    w2_q: object      # [E, I//16, 2*K] int32
    w2_s: object      # [E, I//gs, K] float16
    hidden: int
    intermediate: int
    group_size: int = 128

    @property
    def num_experts(self) -> int:
        return int(self.w1_q.shape[0])

    @property
    def w1_q_bytes_per_expert(self) -> int:
        return int(self.w1_q[0].numel() * self.w1_q.element_size())

    @property
    def w1_s_bytes_per_expert(self) -> int:
        return int(self.w1_s[0].numel() * self.w1_s.element_size())

    @property
    def w2_q_bytes_per_expert(self) -> int:
        return int(self.w2_q[0].numel() * self.w2_q.element_size())

    @property
    def w2_s_bytes_per_expert(self) -> int:
        return int(self.w2_s[0].numel() * self.w2_s.element_size())

    @property
    def bytes_per_expert(self) -> int:
        return (
            self.w1_q_bytes_per_expert
            + self.w1_s_bytes_per_expert
            + self.w2_q_bytes_per_expert
            + self.w2_s_bytes_per_expert
        )


def quantize_experts_to_marlin_u4b8(
    w1_fp16,
    w2_fp16,
    group_size: int = 128,
) -> MarlinExpertBank:
    """Quantize [E, 2*I, H] and [E, H, I] FP16 SwiGLU experts into 1Cat-vLLM sm_70 Marlin uint4b8 layout.

    Uses `ops.gptq_marlin_repack` + `marlin_permute_scales` (matching the native `sm_70`
    `fused_marlin_moe` layout; `marlin_utils_test.marlin_quantize` applies the `sm_80+`
    Python permutation which diverges on Volta `sm_70`).
    """
    import torch

    _, _, marlin_quantize, marlin_permute_scales, scalar_types = _import_vllm_marlin()
    num_exp, two_i, hidden = w1_fp16.shape
    intermediate = two_i // 2
    assert w2_fp16.shape == (num_exp, hidden, intermediate)

    use_repack = False
    try:
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            gptq_pack,
            gptq_quantize_weights,
        )
        use_repack = hasattr(ops, "gptq_marlin_repack")
    except ImportError:
        use_repack = False

    w1_q_l, w1_s_l, w2_q_l, w2_s_l = [], [], [], []
    if use_repack:
        empty_perm = torch.empty(0, dtype=torch.int32, device=w1_fp16.device)
        for i in range(num_exp):
            _, q1_raw, s1_raw, _, _ = gptq_quantize_weights(
                w1_fp16[i].t().contiguous(), scalar_types.uint4b8, group_size, False,
            )
            p1 = gptq_pack(q1_raw, 4, hidden, two_i)
            q1 = ops.gptq_marlin_repack(p1, empty_perm, hidden, two_i, 4)
            s1 = marlin_permute_scales(s1_raw, hidden, two_i, group_size)

            _, q2_raw, s2_raw, _, _ = gptq_quantize_weights(
                w2_fp16[i].t().contiguous(), scalar_types.uint4b8, group_size, False,
            )
            p2 = gptq_pack(q2_raw, 4, intermediate, hidden)
            q2 = ops.gptq_marlin_repack(p2, empty_perm, intermediate, hidden, 4)
            s2 = marlin_permute_scales(s2_raw, intermediate, hidden, group_size)

            w1_q_l.append(q1)
            w1_s_l.append(s1)
            w2_q_l.append(q2)
            w2_s_l.append(s2)
    else:
        for i in range(num_exp):
            _, q1, s1, _, _, _ = marlin_quantize(
                w1_fp16[i].t().contiguous(), scalar_types.uint4b8, group_size, False,
            )
            _, q2, s2, _, _, _ = marlin_quantize(
                w2_fp16[i].t().contiguous(), scalar_types.uint4b8, group_size, False,
            )
            w1_q_l.append(q1)
            w1_s_l.append(s1)
            w2_q_l.append(q2)
            w2_s_l.append(s2)

    return MarlinExpertBank(
        w1_q=torch.stack(w1_q_l).contiguous(),
        w1_s=torch.stack(w1_s_l).contiguous(),
        w2_q=torch.stack(w2_q_l).contiguous(),
        w2_s=torch.stack(w2_s_l).contiguous(),
        hidden=hidden,
        intermediate=intermediate,
        group_size=group_size,
    )


def marlin_expert_shapes(hidden: int, intermediate: int, group_size: int = 128) -> dict:
    return {
        "w1_q": (hidden // 16, 4 * intermediate),
        "w1_s": (hidden // group_size, 2 * intermediate),
        "w2_q": (intermediate // 16, 2 * hidden),
        "w2_s": (intermediate // group_size, hidden),
    }


class MarlinSharedForeignSlotPool:
    """Double-buffered fixed-address P2P pool storing 4-tensor Marlin uint4b8 experts.

    Reuses 2 banks across all MoE layers (CUDA Graph & static P2P safe).
    """

    def __init__(
        self,
        device_id: int,
        num_slots: int,
        hidden: int,
        intermediate: int,
        group_size: int = 128,
        num_banks: int = 2,
        native: Optional[VoltaMoeNative] = None,
    ) -> None:
        import torch

        assert num_banks >= 2
        assert 1 <= num_slots <= VML_MAX_FOREIGN_SLOTS
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")
        self.num_slots = num_slots
        self.num_banks = num_banks
        self.hidden = hidden
        self.intermediate = intermediate
        self.group_size = group_size
        self.native = native

        shapes = marlin_expert_shapes(hidden, intermediate, group_size)
        self.w1_q_banks = [
            torch.empty((num_slots, *shapes["w1_q"]), dtype=torch.int32, device=self.device)
            for _ in range(num_banks)
        ]
        self.w1_s_banks = [
            torch.empty((num_slots, *shapes["w1_s"]), dtype=torch.float16, device=self.device)
            for _ in range(num_banks)
        ]
        self.w2_q_banks = [
            torch.empty((num_slots, *shapes["w2_q"]), dtype=torch.int32, device=self.device)
            for _ in range(num_banks)
        ]
        self.w2_s_banks = [
            torch.empty((num_slots, *shapes["w2_s"]), dtype=torch.float16, device=self.device)
            for _ in range(num_banks)
        ]
        self.ready_flags_banks = [
            torch.zeros((num_slots,), dtype=torch.int32, device=self.device)
            for _ in range(num_banks)
        ]
        self.tile_counters_banks = [
            torch.zeros((1 + VML_MAX_FOREIGN_SLOTS,), dtype=torch.int32, device=self.device)
            for _ in range(num_banks)
        ]
        self.last_epoch_per_bank: Dict[int, int] = {b: 0 for b in range(num_banks)}

    def bank_index(self, layer_id: int) -> int:
        return layer_id % self.num_banks

    def acquire_bank(self, layer_id: int, step_epoch: int, stream=None) -> tuple[int, dict]:
        b = self.bank_index(layer_id)
        prev_guard = self.last_epoch_per_bank[b]
        if self.native is not None and prev_guard > 0:
            self.native.prepare_shared_slot_bank(
                bank_ready_flags=self.ready_flags_banks[b],
                tile_work_counters=self.tile_counters_banks[b],
                num_slots=self.num_slots,
                prev_epoch_guard=prev_guard,
                stream=stream,
            )
        self.last_epoch_per_bank[b] = step_epoch
        return b, {
            "w1_q": self.w1_q_banks[b],
            "w1_s": self.w1_s_banks[b],
            "w2_q": self.w2_q_banks[b],
            "w2_s": self.w2_s_banks[b],
            "ready_flags": self.ready_flags_banks[b],
        }

    def memory_footprint_bytes(self) -> int:
        total = 0
        for b in range(self.num_banks):
            for t in (
                self.w1_q_banks[b], self.w1_s_banks[b],
                self.w2_q_banks[b], self.w2_s_banks[b],
                self.ready_flags_banks[b], self.tile_counters_banks[b],
            ):
                total += int(t.numel() * t.element_size())
        return total


def _run_marlin_expert_subset(
    hidden_states,
    bank_w1_q,
    bank_w1_s,
    bank_w2_q,
    bank_w2_s,
    topk_ids,
    topk_weights,
    workspace,
    global_num_experts: int,
    expert_map=None,
    out_buf=None,
):
    import torch

    fused_marlin_moe, _, _, _, scalar_types = _import_vllm_marlin()
    if hidden_states.shape[0] == 0:
        return torch.zeros_like(hidden_states)
    return fused_marlin_moe(
        hidden_states=hidden_states,
        w1=bank_w1_q,
        w2=bank_w2_q,
        bias1=None,
        bias2=None,
        w1_scale=bank_w1_s,
        w2_scale=bank_w2_s,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        quant_type_id=scalar_types.uint4b8.id,
        global_num_experts=global_num_experts,
        expert_map=expert_map,
        workspace=workspace,
        is_k_full=True,
        output=out_buf,
    )


class MarlinOptionAMegaMoELayer:
    """Multi-GPU Option A Dual-Stream Overlap MoE backed by 1Cat-vLLM sm_70 Marlin (37.8 TFLOPS)."""

    def __init__(
        self,
        native: VoltaMoeNative,
        topo: LabTopologyConfig,
        rank_banks: List[MarlinExpertBank],
        pools: List[MarlinSharedForeignSlotPool],
        p2p_backend: str = "sm_kernel",
    ) -> None:
        import torch

        self.p2p_backend = validate_p2p_backend(p2p_backend)
        _, marlin_make_workspace_new, _, _, _ = _import_vllm_marlin()
        self.native = native
        self.topo = topo
        self.topo_c = topo.to_c_struct()
        self.world_size = topo.world_size
        self.rank_banks = rank_banks
        self.pools = pools
        self.experts_per_rank = rank_banks[0].num_experts
        self.num_experts = self.world_size * self.experts_per_rank
        self.hidden = rank_banks[0].hidden
        self.intermediate = rank_banks[0].intermediate

        # Persistent P2P count tables, flags, plans, streams & Marlin workspaces per GPU
        self.count_tables = [
            torch.zeros((self.world_size, self.num_experts), dtype=torch.int32, device=f"cuda:{r}")
            for r in range(self.world_size)
        ]
        self.count_flags = [
            torch.zeros((self.world_size,), dtype=torch.int32, device=f"cuda:{r}")
            for r in range(self.world_size)
        ]
        self.table_ptrs = [
            torch.tensor([t.data_ptr() for t in self.count_tables], dtype=torch.int64, device=f"cuda:{r}")
            for r in range(self.world_size)
        ]
        self.flag_ptrs = [
            torch.tensor([f.data_ptr() for f in self.count_flags], dtype=torch.int64, device=f"cuda:{r}")
            for r in range(self.world_size)
        ]
        self.plan_bufs = [
            torch.zeros((ctypes.sizeof(ExpertRoutePlanC),), dtype=torch.uint8, device=f"cuda:{r}")
            for r in range(self.world_size)
        ]
        self.comp_streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(self.world_size)]
        self.copy_streams = [torch.cuda.Stream(device=f"cuda:{r}", priority=-1) for r in range(self.world_size)]
        self.workspaces = [
            marlin_make_workspace_new(torch.device(f"cuda:{r}"), 4)
            for r in range(self.world_size)
        ]

        # Precompute P2P pointer tables per bank
        self.bank_peer_ptrs = []
        for b in range(pools[0].num_banks):
            w1q_p = [pools[r].w1_q_banks[b] for r in range(self.world_size)]
            w1s_p = [pools[r].w1_s_banks[b] for r in range(self.world_size)]
            w2q_p = [pools[r].w2_q_banks[b] for r in range(self.world_size)]
            w2s_p = [pools[r].w2_s_banks[b] for r in range(self.world_size)]
            fl_p = [pools[r].ready_flags_banks[b] for r in range(self.world_size)]
            self.bank_peer_ptrs.append({
                "w1_q": [torch.tensor([t.data_ptr() for t in w1q_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "w1_s": [torch.tensor([t.data_ptr() for t in w1s_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "w2_q": [torch.tensor([t.data_ptr() for t in w2q_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "w2_s": [torch.tensor([t.data_ptr() for t in w2s_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "flags": [torch.tensor([t.data_ptr() for t in fl_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
            })
        self._epoch = 0
        self._bank_last_epoch = [0] * pools[0].num_banks
        self.last_p2p_stats: Dict[str, Any] = {}

    def next_epoch(self) -> int:
        self._epoch += 1
        return self._epoch

    def forward_static_unbalanced(
        self,
        xs: List[object],
        topk_ids_list: List[object],
        topk_weights_list: List[object],
    ) -> List[object]:
        """Reference static EP forward (all tokens routed only to owner rank, no weight replication)."""
        import torch

        # Gather routed pairs onto GPU 0 for simple cross-rank scatter/gather reference,
        # while executing each rank's experts purely on its own GPU (exposing full straggler wait).
        world = self.world_size
        epr = self.experts_per_rank
        outs = [torch.zeros_like(xs[r]) for r in range(world)]

        flat_x, flat_eid, flat_w, flat_rank, flat_tok = [], [], [], [], []
        for r in range(world):
            t_r, top_k = topk_ids_list[r].shape
            x_rep = xs[r].unsqueeze(1).expand(t_r, top_k, self.hidden).reshape(-1, self.hidden)
            flat_x.append(x_rep.to("cuda:0"))
            flat_eid.append(topk_ids_list[r].reshape(-1).to("cuda:0"))
            flat_w.append(topk_weights_list[r].reshape(-1).to("cuda:0"))
            flat_rank.append(torch.full((t_r * top_k,), r, dtype=torch.int64, device="cuda:0"))
            flat_tok.append(torch.arange(t_r, dtype=torch.int64, device="cuda:0").repeat_interleave(top_k))

        all_x = torch.cat(flat_x, dim=0)
        all_eid = torch.cat(flat_eid, dim=0)
        all_w = torch.cat(flat_w, dim=0)
        all_r = torch.cat(flat_rank, dim=0)
        all_t = torch.cat(flat_tok, dim=0)

        rank_results = []
        for owner in range(world):
            lo, hi = owner * epr, (owner + 1) * epr
            mask = (all_eid >= lo) & (all_eid < hi)
            if not bool(mask.any()):
                rank_results.append((None, None, None))
                continue
            x_o = all_x[mask].to(f"cuda:{owner}").contiguous()
            eid_o = (all_eid[mask] - lo).to(torch.int32).unsqueeze(1).to(f"cuda:{owner}").contiguous()
            w_o = all_w[mask].to(torch.float32).unsqueeze(1).to(f"cuda:{owner}").contiguous()
            bank = self.rank_banks[owner]
            with torch.cuda.device(owner):
                y_o = _run_marlin_expert_subset(
                    x_o, bank.w1_q, bank.w1_s, bank.w2_q, bank.w2_s,
                    eid_o, w_o, self.workspaces[owner], epr,
                )
            rank_results.append((y_o, all_r[mask], all_t[mask]))

        for r in range(world):
            torch.cuda.synchronize(r)

        for owner, (y_o, r_idx, t_idx) in enumerate(rank_results):
            if y_o is None:
                continue
            y_c = y_o.to("cuda:0")
            for dst in range(world):
                m_dst = r_idx == dst
                if bool(m_dst.any()):
                    outs[dst].index_add_(0, t_idx[m_dst].to(f"cuda:{dst}"), y_c[m_dst].to(f"cuda:{dst}"))
        for r in range(world):
            torch.cuda.synchronize(r)
        return outs

    def prepare_dispatch_metadata(
        self,
        xs: List[object],
        topk_ids_list: List[object],
        topk_weights_list: List[object],
        layer_id: int = 0,
    ) -> dict:
        """Compute GPU LLEP plan and pre-bucket native vs spilled tokens (separating routing setup from kernel bench)."""
        import torch

        epoch = self.next_epoch()
        world = self.world_size
        epr = self.experts_per_rank

        # 1. GPU count exchange + on-GPU LLEP planning
        lc_list = []
        for r in range(world):
            with torch.cuda.device(r):
                cur = torch.cuda.current_stream(r)
                lc = torch.bincount(topk_ids_list[r].reshape(-1).to(torch.int64), minlength=self.num_experts).to(torch.int32)
                self.comp_streams[r].wait_stream(cur)
                lc.record_stream(self.comp_streams[r])
                lc_list.append(lc)
                self.native.exchange_counts_p2p(
                    r, world, self.num_experts, lc, self.table_ptrs[r], self.flag_ptrs[r], epoch,
                    stream=self.comp_streams[r],
                )
        for r in range(world):
            with torch.cuda.device(r):
                self.native.llep_plan(
                    world, self.num_experts,
                    min(self.topo.shared_foreign_slots, VML_MAX_FOREIGN_SLOTS),
                    self.topo.min_spill_tokens, self.topo.capacity_factor,
                    self.count_tables[r], self.count_flags[r], epoch,
                    self.topo_c, self.plan_bufs[r], stream=self.comp_streams[r],
                )
        for r in range(world):
            self.comp_streams[r].synchronize()

        plan = ExpertRoutePlanC.from_buffer_copy(self.plan_bufs[0].cpu().numpy().tobytes())
        bank_idx = self.pools[0].bank_index(layer_id)

        # Build spill lookup: expert_id -> [(helper_rank, slot_idx, start_offset_in_expert, count)]
        spill_map: Dict[int, List[Tuple[int, int, int, int]]] = {}
        for h in range(world):
            for s in range(plan.foreign_used[h]):
                eid = int(plan.foreign_expert_id[h][s])
                off = int(plan.foreign_token_offset[h][s])
                cnt = int(plan.foreign_token_count[h][s])
                spill_map.setdefault(eid, []).append((h, s, off, cnt))

        # Flatten pairs on GPU 0 and partition into native[rank] vs foreign[rank]
        flat_x, flat_eid, flat_w, flat_rank, flat_tok = [], [], [], [], []
        for r in range(world):
            t_r, top_k = topk_ids_list[r].shape
            flat_x.append(xs[r].unsqueeze(1).expand(t_r, top_k, self.hidden).reshape(-1, self.hidden).to("cuda:0"))
            flat_eid.append(topk_ids_list[r].reshape(-1).to("cuda:0"))
            flat_w.append(topk_weights_list[r].reshape(-1).to("cuda:0"))
            flat_rank.append(torch.full((t_r * top_k,), r, dtype=torch.int64, device="cuda:0"))
            flat_tok.append(torch.arange(t_r, dtype=torch.int64, device="cuda:0").repeat_interleave(top_k))

        all_x = torch.cat(flat_x, dim=0)
        all_eid = torch.cat(flat_eid, dim=0)
        all_w = torch.cat(flat_w, dim=0)
        all_r = torch.cat(flat_rank, dim=0)
        all_t = torch.cat(flat_tok, dim=0)

        # Sort by expert ID so keeping first home_tokens[e] and spilling rest is exact O(1) slicing
        sort_idx = torch.argsort(all_eid, stable=True)
        s_eid = all_eid[sort_idx]
        counts_e = torch.bincount(s_eid.to(torch.int64), minlength=self.num_experts).tolist()
        offsets_e = [0]
        for c in counts_e[:-1]:
            offsets_e.append(offsets_e[-1] + c)

        nat_slices: List[List[object]] = [[] for _ in range(world)]
        nat_eids: List[List[object]] = [[] for _ in range(world)]
        for_slices: List[List[object]] = [[] for _ in range(world)]
        for_slots: List[List[object]] = [[] for _ in range(world)]

        for e in range(self.num_experts):
            cnt = counts_e[e]
            if cnt == 0:
                continue
            base = offsets_e[e]
            keep = min(cnt, int(plan.home_tokens[e]))
            owner = e // epr
            if keep > 0:
                sl = sort_idx[base : base + keep]
                nat_slices[owner].append(sl)
                nat_eids[owner].append(torch.full((keep,), e - owner * epr, dtype=torch.int32, device="cuda:0"))
            cursor = keep
            for helper, slot_idx, _off, f_cnt in spill_map.get(e, []):
                take = min(cnt - cursor, f_cnt)
                if take <= 0:
                    continue
                sl = sort_idx[base + cursor : base + cursor + take]
                for_slices[helper].append(sl)
                for_slots[helper].append(torch.full((take,), slot_idx, dtype=torch.int32, device="cuda:0"))
                cursor += take

        per_rank = []
        for r in range(world):
            dev = f"cuda:{r}"
            if nat_slices[r]:
                idx_n = torch.cat(nat_slices[r])
                x_n = all_x[idx_n].to(dev).contiguous()
                e_n = torch.cat(nat_eids[r]).unsqueeze(1).to(dev).contiguous()
                w_n = all_w[idx_n].to(torch.float32).unsqueeze(1).to(dev).contiguous()
                r_n = all_r[idx_n]
                t_n = all_t[idx_n]
            else:
                x_n = torch.empty((0, self.hidden), dtype=xs[r].dtype, device=dev)
                e_n = torch.empty((0, 1), dtype=torch.int32, device=dev)
                w_n = torch.empty((0, 1), dtype=torch.float32, device=dev)
                r_n = torch.empty((0,), dtype=torch.int64, device="cuda:0")
                t_n = torch.empty((0,), dtype=torch.int64, device="cuda:0")

            if for_slices[r]:
                idx_f = torch.cat(for_slices[r])
                x_f = all_x[idx_f].to(dev).contiguous()
                s_f = torch.cat(for_slots[r]).unsqueeze(1).to(dev).contiguous()
                w_f = all_w[idx_f].to(torch.float32).unsqueeze(1).to(dev).contiguous()
                r_f = all_r[idx_f]
                t_f = all_t[idx_f]
            else:
                x_f = torch.empty((0, self.hidden), dtype=xs[r].dtype, device=dev)
                s_f = torch.empty((0, 1), dtype=torch.int32, device=dev)
                w_f = torch.empty((0, 1), dtype=torch.float32, device=dev)
                r_f = torch.empty((0,), dtype=torch.int64, device="cuda:0")
                t_f = torch.empty((0,), dtype=torch.int64, device="cuda:0")

            per_rank.append({
                "x_nat": x_n, "eid_nat": e_n, "w_nat": w_n, "r_nat": r_n, "t_nat": t_n,
                "x_for": x_f, "slot_for": s_f, "w_for": w_f, "r_for": r_f, "t_for": t_f,
            })

        for r in range(world):
            torch.cuda.synchronize(r)

        return {
            "epoch": epoch,
            "layer_id": layer_id,
            "bank_idx": bank_idx,
            "plan": plan,
            "per_rank": per_rank,
            "T_list": [int(x.shape[0]) for x in xs],
        }

    def execute_option_a_compute(
        self,
        prepared: dict,
        epoch_override: int | None = None,
        include_combine: bool = True,
        p2p_backend: Optional[str] = None,
    ) -> List[object]:
        """Run Option A Dual-Stream P2P Marlin push overlapped behind native Marlin compute, then borrowed Marlin.

        Args:
            p2p_backend: Optional override for weight transfer engine:
                - `"sm_kernel"` (default): `volta_push_marlin_expert_p2p_kernel` + `.sys` flags (~120.0 GB/s).
                - `"ce_async"`: Dedicated high-priority stream `dst.copy_(src, non_blocking=True)`
                  (`cudaMemcpyPeerAsync` on hardware Copy Engine, ~138.9 GB/s, 0% SM contention).
        """
        import torch

        backend = validate_p2p_backend(self.p2p_backend if p2p_backend is None else p2p_backend)
        world = self.world_size
        epr = self.experts_per_rank
        bank_idx = prepared["bank_idx"]
        if epoch_override is not None:
            epoch = int(epoch_override)
            if epoch <= self._bank_last_epoch[bank_idx]:
                raise ValueError(
                    f"Non-monotonic epoch {epoch} <= last bank {bank_idx} epoch {self._bank_last_epoch[bank_idx]}"
                )
            self._epoch = max(self._epoch, epoch)
        else:
            epoch = int(prepared["epoch"])
            if epoch <= self._bank_last_epoch[bank_idx]:
                epoch = self.next_epoch()
        self._bank_last_epoch[bank_idx] = epoch
        ptrs = self.bank_peer_ptrs[bank_idx]
        num_slots = self.pools[0].num_slots

        cur_evs: List[object] = []
        for r in range(world):
            with torch.cuda.device(r):
                cur = torch.cuda.current_stream(r)
                self.copy_streams[r].wait_stream(cur)
                self.comp_streams[r].wait_stream(cur)
                ev = torch.cuda.Event()
                ev.record(cur)
                cur_evs.append(ev)

        # 1. Launch high-priority copy_stream to push lent 4-tensor Marlin experts
        copy_plan = build_ce_async_p2p_copy_plan(prepared["plan"], world, epr)
        ce_dst_events: List[List[object]] = [[] for _ in range(world)]
        if backend == "sm_kernel":
            for r in range(world):
                bank = self.rank_banks[r]
                with torch.cuda.device(r):
                    self.native.push_marlin_expert_p2p(
                        my_rank=r,
                        plan_buf=self.plan_bufs[r],
                        local_w1_q=bank.w1_q,
                        local_w1_s=bank.w1_s,
                        local_w2_q=bank.w2_q,
                        local_w2_s=bank.w2_s,
                        peer_foreign_w1_q=ptrs["w1_q"][r],
                        peer_foreign_w1_s=ptrs["w1_s"][r],
                        peer_foreign_w2_q=ptrs["w2_q"][r],
                        peer_foreign_w2_s=ptrs["w2_s"][r],
                        peer_slot_ready_flags=ptrs["flags"][r],
                        experts_per_rank=epr,
                        w1_q_bytes=bank.w1_q_bytes_per_expert,
                        w1_s_bytes=bank.w1_s_bytes_per_expert,
                        w2_q_bytes=bank.w2_q_bytes_per_expert,
                        w2_s_bytes=bank.w2_s_bytes_per_expert,
                        epoch=epoch,
                        stream=self.copy_streams[r],
                    )
        else:
            # Hardware Copy Engine async peer DMA (cudaMemcpyPeerAsync, 0% SM contention).
            ops_by_src: Dict[int, List[Tuple[int, int, int]]] = {}
            for src, local_eid, dst, dst_slot in copy_plan:
                ops_by_src.setdefault(src, []).append((local_eid, dst, dst_slot))
            for src, src_ops in ops_by_src.items():
                src_bank = self.rank_banks[src]
                touched_dsts = sorted({dst for _le, dst, _ds in src_ops})
                with torch.cuda.device(src):
                    cs = self.copy_streams[src]
                    for dst in touched_dsts:
                        if dst != src:
                            cs.wait_event(cur_evs[dst])
                    with torch.cuda.stream(cs):
                        for local_eid, dst, dst_slot in src_ops:
                            dst_pool = self.pools[dst]
                            dst_pool.w1_q_banks[bank_idx][dst_slot].copy_(
                                src_bank.w1_q[local_eid], non_blocking=True
                            )
                            dst_pool.w1_s_banks[bank_idx][dst_slot].copy_(
                                src_bank.w1_s[local_eid], non_blocking=True
                            )
                            dst_pool.w2_q_banks[bank_idx][dst_slot].copy_(
                                src_bank.w2_q[local_eid], non_blocking=True
                            )
                            dst_pool.w2_s_banks[bank_idx][dst_slot].copy_(
                                src_bank.w2_s[local_eid], non_blocking=True
                            )
                    done_ev = torch.cuda.Event()
                    done_ev.record(cs)
                    for dst in touched_dsts:
                        ce_dst_events[dst].append(done_ev)

        self.last_p2p_stats = {
            "p2p_backend": backend,
            "slots_copied": len(copy_plan),
            "bytes_copied": len(copy_plan) * self.rank_banks[0].bytes_per_expert,
            "sm_contention": backend == "sm_kernel",
        }

        # 2. Compute stream runs native kept experts first (overlapped with P2P copy_stream!)
        y_nat_list = []
        for r in range(world):
            pr = prepared["per_rank"][r]
            bank = self.rank_banks[r]
            with torch.cuda.device(r):
                with torch.cuda.stream(self.comp_streams[r]):
                    y_n = _run_marlin_expert_subset(
                        pr["x_nat"], bank.w1_q, bank.w1_s, bank.w2_q, bank.w2_s,
                        pr["eid_nat"], pr["w_nat"], self.workspaces[r], epr,
                    )
            y_nat_list.append(y_n)

        # 3. Compute stream waits on READY barrier (.sys flag or CE stream event), then runs borrowed slots
        y_for_list = []
        for r in range(world):
            pr = prepared["per_rank"][r]
            pool = self.pools[r]
            with torch.cuda.device(r):
                with torch.cuda.stream(self.comp_streams[r]):
                    if pr["x_for"].shape[0] > 0:
                        if backend == "sm_kernel":
                            self.native.wait_foreign_slot(
                                pool.ready_flags_banks[bank_idx], self.plan_bufs[r], r, epoch,
                                stream=self.comp_streams[r],
                            )
                        else:
                            for ev in ce_dst_events[r]:
                                self.comp_streams[r].wait_event(ev)
                        y_f = _run_marlin_expert_subset(
                            pr["x_for"],
                            pool.w1_q_banks[bank_idx], pool.w1_s_banks[bank_idx],
                            pool.w2_q_banks[bank_idx], pool.w2_s_banks[bank_idx],
                            pr["slot_for"], pr["w_for"], self.workspaces[r], num_slots,
                        )
                    else:
                        y_f = torch.empty((0, self.hidden), dtype=pr["x_nat"].dtype, device=f"cuda:{r}")
            y_for_list.append(y_f)

        for r in range(world):
            self.comp_streams[r].synchronize()
            self.copy_streams[r].synchronize()
        if not include_combine:
            return y_nat_list + y_for_list

        outs = [torch.zeros((prepared["T_list"][r], self.hidden), dtype=y_nat_list[r].dtype, device=f"cuda:{r}") for r in range(world)]
        for src in range(world):
            pr = prepared["per_rank"][src]
            for y_part, r_idx, t_idx in ((y_nat_list[src], pr["r_nat"], pr["t_nat"]), (y_for_list[src], pr["r_for"], pr["t_for"])):
                if y_part.shape[0] == 0:
                    continue
                y_c = y_part.to("cuda:0")
                for dst in range(world):
                    m = r_idx == dst
                    if bool(m.any()):
                        outs[dst].index_add_(0, t_idx[m].to(f"cuda:{dst}"), y_c[m].to(f"cuda:{dst}"))
        for r in range(world):
            torch.cuda.synchronize(r)
        return outs

    def forward_option_a(
        self,
        xs: List[object],
        topk_ids_list: List[object],
        topk_weights_list: List[object],
        layer_id: int = 0,
        p2p_backend: Optional[str] = None,
    ) -> Tuple[List[object], ExpertRoutePlanC]:
        prepared = self.prepare_dispatch_metadata(xs, topk_ids_list, topk_weights_list, layer_id=layer_id)
        outs = self.execute_option_a_compute(prepared, p2p_backend=p2p_backend)
        return outs, prepared["plan"]
