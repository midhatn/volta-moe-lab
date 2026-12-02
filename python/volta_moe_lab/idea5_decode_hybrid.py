"""Idea 5: Decode-Optimal Direct P2P Custom AllReduce, Hybrid Hot-TP/Cold-EP & EasyBalance."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from .native_lib import VoltaMoeNative


class VoltaP2PAllReduce:
    """Selects 1-shot (<= 256 KB) or 2-shot (> 256 KB) direct P2P FP16 AllReduce on sm_70."""

    def __init__(self, native: VoltaMoeNative, one_shot_threshold_bytes: int = 262144) -> None:
        self.native = native
        self.one_shot_threshold_bytes = one_shot_threshold_bytes

    def allreduce_fp16(
        self,
        my_rank: int,
        world_size: int,
        local_in,
        local_out,
        symm_buffers,
        peer_barrier_flags,
        local_barrier_flags,
        epoch: int,
        stream=None,
    ) -> str:
        num_elems = int(local_in.numel())
        n_bytes = num_elems * 2
        if n_bytes <= self.one_shot_threshold_bytes:
            self.native.p2p_allreduce_1shot_fp16(
                my_rank=my_rank,
                world_size=world_size,
                local_in=local_in,
                local_out=local_out,
                symm_buffers=symm_buffers,
                peer_barrier_flags=peer_barrier_flags,
                local_barrier_flags=local_barrier_flags,
                num_elems=num_elems,
                epoch=epoch,
                stream=stream,
            )
            return "1shot"
        self.native.p2p_allreduce_2shot_fp16(
            my_rank=my_rank,
            world_size=world_size,
            local_in=local_in,
            local_out=local_out,
            symm_buffers=symm_buffers,
            peer_barrier_flags=peer_barrier_flags,
            local_barrier_flags=local_barrier_flags,
            num_elems=num_elems,
            epoch_base=epoch * 2,
            stream=stream,
        )
        return "2shot"


class HybridHotTPColdEPMoE:
    """Partitions routed tokens into Hot-TP experts (sharded across all V100s) vs Cold-EP experts."""

    def __init__(self, native: VoltaMoeNative, num_experts: int, hot_expert_ids: List[int]) -> None:
        import torch

        self.native = native
        self.num_experts = num_experts
        self.hot_ids = sorted(set(hot_expert_ids))
        self.bitmap = torch.zeros((num_experts,), dtype=torch.uint8)
        for eid in self.hot_ids:
            if 0 <= eid < num_experts:
                self.bitmap[eid] = 1

    def partition_on_gpu(self, topk_ids, stream=None):
        import torch

        dev = topk_ids.device
        if self.bitmap.device != dev:
            self.bitmap = self.bitmap.to(dev)
        flat = topk_ids.reshape(-1).to(torch.int32).contiguous()
        total = int(flat.numel())
        hot_idx = torch.empty((total,), dtype=torch.int32, device=dev)
        cold_idx = torch.empty((total,), dtype=torch.int32, device=dev)
        hot_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
        cold_cnt = torch.zeros((1,), dtype=torch.int32, device=dev)
        self.native.partition_hot_cold(
            flat, self.bitmap, hot_idx, cold_idx, hot_cnt, cold_cnt, total, stream=stream,
        )
        return hot_idx, cold_idx, hot_cnt, cold_cnt


@dataclass
class EasyBalanceStep:
    step_idx: int
    scheduled_pairs: List[Tuple[int, int]]  # (microbatch_id, layer_id)
    combined_rank_loads: List[int]
    imbalance_ratio: float


class EasyBalanceScheduler:
    """Zero-copy cross-layer micro-batch load balancer (arXiv:2608.07964).

    Greedily pairs complementary micro-batches across adjacent MoE layers so hot ranks
    in Layer L cancel out against cold ranks in Layer L+1 without moving a single byte of weights.
    """

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size

    def schedule(
        self,
        pending_workloads: List[Tuple[int, int, List[int]]],  # [(mb_id, layer_id, per_rank_load)]
        max_joint_items: int = 2,
    ) -> List[EasyBalanceStep]:
        remaining = list(pending_workloads)
        steps: List[EasyBalanceStep] = []
        step_idx = 0

        while remaining:
            first = remaining.pop(0)
            chosen = [first]
            combined = list(first[2])

            for _ in range(max_joint_items - 1):
                if not remaining:
                    break
                best_i = 0
                best_peak = 1 << 60
                for idx, cand in enumerate(remaining):
                    trial = [combined[r] + cand[2][r] for r in range(self.world_size)]
                    peak = max(trial)
                    if peak < best_peak:
                        best_peak = peak
                        best_i = idx
                nxt = remaining.pop(best_i)
                chosen.append(nxt)
                combined = [combined[r] + nxt[2][r] for r in range(self.world_size)]

            mean = max(sum(combined) / self.world_size, 1e-6)
            steps.append(EasyBalanceStep(
                step_idx=step_idx,
                scheduled_pairs=[(c[0], c[1]) for c in chosen],
                combined_rank_loads=combined,
                imbalance_ratio=round(max(combined) / mean, 3),
            ))
            step_idx += 1

        return steps
