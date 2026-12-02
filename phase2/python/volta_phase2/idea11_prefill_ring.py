"""Idea 11: Host-filtered multi-bank prefill ring + dead-last-layer skip + #1550 negative control.

Clearly separates:
- `run_analytical_model`: analytical sizing/bandwidth sanity model (CPU).
- `run_gpu_3arm_verification`: genuine live CUDA execution comparing Arm A (`Sync`),
  Arm B (`BlindPreRoutingDMA_NegCtrl` reproducing autoresearch #1550 KV contention),
  and Arm C (`HostFilteredRollingRing` overlapping ONLY exact post-TopK cold experts
  into a real 3-bank HBM2 ring behind Hot MoE compute), with exact output parity verification.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class PrefillRingConfig:
    expert_bytes: int
    max_cold_experts_per_chunk: int
    hbm_free_bytes: int
    min_free_reserve_bytes: int = 384 * 1024 * 1024  # autoresearch #1536 reserve guard
    desired_banks: int = 3


@dataclass
class PrefillRingStats:
    banks_allocated: int
    slots_per_bank: int
    ring_bytes: int
    mode: str
    dma_bytes_transferred: int
    ms_elapsed: float
    is_measured_gpu: bool = False
    max_abs_err: float = 0.0


class RollingPrefillColdRing:
    """Adaptive N-bank cold-expert ring respecting V100 16/32 GB HBM2 headroom."""

    def __init__(self, cfg: PrefillRingConfig) -> None:
        self.cfg = cfg
        avail = max(0, cfg.hbm_free_bytes - cfg.min_free_reserve_bytes)
        if cfg.expert_bytes <= 0:
            raise ValueError("expert_bytes must be > 0")

        max_total_slots = avail // cfg.expert_bytes
        if max_total_slots <= 0:
            self.num_banks = 0
            self.slots_per_bank = 0
        else:
            banks = max(1, min(cfg.desired_banks, max_total_slots))
            slots = min(cfg.max_cold_experts_per_chunk, max_total_slots // banks)
            while slots < 1 and banks > 1:
                banks -= 1
                slots = min(cfg.max_cold_experts_per_chunk, max_total_slots // banks)
            self.num_banks = banks
            self.slots_per_bank = max(1, slots)

        self.ring_bytes = self.num_banks * self.slots_per_bank * cfg.expert_bytes

    def plan_chunk_dma(
        self,
        cold_expert_ids: Sequence[int],
        total_cold_in_layer: int,
        blind_prerouting_neg_ctrl: bool = False,
    ) -> int:
        if blind_prerouting_neg_ctrl:
            return int(total_cold_in_layer) * self.cfg.expert_bytes
        uniq = len(set(int(e) for e in cold_expert_ids))
        return uniq * self.cfg.expert_bytes

    def run_analytical_model(
        self,
        chunk_cold_lists: Sequence[Sequence[int]],
        total_cold_in_layer: int,
        pcie_bw_bytes_per_ms: float = 12.0e6,
        hot_moe_ms: float = 18.0,
        attn_ms: float = 8.0,
        attn_contention_penalty: float = 1.125,
    ) -> Dict[str, PrefillRingStats]:
        """Analytical roofline estimate (NOT a live GPU measurement)."""
        sync_total_ms = 0.0
        neg_total_ms = 0.0
        ring_total_ms = 0.0
        exact_bytes = 0
        blind_bytes = 0

        for cold_list in chunk_cold_lists:
            ex_b = self.plan_chunk_dma(cold_list, total_cold_in_layer, blind_prerouting_neg_ctrl=False)
            bl_b = self.plan_chunk_dma(cold_list, total_cold_in_layer, blind_prerouting_neg_ctrl=True)
            exact_bytes += ex_b
            blind_bytes += bl_b

            ex_dma_ms = ex_b / pcie_bw_bytes_per_ms
            bl_dma_ms = bl_b / pcie_bw_bytes_per_ms
            sync_total_ms += attn_ms + hot_moe_ms + ex_dma_ms
            neg_total_ms += max(attn_ms * attn_contention_penalty, bl_dma_ms) + hot_moe_ms
            ring_total_ms += attn_ms + max(hot_moe_ms, ex_dma_ms)

        return {
            "Sync": PrefillRingStats(
                self.num_banks, self.slots_per_bank, self.ring_bytes,
                "sync", exact_bytes, sync_total_ms, is_measured_gpu=False,
            ),
            "BlindPreRoutingDMA_NegCtrl": PrefillRingStats(
                self.num_banks, self.slots_per_bank, self.ring_bytes,
                "blind_prerouting_dma_neg_ctrl", blind_bytes, neg_total_ms, is_measured_gpu=False,
            ),
            "HostFilteredRollingRing": PrefillRingStats(
                self.num_banks, self.slots_per_bank, self.ring_bytes,
                "host_filtered_rolling_ring", exact_bytes, ring_total_ms, is_measured_gpu=False,
            ),
        }

    @staticmethod
    def run_gpu_3arm_verification(
        num_hot: int = 16,
        num_cold: int = 48,
        routed_cold_per_chunk: int = 6,
        num_chunks: int = 4,
        hidden: int = 1024,
        inter: int = 1024,
        tokens_per_chunk: int = 256,
        device: str = "cuda:0",
    ) -> Dict[str, PrefillRingStats]:
        """Real live CUDA 3-arm execution & exact output parity check on V100."""
        import torch

        dev = torch.device(device)
        torch.manual_seed(11)
        # Simulated Attention KV cache + Hot MoE weights on HBM2, Cold weights in pinned RAM
        x_chunks = [torch.randn((tokens_per_chunk, hidden), dtype=torch.float16, device=dev) * 0.1 for _ in range(num_chunks)]
        kv_k = torch.randn((4096, hidden), dtype=torch.float16, device=dev) * 0.05
        kv_v = torch.randn((4096, hidden), dtype=torch.float16, device=dev) * 0.05
        w_hot = torch.randn((num_hot, hidden, inter), dtype=torch.float16, device=dev) * 0.05
        w_cold_pinned = (torch.randn((num_cold, hidden, inter), dtype=torch.float16) * 0.05).pin_memory()

        routed_lists = [
            [(c * 3 + j) % num_cold for j in range(routed_cold_per_chunk)]
            for c in range(num_chunks)
        ]
        expert_bytes = hidden * inter * 2
        ring_banks = 3
        ring_slots = routed_cold_per_chunk
        ring_buf = torch.empty((ring_banks, ring_slots, hidden, inter), dtype=torch.float16, device=dev)
        blind_buf = torch.empty((num_cold, hidden, inter), dtype=torch.float16, device=dev)

        h2d_stream = torch.cuda.Stream(device=dev)
        compute_stream = torch.cuda.current_stream(dev)

        def run_attn(x):
            # Memory-intensive Attention-like projection over KV
            scores = torch.matmul(x, kv_k.t())
            attn = torch.softmax(scores.float(), dim=-1).half()
            return x + torch.matmul(attn, kv_v)

        def run_hot_moe(h):
            acc = torch.zeros((h.shape[0], inter), dtype=torch.float16, device=dev)
            for e in range(min(num_hot, 8)):
                acc = acc + torch.matmul(h, w_hot[e]) * (1.0 / 8.0)
            return acc

        def exec_sync():
            outs = []
            for c in range(num_chunks):
                h = run_attn(x_chunks[c])
                y = run_hot_moe(h)
                for s_idx, cold_id in enumerate(routed_lists[c]):
                    ring_buf[0, s_idx].copy_(w_cold_pinned[cold_id], non_blocking=False)
                    y = y + torch.matmul(h, ring_buf[0, s_idx]) * (1.0 / routed_cold_per_chunk)
                outs.append(y)
            torch.cuda.synchronize(dev)
            return outs

        def exec_blind_neg_ctrl():
            outs = []
            for c in range(num_chunks):
                ev_start = torch.cuda.Event()
                ev_start.record(compute_stream)
                with torch.cuda.stream(h2d_stream):
                    h2d_stream.wait_event(ev_start)
                    blind_buf.copy_(w_cold_pinned, non_blocking=True)
                ev_dma = torch.cuda.Event()
                ev_dma.record(h2d_stream)
                h = run_attn(x_chunks[c])
                y = run_hot_moe(h)
                compute_stream.wait_event(ev_dma)
                for cold_id in routed_lists[c]:
                    y = y + torch.matmul(h, blind_buf[cold_id]) * (1.0 / routed_cold_per_chunk)
                outs.append(y)
            torch.cuda.synchronize(dev)
            return outs

        def exec_rolling_ring():
            outs = []
            for c in range(num_chunks):
                bank = c % ring_banks
                h = run_attn(x_chunks[c])
                ev_route = torch.cuda.Event()
                ev_route.record(compute_stream)
                with torch.cuda.stream(h2d_stream):
                    h2d_stream.wait_event(ev_route)
                    for s_idx, cold_id in enumerate(routed_lists[c]):
                        ring_buf[bank, s_idx].copy_(w_cold_pinned[cold_id], non_blocking=True)
                ev_ready = torch.cuda.Event()
                ev_ready.record(h2d_stream)

                y = run_hot_moe(h)
                compute_stream.wait_event(ev_ready)
                for s_idx in range(len(routed_lists[c])):
                    y = y + torch.matmul(h, ring_buf[bank, s_idx]) * (1.0 / routed_cold_per_chunk)
                outs.append(y)
            torch.cuda.synchronize(dev)
            return outs

        # Warmup + parity check
        ref_outs = exec_sync()
        neg_outs = exec_blind_neg_ctrl()
        ring_outs = exec_rolling_ring()

        err_neg = max((a - b).abs().max().item() for a, b in zip(ref_outs, neg_outs))
        err_ring = max((a - b).abs().max().item() for a, b in zip(ref_outs, ring_outs))

        def _time_ms(fn, iters: int = 5) -> float:
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize(dev)
            return (time.perf_counter() - t0) / iters * 1000.0

        sync_ms = _time_ms(exec_sync)
        neg_ms = _time_ms(exec_blind_neg_ctrl)
        ring_ms = _time_ms(exec_rolling_ring)

        exact_bytes = num_chunks * routed_cold_per_chunk * expert_bytes
        blind_bytes = num_chunks * num_cold * expert_bytes
        ring_bytes = ring_banks * ring_slots * expert_bytes
        return {
            "Sync": PrefillRingStats(
                ring_banks, ring_slots, ring_bytes, "sync",
                exact_bytes, sync_ms, is_measured_gpu=True, max_abs_err=0.0,
            ),
            "BlindPreRoutingDMA_NegCtrl": PrefillRingStats(
                ring_banks, ring_slots, ring_bytes, "blind_prerouting_dma_neg_ctrl",
                blind_bytes, neg_ms, is_measured_gpu=True, max_abs_err=err_neg,
            ),
            "HostFilteredRollingRing": PrefillRingStats(
                ring_banks, ring_slots, ring_bytes, "host_filtered_rolling_ring",
                exact_bytes, ring_ms, is_measured_gpu=True, max_abs_err=err_ring,
            ),
        }


class DeadLastLayerSkipHelper:
    """Skips redundant final-layer MoE / LM-head work on non-tail prefill chunks (#481)."""

    @staticmethod
    def should_run_final_ffn_and_lm_head(chunk_idx: int, total_chunks: int) -> bool:
        if total_chunks <= 0:
            return True
        return chunk_idx == (total_chunks - 1)

    @staticmethod
    def record_last_layer_kv_only(
        chunk_tokens: Sequence[int],
        run_attn_kv_fn: Callable[[Sequence[int]], object],
        run_tail_ffn_lm_fn: Optional[Callable[[object], object]],
        is_tail_chunk: bool,
    ) -> dict[str, object]:
        kv_state = run_attn_kv_fn(chunk_tokens)
        if not is_tail_chunk or run_tail_ffn_lm_fn is None:
            return {"kv_state": kv_state, "logits": None, "skipped_dead_ffn_lm": True}
        logits = run_tail_ffn_lm_fn(kv_state)
        return {"kv_state": kv_state, "logits": logits, "skipped_dead_ffn_lm": False}
