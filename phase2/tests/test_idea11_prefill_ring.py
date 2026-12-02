"""CPU analytical + live GPU 3-arm tests for Idea 11 (Host-Filtered Prefill Ring)."""

from __future__ import annotations

import sys
from pathlib import Path

_PY_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from volta_phase2.idea11_prefill_ring import (
    DeadLastLayerSkipHelper,
    PrefillRingConfig,
    RollingPrefillColdRing,
)


def test_rolling_prefill_ring_and_neg_control_cpu() -> None:
    cfg = PrefillRingConfig(
        expert_bytes=18 * 1024 * 1024,
        max_cold_experts_per_chunk=16,
        hbm_free_bytes=1200 * 1024 * 1024,
        min_free_reserve_bytes=384 * 1024 * 1024,
        desired_banks=3,
    )
    ring = RollingPrefillColdRing(cfg)
    assert ring.num_banks == 3
    assert (cfg.hbm_free_bytes - ring.ring_bytes) >= cfg.min_free_reserve_bytes

    chunks = [[100 + i for i in range(12)], [105 + i for i in range(10)], [120 + i for i in range(14)]]
    arms = ring.run_analytical_model(chunk_cold_lists=chunks, total_cold_in_layer=288)
    sync_s = arms["Sync"]
    neg_s = arms["BlindPreRoutingDMA_NegCtrl"]
    ring_s = arms["HostFilteredRollingRing"]

    assert not sync_s.is_measured_gpu
    assert neg_s.dma_bytes_transferred > sync_s.dma_bytes_transferred * 10
    assert ring_s.ms_elapsed < sync_s.ms_elapsed < neg_s.ms_elapsed

    calls = {"ffn": 0}
    for idx in range(4):
        res = DeadLastLayerSkipHelper.record_last_layer_kv_only(
            chunk_tokens=[idx],
            run_attn_kv_fn=lambda t: f"kv_{t[0]}",
            run_tail_ffn_lm_fn=lambda kv: calls.__setitem__("ffn", calls["ffn"] + 1) or f"logits_{kv}",
            is_tail_chunk=DeadLastLayerSkipHelper.should_run_final_ffn_and_lm_head(idx, 4),
        )
        assert res["skipped_dead_ffn_lm"] == (idx < 3)
    assert calls["ffn"] == 1

    print(
        f"PASS CPU Idea 11 (Analytical Sizing + Dead-Layer Skip): banks={ring.num_banks}x{ring.slots_per_bank}, "
        f"est Sync={sync_s.ms_elapsed:.1f}ms, NegCtrl={neg_s.ms_elapsed:.1f}ms, Ring={ring_s.ms_elapsed:.1f}ms"
    )


def test_gpu_3arm_prefill_ring_optional() -> None:
    try:
        import torch
    except ImportError:
        print("SKIP GPU Idea 11: torch not installed")
        return
    if not torch.cuda.is_available():
        print("SKIP GPU Idea 11: CUDA not available")
        return

    res = RollingPrefillColdRing.run_gpu_3arm_verification()
    sync_s = res["Sync"]
    neg_s = res["BlindPreRoutingDMA_NegCtrl"]
    ring_s = res["HostFilteredRollingRing"]
    assert sync_s.is_measured_gpu and neg_s.is_measured_gpu and ring_s.is_measured_gpu
    assert neg_s.max_abs_err < 1e-3 and ring_s.max_abs_err < 1e-3, (neg_s.max_abs_err, ring_s.max_abs_err)
    assert ring_s.dma_bytes_transferred < neg_s.dma_bytes_transferred
    print(
        f"PASS GPU Idea 11 (Live 3-Arm CUDA Parity & Timing): "
        f"Sync={sync_s.ms_elapsed:.2f}ms | BlindNegCtrl={neg_s.ms_elapsed:.2f}ms (err={neg_s.max_abs_err:.6f}) | "
        f"RollingRing={ring_s.ms_elapsed:.2f}ms (err={ring_s.max_abs_err:.6f}, "
        f"{sync_s.ms_elapsed/ring_s.ms_elapsed:.2f}x vs Sync, {neg_s.ms_elapsed/ring_s.ms_elapsed:.2f}x vs BlindNegCtrl)"
    )


if __name__ == "__main__":
    test_rolling_prefill_ring_and_neg_control_cpu()
    test_gpu_3arm_prefill_ring_optional()
