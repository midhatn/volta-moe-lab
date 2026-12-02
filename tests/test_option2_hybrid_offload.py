#!/usr/bin/env python3
"""Option 2 Verification: MoE Trace Loader, EvenMoE, and 2-Tier Hybrid Offload Parity."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import torch
from volta_moe_lab.native_lib import load_native_lib
from volta_moe_lab.option2_hybrid_offload import EvenMoEBenchmarkBridge, HybridV100OffloadEngine
from volta_moe_lab.real_trace_loader import (
    compute_hot_tier_coverage,
    load_deepseek_v41_spec,
    load_qwen38_spec,
    sample_routing_from_profile,
)


def main() -> int:
    ds4 = load_deepseek_v41_spec()
    print(f"DeepSeek-V4.1-Flash: H={ds4.hidden_size}, I={ds4.moe_intermediate_size}, "
          f"E={ds4.n_routed_experts}, top_k={ds4.num_experts_per_tok}, L={ds4.num_hidden_layers}, "
          f"profile={ds4.profile_matrix.shape}")
    assert ds4.hidden_size == 5120 and ds4.moe_intermediate_size == 2304 and ds4.n_routed_experts == 384

    qw = load_qwen38_spec()
    print(f"Qwen3.8-Flash-Next: E={qw.num_experts}, L={qw.num_layers}, "
          f"total_expert_gb={qw.total_expert_bytes / (1024**3):.2f} GiB")

    cov = compute_hot_tier_coverage(ds4.profile_matrix, hot_fractions=(0.10, 0.25))
    print(f"Hot-Tier 25% coverage on DS4.1-Flash: hit_rate={cov[1]['route_hit_rate']:.1%}, "
          f"2x TP2/GPU={cov[1]['per_gpu_2x_tp2_gb']} GiB")

    bridge = EvenMoEBenchmarkBridge(redundant_slots_per_rank=4)
    try:
        sum_8x = bridge.evaluate_profile(ds4.profile_matrix, world_size=8)
        print(f"EvenMoE 43-Layer EP=8 Summary: raw_mean={sum_8x.raw_mean_imb}x -> "
              f"EvenMoE_EPLB={sum_8x.evenmoe_eplb_mean_imb}x | GPU_LLEP={sum_8x.llep_mean_imb}x | "
              f"EasyBalance={sum_8x.easybalance_mean_imb}x")
        assert sum_8x.evenmoe_eplb_mean_imb <= sum_8x.raw_mean_imb
    except ImportError as exc:
        print(f"[OPT] evenmoe not installed ({exc}); skipping EvenMoE comparison.")

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return 0
    try:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe  # noqa: F401
    except ImportError as exc:
        print(f"[OPT] 1Cat-vLLM sm_70 Marlin op unavailable ({exc}); skipping HybridV100OffloadEngine GPU check.")
        return 0

    native = load_native_lib()
    eng = HybridV100OffloadEngine(
        native=native,
        hidden=5120,
        intermediate=2304,
        num_hot_experts=8,
        num_cold_experts=16,
        num_slots_per_bank=4,
        group_size=128,
        keep_vram_ref=True,
    )
    T = 128
    x0 = torch.randn((T, 5120), dtype=torch.float16, device="cuda:0") * 0.2
    ids0, w0 = sample_routing_from_profile(ds4.profile_matrix[20, :24], T, top_k=4, seed=99)
    ids0 = ids0.to("cuda:0")
    w0 = w0.to("cuda:0")

    y_ref = eng.forward_full_vram_reference(x0, ids0, w0)
    y_sync = eng.forward(x0, ids0, w0, layer_id=0, overlapped=False)
    y_ovlp = eng.forward(x0, ids0, w0, layer_id=1, overlapped=True)

    err_sync = (y_sync - y_ref).abs().max().item()
    err_ovlp = (y_ovlp - y_ref).abs().max().item()
    print(f"HybridV100OffloadEngine (H=5120,I=2304) parity: sync_err={err_sync:.6f} ovlp_err={err_ovlp:.6f}")
    assert err_sync < 1e-2 and err_ovlp < 1e-2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
