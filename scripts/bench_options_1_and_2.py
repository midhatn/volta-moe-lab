#!/usr/bin/env python3
"""Comprehensive Benchmark for Option 1 (Marlin Option A) & Option 2 (Real-Trace Hybrid Offload + EvenMoE)."""

from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import numpy as np
import torch
from volta_moe_lab.config import load_topology_config
from volta_moe_lab.marlin_megamoe import (
    MarlinOptionAMegaMoELayer,
    MarlinSharedForeignSlotPool,
    quantize_experts_to_marlin_u4b8,
)
from volta_moe_lab.native_lib import load_native_lib
from volta_moe_lab.option2_hybrid_offload import EvenMoEBenchmarkBridge, HybridV100OffloadEngine
from volta_moe_lab.real_trace_loader import (
    compute_hot_tier_coverage,
    load_deepseek_v41_spec,
    load_qwen38_spec,
    sample_routing_from_profile,
)


def enable_p2p(world_size: int) -> None:
    for r in range(world_size):
        torch.cuda.set_device(r)
        _ = torch.empty((1,), device=f"cuda:{r}")
    cudart = ctypes.CDLL("libcudart.so")
    for s in range(world_size):
        cudart.cudaSetDevice(s)
        for d in range(world_size):
            if s != d:
                can = ctypes.c_int(0)
                cudart.cudaDeviceCanAccessPeer(ctypes.byref(can), s, d)
                if can.value:
                    cudart.cudaDeviceEnablePeerAccess(d, 0)
    torch.cuda.set_device(0)


def bench_ms(fn, warmup: int = 3, iters: int = 10, sync_devices: tuple[int, ...] = (0, 1)) -> float:
    for _ in range(warmup):
        fn()
    for d in sync_devices:
        torch.cuda.synchronize(d)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    for d in sync_devices:
        torch.cuda.synchronize(d)
    return ((time.perf_counter() - t0) / iters) * 1000.0


def benchmark_option1(native, ds4) -> None:
    print("\n========================================================================")
    print("OPTION 1: Option A Dual-Stream + GPU LLEP over 1Cat-vLLM sm_70 Marlin")
    print("========================================================================")
    topo = load_topology_config("2x_v100_nv6")
    # Also test a sharper capacity cap (1.05) for 2-GPU workloads
    topo.capacity_factor = 1.05

    for label, H, I, num_experts, top_k in [
        ("DeepSeek-V4-Flash Shape (H=4096, I=2048, E=16)", 4096, 2048, 16, 2),
        ("DeepSeek-V4.1-Flash Shape (H=5120, I=2304, E=16)", 5120, 2304, 16, 2),
    ]:
        print(f"\n--- {label} ---")
        epr = num_experts // 2
        torch.manual_seed(42)
        rank_banks, pools = [], []
        for r in range(2):
            w1 = torch.randn((epr, 2 * I, H), dtype=torch.float16, device=f"cuda:{r}") * 0.03
            w2 = torch.randn((epr, H, I), dtype=torch.float16, device=f"cuda:{r}") * 0.03
            rank_banks.append(quantize_experts_to_marlin_u4b8(w1, w2, group_size=128))
            pools.append(MarlinSharedForeignSlotPool(r, topo.shared_foreign_slots, H, I, group_size=128, num_banks=2, native=native))
            del w1, w2
        torch.cuda.empty_cache()

        layer = MarlinOptionAMegaMoELayer(native, topo, rank_banks, pools)
        exp_mb = rank_banks[0].bytes_per_expert / (1024 * 1024)
        print(f"  1 Marlin uint4b8 expert = {exp_mb:.2f} MiB | 2-bank SharedForeignSlotPool = {pools[0].memory_footprint_bytes()/(1024*1024):.1f} MiB/GPU")

        # Test regimes: synthetic 85%->1 hot skew AND Layer 42 extreme skew (mapped onto 16 experts)
        l42_bins = ds4.profile_matrix[42].reshape(16, 24).sum(axis=1)

        for regime_name, T_per_gpu in [
            ("skew_85pct_hot0", 2048),
            ("skew_85pct_hot0", 4096),
            ("real_ds41_L42_skew", 2048),
        ]:
            xs, ids_l, ws_l = [], [], []
            for r in range(2):
                x = torch.randn((T_per_gpu, H), dtype=torch.float16, device=f"cuda:{r}") * 0.2
                if regime_name == "skew_85pct_hot0":
                    ids = torch.zeros((T_per_gpu, top_k), dtype=torch.int32, device=f"cuda:{r}")
                    hot = int(T_per_gpu * 0.85)
                    ids[:hot, 0] = 0
                    ids[hot:, 0] = torch.randint(1, num_experts, (T_per_gpu - hot,), dtype=torch.int32, device=f"cuda:{r}")
                    if top_k > 1:
                        ids[:, 1] = torch.randint(1, num_experts, (T_per_gpu,), dtype=torch.int32, device=f"cuda:{r}")
                    w = torch.full((T_per_gpu, top_k), 1.0 / top_k, dtype=torch.float32, device=f"cuda:{r}")
                else:
                    ids, w = sample_routing_from_profile(l42_bins, T_per_gpu, top_k=top_k, seed=10 + r)
                    ids = ids.to(f"cuda:{r}"); w = w.to(f"cuda:{r}")
                xs.append(x); ids_l.append(ids); ws_l.append(w)

            # Prepare Option A dispatch once so we isolate MoE compute+P2P vs full end-to-end
            prep = layer.prepare_dispatch_metadata(xs, ids_l, ws_l, layer_id=0)
            p = prep["plan"]
            unbal = [sum(p.expert_total_load[:epr]), sum(p.expert_total_load[epr:num_experts])]
            bal = [p.rank_total_load[0], p.rank_total_load[1]]

            # Pre-bucket static unbalanced dispatch so we also compare pure MoE compute+P2P apples-to-apples!
            from volta_moe_lab.marlin_megamoe import _run_marlin_expert_subset
            flat_x_u = torch.cat([xs[r].unsqueeze(1).expand(T_per_gpu, top_k, H).reshape(-1, H).to("cuda:0") for r in range(2)], dim=0)
            flat_e_u = torch.cat([ids_l[r].reshape(-1).to("cuda:0") for r in range(2)], dim=0)
            flat_w_u = torch.cat([ws_l[r].reshape(-1).to("cuda:0") for r in range(2)], dim=0)
            u_buckets = []
            for owner in range(2):
                m = (flat_e_u >= owner * epr) & (flat_e_u < (owner + 1) * epr)
                u_buckets.append((
                    flat_x_u[m].to(f"cuda:{owner}").contiguous(),
                    (flat_e_u[m] - owner * epr).to(torch.int32).unsqueeze(1).to(f"cuda:{owner}").contiguous(),
                    flat_w_u[m].to(torch.float32).unsqueeze(1).to(f"cuda:{owner}").contiguous(),
                ))
            torch.cuda.synchronize(0)
            torch.cuda.synchronize(1)

            def _run_unbal_e2e():
                return layer.forward_static_unbalanced(xs, ids_l, ws_l)

            def _run_unbal_compute_only():
                ys = []
                for owner in range(2):
                    xb, eb, wb = u_buckets[owner]
                    b = layer.rank_banks[owner]
                    with torch.cuda.device(owner):
                        with torch.cuda.stream(layer.comp_streams[owner]):
                            ys.append(_run_marlin_expert_subset(
                                xb, b.w1_q, b.w1_s, b.w2_q, b.w2_s, eb, wb, layer.workspaces[owner], epr,
                            ))
                for r in range(2):
                    layer.comp_streams[r].synchronize()
                return ys

            def _run_opt_a_e2e():
                return layer.forward_option_a(xs, ids_l, ws_l, layer_id=0)

            def _run_opt_a_kernel_only():
                return layer.execute_option_a_compute(prep, epoch_override=layer.next_epoch(), include_combine=False)

            ref_y = _run_unbal_e2e()
            opt_y, _ = _run_opt_a_e2e()
            max_err = max((opt_y[0] - ref_y[0]).abs().max().item(), (opt_y[1] - ref_y[1]).abs().max().item())
            assert max_err < 1e-2, f"Option 1 parity failed on {regime_name} (H={H}, I={I}): max_err={max_err}"

            unbal_e2e_ms = bench_ms(_run_unbal_e2e, warmup=2, iters=8)
            unbal_kern_ms = bench_ms(_run_unbal_compute_only, warmup=2, iters=8)
            opt_a_e2e_ms = bench_ms(_run_opt_a_e2e, warmup=2, iters=8)
            opt_a_kern_ms = bench_ms(_run_opt_a_kernel_only, warmup=2, iters=8)
            print(f"  [{regime_name:18s} T={T_per_gpu:4d}/gpu] loads {unbal} -> {bal} | "
                  f"UnbalKern={unbal_kern_ms:6.2f}ms vs OptAKern+P2P={opt_a_kern_ms:6.2f}ms ({unbal_kern_ms/opt_a_kern_ms:.2f}x) | "
                  f"UnbalE2E={unbal_e2e_ms:6.2f}ms vs OptAE2E={opt_a_e2e_ms:6.2f}ms ({unbal_e2e_ms/opt_a_e2e_ms:.2f}x) | err={max_err:.5f}")

        del layer, rank_banks, pools
        torch.cuda.empty_cache()


def benchmark_option2(native, ds4, qw) -> None:
    print("\n========================================================================")
    print("OPTION 2: Real DeepSeek-V4.1-Flash Traces + EvenMoE + 100B+ Hybrid Offload")
    print("========================================================================")

    print("\n--- 2A. Model Expert Footprint & Hot-Tier Coverage ---")
    print(f"  Qwen3.8-Flash-Next (E={qw.num_experts}, L={qw.num_layers}): {qw.total_expert_bytes/(1024**3):.2f} GiB experts")
    print(f"  DeepSeek-V4.1-Flash (H={ds4.hidden_size}, I={ds4.moe_intermediate_size}, E={ds4.n_routed_experts}, L={ds4.num_hidden_layers}, top_k={ds4.num_experts_per_tok}):")
    for row in compute_hot_tier_coverage(ds4.profile_matrix):
        print(f"    Hot={int(row['hot_fraction']*100):2d}% ({row['hot_experts_per_layer']:3d}/384 exp/L) -> "
              f"RouteHit={row['route_hit_rate']*100:5.1f}% | Total={row['hot_tier_total_gb_w4a16']:6.2f} GiB "
              f"(2x TP2: {row['per_gpu_2x_tp2_gb']:5.2f} GiB/GPU | 8x Cube: {row['per_gpu_8x_gb']:4.2f} GiB/GPU)")

    print("\n--- 2B. 43-Layer EvenMoE vs GPU LLEP vs EasyBalance ---")
    bridge = EvenMoEBenchmarkBridge(redundant_slots_per_rank=4)
    try:
        for ws in (2, 8):
            s = bridge.evaluate_profile(ds4.profile_matrix, world_size=ws)
            print(f"  EP={ws}: RawMean={s.raw_mean_imb:.3f}x (Max={s.raw_max_imb:.3f}x) -> "
                  f"EvenMoE_EPLB={s.evenmoe_eplb_mean_imb:.3f}x | GPU_LLEP={s.llep_mean_imb:.3f}x | "
                  f"EasyBalance={s.easybalance_mean_imb:.3f}x")
    except ImportError as exc:
        print(f"  [OPT] Skipping EvenMoE comparison ({exc})")

    print("\n--- 2C. Hybrid 2-Tier MoE Engine (H=5120, I=2304 -> I_tp=1152 | Hot TP=2 HBM2 + Cold Pinned-RAM->ForeignSlot) ---")
    # Sort real Layer 20 counts descending so index 0..num_hot-1 are the real hottest experts!
    l20_sorted = np.sort(ds4.profile_matrix[20])[::-1]
    num_hot, num_cold = 96, 288  # 25% hot in HBM2 TP=2 (~3.3 GiB for 2 layers or ~1.67 GiB/GPU for 40 layers? Here 1 working layer ~0.83 GiB/GPU!), 75% cold in pinned RAM (~5.0 GiB)
    eng = HybridV100OffloadEngine(
        native=native,
        hidden=5120,
        intermediate=2304,
        num_hot_experts=num_hot,
        num_cold_experts=num_cold,
        num_slots_per_bank=8,
        group_size=128,
        keep_vram_ref=False,
    )
    hot_vram_mb = (eng.hot_tp_banks[0].bytes_per_expert * num_hot) / (1024 * 1024)
    cold_ram_mb = (eng.cold_host_w1_q.nbytes + eng.cold_host_w1_s.nbytes + eng.cold_host_w2_q.nbytes + eng.cold_host_w2_s.nbytes) / (1024 * 1024)
    pool_mb = eng.cold_pool.memory_footprint_bytes() / (1024 * 1024)
    print(f"  1 Layer Footprint (384 experts): Tier1 Hot-TP={hot_vram_mb:.1f} MiB/GPU | Tier2 Cold Pinned RAM={cold_ram_mb:.1f} MiB | "
          f"SharedForeignPool={pool_mb:.1f} MiB")

    for regime, T, top_k in [
        ("Decode_T1", 1, 6),
        ("Decode_T16", 16, 6),
        ("Prefill_T256", 256, 6),
        ("Prefill_T1024", 1024, 6),
    ]:
        x0 = torch.randn((T, 5120), dtype=torch.float16, device="cuda:0") * 0.2
        ids0, w0 = sample_routing_from_profile(l20_sorted, T, top_k=top_k, seed=77 + T)
        ids0 = ids0.to("cuda:0"); w0 = w0.to("cuda:0")

        hot_hits = int((ids0 < num_hot).sum().item())
        tot_pairs = int(ids0.numel())
        uniq_cold = int(torch.unique(ids0[ids0 >= num_hot]).numel())

        sync_ms = bench_ms(lambda: eng.forward(x0, ids0, w0, layer_id=0, overlapped=False), warmup=2, iters=6, sync_devices=(0, 1))
        ovlp_ms = bench_ms(lambda: eng.forward(x0, ids0, w0, layer_id=1, overlapped=True), warmup=2, iters=6, sync_devices=(0, 1))
        print(f"  [{regime:14s}] hot_hits={hot_hits:4d}/{tot_pairs:4d} ({hot_hits/tot_pairs:5.1%}) uniq_cold={uniq_cold:3d} | "
              f"Sync={sync_ms:7.2f}ms | AsyncOverlap={ovlp_ms:7.2f}ms ({sync_ms/ovlp_ms:.2f}x)")


def main() -> int:
    enable_p2p(2)
    native = load_native_lib()
    ds4 = load_deepseek_v41_spec()
    qw = load_qwen38_spec()
    benchmark_option1(native, ds4)
    benchmark_option2(native, ds4, qw)
    print("\n=== OPTION 1 & OPTION 2 BENCHMARKS COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
