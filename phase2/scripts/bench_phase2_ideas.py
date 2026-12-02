"""A/B benchmark harness across Volta Phase-2 Ideas 7-13 (clearly separating analytical vs live GPU)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

_PY_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from volta_phase2.idea10_kv_codec import Gkv1BatchSm70GpuCodec, Gkv1Sm70GpuCodec
from volta_phase2.idea11_prefill_ring import PrefillRingConfig, RollingPrefillColdRing
from volta_phase2.native_lib import Sm70PtrPatchOpC, VoltaPhase2Native


def bench_analytical() -> None:
    print("=== Analytical Sizing Preview (CPU Model, Not Measured GPU) ===")
    ring = RollingPrefillColdRing(
        PrefillRingConfig(expert_bytes=18 * 1024 * 1024, max_cold_experts_per_chunk=16, hbm_free_bytes=1400 * 1024 * 1024)
    )
    chunks = [[100 + (i + j) % 24 for i in range(12)] for j in range(6)]
    res = ring.run_analytical_model(chunk_cold_lists=chunks, total_cold_in_layer=288)
    for k, st in res.items():
        print(f"  [Idea 11 Model {k:28s}] bytes={st.dma_bytes_transferred/1e6:7.1f} MB | est={st.ms_elapsed:6.1f} ms")


def bench_gpu_kernels() -> None:
    try:
        import torch
    except ImportError:
        print("SKIP GPU benchmarks: torch not installed")
        return
    if not torch.cuda.is_available():
        print("SKIP GPU benchmarks: CUDA not available")
        return
    native = VoltaPhase2Native.try_load()
    if native is None:
        print("SKIP GPU benchmarks: build libvolta_phase2.so via ./scripts/build_phase2.sh")
        return

    from volta_phase2.idea7_ptr_table_lfu import Sm70ExpertPtrTable
    from volta_phase2.idea12_sm70_audit import LastArriverRouter

    print("\n=== Live V100 GPU Phase-2 Kernel Benchmarks ===")
    # Idea 7: 1-CTA Compute-Engine expert_ptr_table patch (16 ops, 0 Copy-Engine traffic)
    E = 384
    tbl = Sm70ExpertPtrTable(num_experts=E, device="cuda:0", native=native)
    ops = [
        Sm70PtrPatchOpC(
            expert_id=i, slot_id=i, new_is_hbm=1, pad0=0,
            w1_ptr=0x10000, w1_scale_ptr=0x20000, w2_ptr=0x30000, w2_scale_ptr=0x40000,
            w1_zp_ptr=0, w2_zp_ptr=0, generation=1,
        )
        for i in range(16)
    ]
    for _ in range(10):
        tbl.apply_patches(ops)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(200):
        tbl.apply_patches(ops)
    torch.cuda.synchronize()
    us = (time.perf_counter() - t0) / 200 * 1e6
    print(f"  [Idea 7 ] 1-CTA patch (16 ops): {us:.2f} us/call (0 Copy-Engine traffic)")

    # Idea 10: GPU GKV1 encode + decode on 64 KiB KV tensor
    gkv = Gkv1Sm70GpuCodec(num_pivots=64, max_raw_bytes=256 * 1024, device="cuda:0", native=native)
    base = (torch.arange(256, dtype=torch.int32) % 64) * 13 + 0x3C00
    kv = ((base.unsqueeze(0).repeat(128, 1) + torch.randint(-8, 9, (128, 256))) & 0xFFFF).to(torch.uint16).cuda()
    unit = gkv.encode_kv_tensor_gpu(kv)
    gkv.decode_kv_tensor_gpu(unit)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        u = gkv.encode_kv_tensor_gpu(kv)
    t_enc = (time.perf_counter() - t0) / 10 * 1000.0
    t0 = time.perf_counter()
    for _ in range(10):
        gkv.decode_kv_tensor_gpu(u)
    t_dec = (time.perf_counter() - t0) / 10 * 1000.0
    gkv.close()
    print(f"  [Idea 10] GKV1 1-page 64KiB: ratio={u.compression_ratio:.2f}x | encode={t_enc:.2f} ms | decode={t_dec:.2f} ms")

    batch_gkv = Gkv1BatchSm70GpuCodec(max_pages=256, max_raw_bytes_per_page=65536, num_lanes=128, device="cuda:0", native=native)
    try:
        ab = batch_gkv.run_pcie_gen3_ab_benchmark(num_pages=256, num_rows=128, num_cols=256, iters=20)
        print(
            f"  [Idea 10] GKV1 80-SM 256x64KiB (16MiB): ratio={ab['compression_ratio']:.2f}x | "
            f"gpu_enc={ab['gpu_enc_only_ms']:.2f} ms ({ab['gpu_enc_only_gbps']:.1f} GB/s), "
            f"gpu_dec={ab['gpu_dec_only_ms']:.2f} ms ({ab['gpu_dec_only_gbps']:.1f} GB/s)"
        )
        print(
            f"  [Idea 10] PCIe Gen3 Offload D2H: raw={ab['raw_d2h_ms']:.2f} ms ({ab['raw_d2h_gbps']:.1f} GB/s) "
            f"vs GKV1={ab['e2e_offload_ms']:.2f} ms ({ab['e2e_offload_eff_gbps']:.1f} GB/s eff, {ab['offload_speedup']:.2f}x)"
        )
        print(
            f"  [Idea 10] PCIe Gen3 Restore H2D: raw={ab['raw_h2d_ms']:.2f} ms ({ab['raw_h2d_gbps']:.1f} GB/s) "
            f"vs GKV1={ab['e2e_restore_ms']:.2f} ms ({ab['e2e_restore_eff_gbps']:.1f} GB/s eff, {ab['restore_speedup']:.2f}x)"
        )
    finally:
        batch_gkv.close()

    # Idea 11: Real GPU 3-arm Prefill Ring comparison
    arms = RollingPrefillColdRing.run_gpu_3arm_verification()
    for k, st in arms.items():
        print(
            f"  [Idea 11 GPU {k:28s}] bytes={st.dma_bytes_transferred/1e6:6.1f} MB | "
            f"measured={st.ms_elapsed:6.2f} ms | max_err={st.max_abs_err:.6f}"
        )

    # Idea 12: Batched Last-Arriver Router (M=1, 8, 16) + W4A16 NC vs STD GEMV
    router = LastArriverRouter(native=native)
    gw = torch.randn((384, 1024), dtype=torch.float16, device="cuda:0") * 0.1
    gb = torch.randn((384,), dtype=torch.float32, device="cuda:0") * 0.05
    for M in (1, 8, 16):
        x = torch.randn((M, 1024), dtype=torch.float16, device="cuda:0") * 0.2
        lbuf = torch.empty((M, 384), dtype=torch.float32, device="cuda:0")
        bbuf = torch.zeros((M,), dtype=torch.uint32, device="cuda:0")
        for _ in range(10):
            router.forward(x, gw, gb, top_k=6, logits_buf=lbuf, barriers_buf=bbuf)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            router.forward(x, gw, gb, top_k=6, logits_buf=lbuf, barriers_buf=bbuf)
        torch.cuda.synchronize()
        us_r = (time.perf_counter() - t0) / 100 * 1e6
        print(f"  [Idea 12] Last-Arriver Router (M={M:2d}, E=384, H=1024): {us_r:.1f} us/step")

    out_dim, in_dim, group_size = 512, 2048, 128
    a = torch.randn((in_dim,), dtype=torch.float16, device="cuda:0")
    wq = torch.randint(0, 0x7FFF_FFFF, (out_dim, in_dim // 8), dtype=torch.int32, device="cuda:0")
    sc = torch.ones((out_dim, in_dim // group_size), dtype=torch.float16, device="cuda:0") * 0.05
    out = torch.empty((out_dim,), dtype=torch.float16, device="cuda:0")
    for nc in (False, True):
        for _ in range(10):
            native.w4a16_streaming_gemv(a.data_ptr(), wq.data_ptr(), sc.data_ptr(), out.data_ptr(), out_dim, in_dim, group_size, nc)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            native.w4a16_streaming_gemv(a.data_ptr(), wq.data_ptr(), sc.data_ptr(), out.data_ptr(), out_dim, in_dim, group_size, nc)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 200 * 1e3
        print(f"  [Idea 12] W4A16 GEMV (use_nc={nc!s:5s}): {ms:.3f} ms")


if __name__ == "__main__":
    bench_analytical()
    bench_gpu_kernels()
