#!/usr/bin/env python3
"""End-to-end microbenchmark suite across all 6 Volta MoE Lab ideas (2x or 8x V100)."""

from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import torch
from volta_moe_lab.config import load_topology_config
from volta_moe_lab.idea1_roofline import expert_weight_bytes, pack_w4a16
from volta_moe_lab.idea2_mini_megamoe import VoltaMiniMegaMoERunner, plan_llep_reference
from volta_moe_lab.idea3_foreign_slots import SharedForeignSlotPool, compute_vram_savings
from volta_moe_lab.idea4_topology_relay import TopologyPlanner
from volta_moe_lab.idea5_decode_hybrid import EasyBalanceScheduler, VoltaP2PAllReduce
from volta_moe_lab.idea6_hybrid_stack import HostToForeignSlotPrefetcher, probe_hybrid_stack
from volta_moe_lab.native_lib import ExpertRoutePlanC, VML_MAX_FOREIGN_SLOTS, VML_MAX_RANKS, load_native_lib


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


def bench_ms(fn, warmup: int = 5, iters: int = 20, sync_devices: tuple[int, ...] = (0,)) -> float:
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


def run_idea1_bench(native) -> dict:
    print("\n=== [Idea 1] 1Cat-vLLM sm70 Marlin W4A16 vs libvolta_moe WMMA vs NV6 Wire ===")
    results = {"marlin": {}, "wmma_ref": {}}
    dev = torch.device("cuda:0")

    # Measure 1Cat-vLLM production sm70 Marlin W4A16 MoE GEMM if available
    try:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
        from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
        from vllm.scalar_type import scalar_types

        H, I, E, topk, gs = 4096, 2048, 4, 1, 128
        w1 = torch.randn((E, 2 * I, H), dtype=torch.float16, device=dev) * 0.05
        w2 = torch.randn((E, H, I), dtype=torch.float16, device=dev) * 0.05
        w1_q, w1_s, w1_g, w1_si = [], [], [], []
        w2_q, w2_s, w2_g, w2_si = [], [], [], []
        for i in range(E):
            _, q1, s1, g1, si1, _ = marlin_quantize(w1[i].t().contiguous(), scalar_types.uint4b8, gs, False)
            _, q2, s2, g2, si2, _ = marlin_quantize(w2[i].t().contiguous(), scalar_types.uint4b8, gs, False)
            w1_q.append(q1); w1_s.append(s1); w1_g.append(g1); w1_si.append(si1)
            w2_q.append(q2); w2_s.append(s2); w2_g.append(g2); w2_si.append(si2)
        w1_qt = torch.stack(w1_q); w1_st = torch.stack(w1_s); w1_gt = torch.stack(w1_g); w1_sit = torch.stack(w1_si)
        w2_qt = torch.stack(w2_q); w2_st = torch.stack(w2_s); w2_gt = torch.stack(w2_g); w2_sit = torch.stack(w2_si)

        for T in (32, 256, 1024, 4096, 8192):
            x = torch.randn((T, H), dtype=torch.float16, device=dev) * 0.1
            topk_w = torch.ones((T, topk), dtype=torch.float32, device=dev)
            topk_ids = torch.zeros((T, topk), dtype=torch.int32, device=dev)

            def _call():
                return fused_marlin_moe(
                    x, w1_qt, w2_qt, None, None, w1_st, w2_st,
                    topk_w, topk_ids, quant_type_id=scalar_types.uint4b8.id,
                    global_num_experts=E,
                    g_idx1=w1_gt, g_idx2=w2_gt, sort_indices1=w1_sit, sort_indices2=w2_sit,
                    is_k_full=True,
                )

            ms = bench_ms(_call, warmup=3, iters=10, sync_devices=(0,))
            flops = 6.0 * T * H * I
            tflops = (flops / (ms / 1e3)) / 1e12
            results["marlin"][T] = (ms, tflops)
            print(f"  [1Cat Marlin sm70] T={T:4d} (H=4096,I=2048 SwiGLU): {ms*1000:8.1f} us ({tflops:5.1f} TFLOPS eff)")
    except Exception as exc:
        print(f"  [1Cat Marlin sm70] skipped ({exc})")

    # Also measure our reference sm70 WMMA grouped GEMM on 1x [4096, 4096]
    K, N, gs = 4096, 4096, 128
    W = torch.randn((1, N, K), dtype=torch.float16, device=dev) * 0.1
    wq, sc, zp = pack_w4a16(W, gs)
    eids = torch.tensor([0], dtype=torch.int32, device=dev)
    offs = torch.tensor([0], dtype=torch.int32, device=dev)
    for T in (32, 256, 1024, 4096):
        A = torch.randn((T, K), dtype=torch.float16, device=dev) * 0.1
        C = torch.empty((T, N), dtype=torch.float16, device=dev)
        cnts = torch.tensor([T], dtype=torch.int32, device=dev)
        ms = bench_ms(
            lambda: native.w4a16_grouped_gemm_fp16(A, wq, sc, zp, C, eids, offs, cnts, 1, N, K, gs),
            warmup=2, iters=5, sync_devices=(0,),
        )
        results["wmma_ref"][T] = ms
        print(f"  [libvolta_moe WMMA] T={T:4d} (1x 4096x4096):         {ms*1000:8.1f} us")
    return results


def run_idea2_bench(native) -> dict:
    print("\n=== [Idea 2] Skewed 2-GPU Prefill MoE: Unbalanced Static EP vs Option A & Option B ===")
    topo = load_topology_config("2x_v100_nv6")
    runner = VoltaMiniMegaMoERunner(native, topo)

    num_experts, exp_per_rank = 16, 8
    K, N, gs = 2048, 2048, 128
    T_per_gpu = 2048  # total 4096 tokens across 2 GPUs; skewed 85% -> expert 0 on GPU 0
    hot_tokens = int(T_per_gpu * 0.85)  # 1740 per GPU -> 3480 total on expert 0
    cold_tokens = T_per_gpu - hot_tokens  # 308 per GPU -> spread across rest

    counts_row = [hot_tokens] + [cold_tokens // (num_experts - 1)] * (num_experts - 1)
    counts_row[-1] += cold_tokens - sum(counts_row[1:])
    counts_cpu = [counts_row, list(counts_row)]
    ref_plan = plan_llep_reference(counts_cpu, topo)

    local_counts = [torch.tensor(counts_cpu[r], dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    count_tables = [torch.zeros((2, num_experts), dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    count_flags = [torch.zeros((2,), dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    table_ptrs = [torch.tensor([t.data_ptr() for t in count_tables], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]
    flag_ptrs = [torch.tensor([f.data_ptr() for f in count_flags], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]
    plan_bufs = [torch.zeros((ctypes.sizeof(ExpertRoutePlanC),), dtype=torch.uint8, device=f"cuda:{r}") for r in range(2)]

    # Generate GPU LLEP plan
    for r in range(2):
        with torch.cuda.device(r):
            native.exchange_counts_p2p(r, 2, num_experts, local_counts[r], table_ptrs[r], flag_ptrs[r], 1)
            runner.build_plan_on_gpu(count_tables[r], count_flags[r], plan_bufs[r], 1)
    torch.cuda.synchronize(0); torch.cuda.synchronize(1)
    p = ExpertRoutePlanC.from_buffer_copy(plan_bufs[0].cpu().numpy().tobytes())

    W = [torch.randn((exp_per_rank, N, K), dtype=torch.float16, device=f"cuda:{r}") * 0.1 for r in range(2)]
    packed = [pack_w4a16(W[r], gs) for r in range(2)]
    wq = [x[0] for x in packed]; sc = [x[1] for x in packed]; zp = [x[2] for x in packed]

    slots = topo.shared_foreign_slots
    fwq = [torch.zeros((slots, N, K // 8), dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    fsc = [torch.zeros((slots, N, K // gs), dtype=torch.float16, device=f"cuda:{r}") for r in range(2)]
    fzp = [torch.zeros((slots, N, K // gs), dtype=torch.float16, device=f"cuda:{r}") for r in range(2)]
    fready = [torch.zeros((slots,), dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    counters = [torch.zeros((1 + VML_MAX_FOREIGN_SLOTS,), dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    peer_fwq = [torch.tensor([t.data_ptr() for t in fwq], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]
    peer_fsc = [torch.tensor([t.data_ptr() for t in fsc], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]
    peer_fzp = [torch.tensor([t.data_ptr() for t in fzp], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]
    peer_fr = [torch.tensor([t.data_ptr() for t in fready], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]

    # Unbalanced Static EP: GPU 0 processes all expert_total_load[0..7], GPU 1 processes expert_total_load[8..15]
    unbal_counts = [
        [p.expert_total_load[e] for e in range(exp_per_rank)],
        [p.expert_total_load[exp_per_rank + e] for e in range(exp_per_rank)],
    ]
    bal_native_counts = [
        [p.home_tokens[e] for e in range(exp_per_rank)],
        [p.home_tokens[exp_per_rank + e] for e in range(exp_per_rank)],
    ]

    def _make_offsets(cnts):
        off, cur = [], 0
        for c in cnts:
            off.append(cur); cur += c
        return off, cur

    unbal_off0, unbal_m0 = _make_offsets(unbal_counts[0])
    unbal_off1, unbal_m1 = _make_offsets(unbal_counts[1])
    bal_off0, bal_m0 = _make_offsets(bal_native_counts[0])
    bal_off1, bal_m1 = _make_offsets(bal_native_counts[1])

    A_u0 = torch.randn((unbal_m0, K), dtype=torch.float16, device="cuda:0") * 0.1
    C_u0 = torch.empty((unbal_m0, N), dtype=torch.float16, device="cuda:0")
    A_u1 = torch.randn((unbal_m1, K), dtype=torch.float16, device="cuda:1") * 0.1
    C_u1 = torch.empty((unbal_m1, N), dtype=torch.float16, device="cuda:1")

    ids_0 = torch.arange(exp_per_rank, dtype=torch.int32, device="cuda:0")
    ids_1 = torch.arange(exp_per_rank, dtype=torch.int32, device="cuda:1")
    u_off_t = [torch.tensor(unbal_off0, dtype=torch.int32, device="cuda:0"), torch.tensor(unbal_off1, dtype=torch.int32, device="cuda:1")]
    u_cnt_t = [torch.tensor(unbal_counts[0], dtype=torch.int32, device="cuda:0"), torch.tensor(unbal_counts[1], dtype=torch.int32, device="cuda:1")]

    def _run_unbalanced():
        with torch.cuda.device(0):
            native.w4a16_grouped_gemm_fp16(A_u0, wq[0], sc[0], zp[0], C_u0, ids_0, u_off_t[0], u_cnt_t[0], exp_per_rank, N, K, gs)
        with torch.cuda.device(1):
            native.w4a16_grouped_gemm_fp16(A_u1, wq[1], sc[1], zp[1], C_u1, ids_1, u_off_t[1], u_cnt_t[1], exp_per_rank, N, K, gs)

    unbal_ms = bench_ms(_run_unbalanced, warmup=2, iters=5, sync_devices=(0, 1))

    A_b0 = torch.randn((bal_m0, K), dtype=torch.float16, device="cuda:0") * 0.1
    C_b0 = torch.empty((bal_m0, N), dtype=torch.float16, device="cuda:0")
    A_b1 = torch.randn((bal_m1, K), dtype=torch.float16, device="cuda:1") * 0.1
    C_b1 = torch.empty((bal_m1, N), dtype=torch.float16, device="cuda:1")
    b_off_t = [torch.tensor(bal_off0, dtype=torch.int32, device="cuda:0"), torch.tensor(bal_off1, dtype=torch.int32, device="cuda:1")]
    b_cnt_t = [torch.tensor(bal_native_counts[0], dtype=torch.int32, device="cuda:0"), torch.tensor(bal_native_counts[1], dtype=torch.int32, device="cuda:1")]

    for_m = [sum(p.foreign_token_count[r][s] for s in range(p.foreign_used[r])) for r in range(2)]
    A_for = [torch.randn((max(1, p.foreign_token_offset[r][max(0, p.foreign_used[r]-1)] + for_m[r]), K), dtype=torch.float16, device=f"cuda:{r}") * 0.1 for r in range(2)]
    C_for = [torch.empty((A_for[r].shape[0], N), dtype=torch.float16, device=f"cuda:{r}") for r in range(2)]
    f_ids = [torch.arange(slots, dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    f_off = [torch.tensor([p.foreign_token_offset[r][s] for s in range(slots)], dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    f_cnt = [torch.tensor([p.foreign_token_count[r][s] for s in range(slots)], dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]

    s_comp = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(2)]
    s_copy = [torch.cuda.Stream(device=f"cuda:{r}", priority=-1) for r in range(2)]
    ep = [10]

    def _run_opt_a():
        ep[0] += 1
        e = ep[0]
        for r in range(2):
            with torch.cuda.device(r):
                runner.run_dual_stream_overlap(
                    r, plan_bufs[r],
                    A_b0 if r == 0 else A_b1, ids_0 if r == 0 else ids_1, b_off_t[r], b_cnt_t[r],
                    wq[r], sc[r], zp[r], C_b0 if r == 0 else C_b1,
                    A_for[r], f_ids[r], f_off[r], f_cnt[r],
                    fwq[r], fsc[r], fzp[r], C_for[r],
                    peer_fwq[r], peer_fsc[r], peer_fzp[r], fready[r], peer_fr[r],
                    exp_per_rank, N, K, gs, e, s_comp[r], s_copy[r],
                )
        for r in range(2):
            s_comp[r].synchronize()
            s_copy[r].synchronize()

    opt_a_ms = bench_ms(_run_opt_a, warmup=2, iters=5, sync_devices=(0, 1))

    def _run_opt_b():
        ep[0] += 1
        e = ep[0]
        for r in range(2):
            with torch.cuda.device(r):
                counters[r].zero_()
                runner.run_persistent_split_sm(
                    r, e, plan_bufs[r],
                    A_b0 if r == 0 else A_b1, b_off_t[r], b_cnt_t[r],
                    wq[r], sc[r], zp[r], C_b0 if r == 0 else C_b1,
                    A_for[r], fwq[r], fsc[r], fzp[r], C_for[r],
                    peer_fwq[r], peer_fsc[r], peer_fzp[r], fready[r], peer_fr[r], counters[r],
                    exp_per_rank, N, K, gs,
                )

    opt_b_ms = bench_ms(_run_opt_b, warmup=2, iters=5, sync_devices=(0, 1))
    print(f"  Unbalanced loads={[sum(unbal_counts[0]), sum(unbal_counts[1])]} -> Balanced loads={[p.rank_total_load[0], p.rank_total_load[1]]}")
    print(f"  Static Unbalanced EP:          {unbal_ms:7.2f} ms")
    print(f"  Option A (Dual-Stream):        {opt_a_ms:7.2f} ms ({unbal_ms / opt_a_ms:.2f}x speedup)")
    print(f"  Option B (Persistent Split-SM):{opt_b_ms:7.2f} ms ({unbal_ms / opt_b_ms:.2f}x speedup)")
    return {"unbal_ms": unbal_ms, "opt_a_ms": opt_a_ms, "opt_b_ms": opt_b_ms}


def run_idea3_bench(native) -> dict:
    print("\n=== [Idea 3] Shared Foreign Slots VRAM & CUDA Graph Replay Overhead ===")
    sav = compute_vram_savings(num_layers=43, slots_per_rank=2, hidden=4096, intermediate=2048, bits=4.0)
    pool = SharedForeignSlotPool(device_id=0, num_slots=2, N=4096, K=4096, group_size=128, num_banks=2, native=native)
    s = torch.cuda.Stream(device="cuda:0")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        pool.acquire_bank_for_layer(0, 100, stream=s)
        pool.ready_flags_banks[0].fill_(100)
    torch.cuda.synchronize()
    with torch.cuda.graph(g, stream=s):
        pool.acquire_bank_for_layer(0, 100, stream=s)
        pool.ready_flags_banks[0].fill_(100)
    replay_ms = bench_ms(lambda: g.replay(), warmup=10, iters=100, sync_devices=(0,))
    print(f"  43L x 2 slots VRAM: {sav.per_layer_resident_mb:.1f} MB -> {sav.shared_banks_2_mb:.1f} MB ({sav.vram_savings_ratio:.1f}x reduction)")
    print(f"  CUDA Graph bank-acquire replay latency: {replay_ms*1000:.2f} us")
    return {"vram_saved_mb": sav.vram_saved_mb, "replay_us": replay_ms * 1000.0}


def run_idea4_bench() -> dict:
    print("\n=== [Idea 4] 8x V100-SXM2 Hybrid Cube-Mesh Skew & Binomial Relay Simulation ===")
    topo_8x = TopologyPlanner.for_profile("8x_v100_sxm2")
    num_exp = 64
    regimes = {}

    # 1. Moderate skew (Zipf-like)
    zipf_row = [int(4096 / ((i % 8) + 1) ** 1.3) for i in range(num_exp)]
    regimes["moderate_zipf"] = [zipf_row for _ in range(8)]

    # 2. Heavy 80% -> 4 hot experts on rank 0 (4096 tok/GPU -> 32768 total)
    row_80_4 = [128] * num_exp
    for h in range(4):
        row_80_4[h] = 8192 // 4
    regimes["skew_80pct_4exp"] = [list(row_80_4) for _ in range(8)]

    # 3. Extreme hotspot -> 1 expert on rank 0 forcing 2-hop relay to reach far ranks
    row_ext1 = [16] * num_exp
    row_ext1[0] = 4096
    regimes["extreme_1hot"] = [list(row_ext1) for _ in range(8)]

    out = {}
    for name, mat in regimes.items():
        rep = topo_8x.plan_and_summarize(mat)
        out[name] = rep
        print(f"  [{name:16s}] imb: {rep.raw_imbalance:.3f}x -> {rep.balanced_imbalance:.3f}x | "
              f"stage1={rep.stage1_direct_pushes}, stage2_relay={rep.stage2_relayed_pushes} | "
              f"max_fanout: naive={rep.max_owner_fanout_naive} -> relay={rep.max_owner_fanout_with_relay}")
    return out


def run_idea5_bench(native) -> dict:
    print("\n=== [Idea 5] Decode Direct P2P Custom AllReduce (1-shot/2-shot) vs NCCL + EasyBalance ===")
    ar = VoltaP2PAllReduce(native)
    max_elems = 4 * 1024 * 1024  # 8 MiB FP16
    symm = [torch.zeros((2 * max_elems,), dtype=torch.float16, device=f"cuda:{r}") for r in range(2)]
    flags = [torch.zeros((VML_MAX_RANKS + 4,), dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    symm_ptrs = [torch.tensor([t.data_ptr() for t in symm], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]
    flag_ptrs = [torch.tensor([f.data_ptr() for f in flags], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]

    has_nccl = hasattr(torch.cuda, "nccl")
    payload_bytes = [4096, 16384, 65536, 262144, 524288, 2 * 1024 * 1024, 8 * 1024 * 1024]
    epoch = [1]
    rows = []

    for nbytes in payload_bytes:
        nelems = nbytes // 2
        x0 = torch.randn((nelems,), dtype=torch.float16, device="cuda:0") * 0.2
        x1 = torch.randn((nelems,), dtype=torch.float16, device="cuda:1") * 0.2
        o0 = torch.empty_like(x0)
        o1 = torch.empty_like(x1)
        mode_used = ["?"]

        def _run_p2p():
            epoch[0] += 1
            ep = epoch[0]
            with torch.cuda.device(0):
                mode_used[0] = ar.allreduce_fp16(0, 2, x0, o0, symm_ptrs[0], flag_ptrs[0], flags[0], ep)
            with torch.cuda.device(1):
                ar.allreduce_fp16(1, 2, x1, o1, symm_ptrs[1], flag_ptrs[1], flags[1], ep)

        p2p_ms = bench_ms(_run_p2p, warmup=5, iters=30, sync_devices=(0, 1))
        p2p_us = p2p_ms * 1000.0
        # Ring-equivalent AllReduce busBW factor = 2 * (N - 1) / N = 1.0 for N=2
        bus_gbps = (nbytes / (p2p_ms / 1e3)) / 1e9

        nccl_us = None
        if has_nccl:
            n0 = x0.clone(); n1 = x1.clone()
            nccl_ms = bench_ms(lambda: torch.cuda.nccl.all_reduce([n0, n1]), warmup=5, iters=30, sync_devices=(0, 1))
            nccl_us = nccl_ms * 1000.0
        rows.append((nbytes, mode_used[0], p2p_us, bus_gbps, nccl_us))
        nccl_str = f" | NCCL={nccl_us:7.1f} us" if nccl_us is not None else ""
        print(f"  Size={nbytes // 1024:4d} KiB ({mode_used[0]:5s}): P2P={p2p_us:7.1f} us ({bus_gbps:6.2f} GB/s){nccl_str}")

    eb = EasyBalanceScheduler(world_size=8)
    workloads = [
        (0, 0, [3000, 200, 200, 200, 200, 200, 200, 200]),
        (0, 1, [200, 3000, 200, 200, 200, 200, 200, 200]),
        (1, 0, [200, 200, 3000, 200, 200, 200, 200, 200]),
        (1, 1, [200, 200, 200, 3000, 200, 200, 200, 200]),
    ]
    raw_peak = max(workloads[0][2]) / (sum(workloads[0][2]) / 8)
    steps = eb.schedule(workloads, max_joint_items=2)
    print(f"  EasyBalance 8-rank cross-layer imbalance: {raw_peak:.2f}x -> {steps[0].imbalance_ratio:.2f}x (0 bytes copied)")
    return {"allreduce": rows, "easybalance": (raw_peak, steps[0].imbalance_ratio)}


def run_idea6_bench(native) -> dict:
    print("\n=== [Idea 6] Hybrid Stack + Host-RAM -> ForeignSlot Async Prefetcher ===")
    status = probe_hybrid_stack()
    print(f"  Stack: {status}")

    # 13 MiB W4A16 expert pinned host -> V100 foreign slot transfer
    N, K, gs = 4096, 4096, 128
    pool = SharedForeignSlotPool(device_id=0, num_slots=2, N=N, K=K, group_size=gs, num_banks=2, native=native)
    prefetcher = HostToForeignSlotPrefetcher(pool)

    host_wq = torch.randint(0, 100, (N, K // 8), dtype=torch.int32).pin_memory()
    host_sc = torch.ones((N, K // gs), dtype=torch.float16).pin_memory()
    host_zp = torch.zeros((N, K // gs), dtype=torch.float16).pin_memory()
    total_bytes = host_wq.numel() * 4 + host_sc.numel() * 2 + host_zp.numel() * 2

    comp_stream = torch.cuda.current_stream(device="cuda:0")

    def _prefetch():
        ev = prefetcher.prefetch_expert_async(1, 0, host_wq, host_sc, host_zp)
        prefetcher.wait_prefetch(comp_stream, ev)

    ms = bench_ms(_prefetch, warmup=3, iters=15, sync_devices=(0,))
    gbps = (total_bytes / (ms / 1e3)) / 1e9
    print(f"  Host->ForeignSlot ({total_bytes/(1024*1024):.2f} MiB): {ms*1000:.1f} us ({gbps:.2f} GB/s PCIe)")
    return {"host_prefetch_ms": ms, "host_prefetch_gbps": gbps}


def main() -> int:
    enable_p2p(torch.cuda.device_count())
    native = load_native_lib()
    run_idea1_bench(native)
    if torch.cuda.device_count() >= 2:
        run_idea2_bench(native)
    run_idea3_bench(native)
    run_idea4_bench()
    if torch.cuda.device_count() >= 2:
        run_idea5_bench(native)
    run_idea6_bench(native)
    print("\n=== ALL 6 BENCHMARKS COMPLETE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
