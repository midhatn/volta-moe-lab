#!/usr/bin/env python3
"""Test 2: Volta Mini-MegaMoE (On-GPU LLEP Planner + Option A Dual-Stream & Option B Persistent Split-SM)."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import torch
from volta_moe_lab.config import load_topology_config
from volta_moe_lab.idea1_roofline import pack_w4a16
from volta_moe_lab.idea2_mini_megamoe import (
    VoltaMiniMegaMoERunner,
    plan_llep_reference,
    reference_w4a16_linear_fp16,
)
from volta_moe_lab.native_lib import ExpertRoutePlanC, VML_MAX_FOREIGN_SLOTS, load_native_lib


def _enable_p2p(world_size: int) -> None:
    if world_size < 2:
        return
    # Touch CUDA context and enable P2P via torch + cuda runtime
    for r in range(world_size):
        torch.cuda.set_device(r)
        _ = torch.empty((1,), device=f"cuda:{r}")
    cudart = ctypes.CDLL("libcudart.so")
    for s in range(world_size):
        cudart.cudaSetDevice(s)
        for d in range(world_size):
            if s == d:
                continue
            can = ctypes.c_int(0)
            cudart.cudaDeviceCanAccessPeer(ctypes.byref(can), s, d)
            if can.value:
                cudart.cudaDeviceEnablePeerAccess(d, 0)
    torch.cuda.set_device(0)


def main() -> int:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print("Need >= 2 CUDA GPUs for P2P Mini-MegaMoE test.")
        return 0

    native = load_native_lib()
    topo = load_topology_config("2x_v100_nv6")
    _enable_p2p(2)
    runner = VoltaMiniMegaMoERunner(native, topo)

    num_experts = 8
    exp_per_rank = 4
    K, N, gs = 256, 128, 128
    # Skewed routing: rank 0's expert 0 gets 1024 tokens; rank 1's experts get ~64 each
    counts_cpu = [
        [512, 16, 16, 16, 16, 16, 16, 16],
        [512, 16, 16, 16, 16, 16, 16, 16],
    ]
    ref_plan = plan_llep_reference(counts_cpu, topo)
    print(f"CPU ref LLEP loads: {ref_plan.rank_total_load} | rank1 foreign slots: {ref_plan.foreign_slots[1]}")
    assert len(ref_plan.foreign_slots[1]) >= 1, "Expected rank 0 hot expert 0 to spill to rank 1"

    # Allocate per-rank P2P count tables & flags
    local_counts = [torch.tensor(counts_cpu[r], dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    count_tables = [torch.zeros((2, num_experts), dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    count_flags = [torch.zeros((2,), dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    table_ptrs = [torch.tensor([t.data_ptr() for t in count_tables], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]
    flag_ptrs = [torch.tensor([f.data_ptr() for f in count_flags], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]
    plan_bufs = [torch.zeros((ctypes.sizeof(ExpertRoutePlanC),), dtype=torch.uint8, device=f"cuda:{r}") for r in range(2)]

    epoch = 1
    for r in range(2):
        with torch.cuda.device(r):
            native.exchange_counts_p2p(r, 2, num_experts, local_counts[r], table_ptrs[r], flag_ptrs[r], epoch)
    for r in range(2):
        with torch.cuda.device(r):
            runner.build_plan_on_gpu(count_tables[r], count_flags[r], plan_bufs[r], epoch)
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)

    plan_struct = ExpertRoutePlanC.from_buffer_copy(plan_bufs[0].cpu().numpy().tobytes())
    gpu_loads = [plan_struct.rank_total_load[0], plan_struct.rank_total_load[1]]
    print(f"GPU LLEP loads:     {gpu_loads} | GPU foreign_used[1]={plan_struct.foreign_used[1]}")
    assert gpu_loads == ref_plan.rank_total_load, f"GPU/CPU LLEP mismatch: {gpu_loads} vs {ref_plan.rank_total_load}"

    # Verify Option A (Dual-Stream) & Option B (Persistent Split-SM) numerical parity for borrowed slot on rank 1
    torch.manual_seed(11)
    W0 = torch.randn((exp_per_rank, N, K), dtype=torch.float16, device="cuda:0") * 0.25
    wq0, sc0, zp0 = pack_w4a16(W0, gs)
    W1 = torch.randn((exp_per_rank, N, K), dtype=torch.float16, device="cuda:1") * 0.25
    wq1, sc1, zp1 = pack_w4a16(W1, gs)

    # Foreign buffers (2 slots on each rank)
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

    M_spilled = int(plan_struct.foreign_token_count[1][0])
    A_spilled = torch.randn((M_spilled, K), dtype=torch.float16, device="cuda:1") * 0.25
    C_spilled = torch.empty((M_spilled, N), dtype=torch.float16, device="cuda:1")

    # Option B test on rank 0 (pushes expert 0) & rank 1 (executes native + borrowed expert 0)
    with torch.cuda.device(0):
        A_n0 = torch.randn((64, K), dtype=torch.float16, device="cuda:0") * 0.25
        C_n0 = torch.empty((64, N), dtype=torch.float16, device="cuda:0")
        runner.run_persistent_split_sm(
            0, epoch, plan_bufs[0],
            A_n0, torch.zeros((exp_per_rank,), dtype=torch.int32, device="cuda:0"),
            torch.tensor([64, 0, 0, 0], dtype=torch.int32, device="cuda:0"),
            wq0, sc0, zp0, C_n0,
            torch.empty((1, K), dtype=torch.float16, device="cuda:0"),
            fwq[0], fsc[0], fzp[0],
            torch.empty((1, N), dtype=torch.float16, device="cuda:0"),
            peer_fwq[0], peer_fsc[0], peer_fzp[0], fready[0], peer_fr[0], counters[0],
            exp_per_rank, N, K, gs,
        )
    with torch.cuda.device(1):
        A_n1 = torch.randn((64, K), dtype=torch.float16, device="cuda:1") * 0.25
        C_n1 = torch.empty((64, N), dtype=torch.float16, device="cuda:1")
        # Place spilled tokens at offset plan_struct.foreign_token_offset[1][0]
        off = int(plan_struct.foreign_token_offset[1][0])
        A_for_full = torch.zeros((off + M_spilled, K), dtype=torch.float16, device="cuda:1")
        A_for_full[off : off + M_spilled].copy_(A_spilled)
        C_for_full = torch.empty((off + M_spilled, N), dtype=torch.float16, device="cuda:1")
        runner.run_persistent_split_sm(
            1, epoch, plan_bufs[1],
            A_n1, torch.zeros((exp_per_rank,), dtype=torch.int32, device="cuda:1"),
            torch.tensor([64, 0, 0, 0], dtype=torch.int32, device="cuda:1"),
            wq1, sc1, zp1, C_n1,
            A_for_full, fwq[1], fsc[1], fzp[1], C_for_full,
            peer_fwq[1], peer_fsc[1], peer_fzp[1], fready[1], peer_fr[1], counters[1],
            exp_per_rank, N, K, gs,
        )

    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)

    borrowed_eid = int(plan_struct.foreign_expert_id[1][0])
    ref_out = reference_w4a16_linear_fp16(
        A_spilled.to("cuda:0"), wq0[borrowed_eid], sc0[borrowed_eid], zp0[borrowed_eid], gs,
    ).to("cuda:1")
    err = (C_for_full[off : off + M_spilled] - ref_out).abs().max().item()
    print(f"Persistent Split-SM borrowed-expert parity (slot 0, eid={borrowed_eid}, M={M_spilled}): max_err={err:.6f}")
    assert err < 1e-2

    # Option A (Dual-Stream Overlap) parity check at epoch=2
    epoch2 = 2
    C_for_optA = torch.zeros_like(C_for_full)
    s0_comp = torch.cuda.Stream(device="cuda:0")
    s0_copy = torch.cuda.Stream(device="cuda:0", priority=-1)
    s1_comp = torch.cuda.Stream(device="cuda:1")
    s1_copy = torch.cuda.Stream(device="cuda:1", priority=-1)
    zero_for_ids = torch.arange(slots, dtype=torch.int32, device="cuda:0")
    zero_for_ids1 = torch.arange(slots, dtype=torch.int32, device="cuda:1")
    for_off1 = torch.tensor([off, 0], dtype=torch.int32, device="cuda:1")
    for_cnt1 = torch.tensor([M_spilled, 0], dtype=torch.int32, device="cuda:1")
    nat_ids0 = torch.arange(exp_per_rank, dtype=torch.int32, device="cuda:0")
    nat_ids1 = torch.arange(exp_per_rank, dtype=torch.int32, device="cuda:1")

    with torch.cuda.device(0):
        runner.run_dual_stream_overlap(
            0, plan_bufs[0],
            A_n0, nat_ids0, torch.zeros((exp_per_rank,), dtype=torch.int32, device="cuda:0"),
            torch.tensor([64, 0, 0, 0], dtype=torch.int32, device="cuda:0"),
            wq0, sc0, zp0, C_n0,
            torch.empty((1, K), dtype=torch.float16, device="cuda:0"),
            zero_for_ids, torch.zeros((slots,), dtype=torch.int32, device="cuda:0"),
            torch.zeros((slots,), dtype=torch.int32, device="cuda:0"),
            fwq[0], fsc[0], fzp[0], torch.empty((1, N), dtype=torch.float16, device="cuda:0"),
            peer_fwq[0], peer_fsc[0], peer_fzp[0], fready[0], peer_fr[0],
            exp_per_rank, N, K, gs, epoch2, s0_comp, s0_copy,
        )
    with torch.cuda.device(1):
        runner.run_dual_stream_overlap(
            1, plan_bufs[1],
            A_n1, nat_ids1, torch.zeros((exp_per_rank,), dtype=torch.int32, device="cuda:1"),
            torch.tensor([64, 0, 0, 0], dtype=torch.int32, device="cuda:1"),
            wq1, sc1, zp1, C_n1,
            A_for_full, zero_for_ids1, for_off1, for_cnt1,
            fwq[1], fsc[1], fzp[1], C_for_optA,
            peer_fwq[1], peer_fsc[1], peer_fzp[1], fready[1], peer_fr[1],
            exp_per_rank, N, K, gs, epoch2, s1_comp, s1_copy,
        )
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    err_a = (C_for_optA[off : off + M_spilled] - ref_out).abs().max().item()
    print(f"Dual-Stream Overlap borrowed-expert parity (slot 0, eid={borrowed_eid}, M={M_spilled}): max_err={err_a:.6f}")
    assert err_a < 1e-2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
