#!/usr/bin/env python3
"""Test 5: Decode Custom P2P AllReduce (1-shot & 2-shot), Hot-TP/Cold-EP Partition, and EasyBalance."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import torch
from volta_moe_lab.idea5_decode_hybrid import (
    EasyBalanceScheduler,
    HybridHotTPColdEPMoE,
    VoltaP2PAllReduce,
)
from volta_moe_lab.native_lib import VML_MAX_RANKS, load_native_lib


def _enable_p2p(world_size: int) -> None:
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


def main() -> int:
    # 1. EasyBalance cross-layer schedule check (CPU simulation)
    eb = EasyBalanceScheduler(world_size=4)
    workloads = [
        (0, 0, [900, 100, 100, 100]),
        (0, 1, [100, 900, 100, 100]),
        (1, 0, [100, 100, 900, 100]),
        (1, 1, [100, 100, 100, 900]),
    ]
    steps = eb.schedule(workloads, max_joint_items=2)
    print(f"EasyBalance steps={len(steps)} | step0={steps[0]}")
    assert all(s.imbalance_ratio <= 1.8 for s in steps)

    if not torch.cuda.is_available():
        return 0
    native = load_native_lib()

    # 2. Hot-TP / Cold-EP partition kernel check
    part = HybridHotTPColdEPMoE(native, num_experts=16, hot_expert_ids=[0, 5])
    topk = torch.tensor([[0, 3], [5, 7], [2, 0]], dtype=torch.int32, device="cuda:0")
    h_idx, c_idx, h_cnt, c_cnt = part.partition_on_gpu(topk)
    torch.cuda.synchronize()
    assert int(h_cnt.item()) == 3 and int(c_cnt.item()) == 3, (h_cnt.item(), c_cnt.item())
    print(f"Hot-TP/Cold-EP partition: hot={h_cnt.item()} cold={c_cnt.item()} (PASS)")

    # 3. 1-shot & 2-shot P2P AllReduce across 2 V100s
    if torch.cuda.device_count() < 2:
        print("Single GPU detected; skipped 2-GPU P2P AllReduce check.")
        return 0
    _enable_p2p(2)
    ar = VoltaP2PAllReduce(native)

    max_elems = 262144  # supports up to 512 KB (2-shot needs 2*max_elems)
    symm = [torch.zeros((2 * max_elems,), dtype=torch.float16, device=f"cuda:{r}") for r in range(2)]
    flags = [torch.zeros((VML_MAX_RANKS + 4,), dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    symm_ptrs = [torch.tensor([t.data_ptr() for t in symm], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]
    flag_ptrs = [torch.tensor([f.data_ptr() for f in flags], dtype=torch.int64, device=f"cuda:{r}") for r in range(2)]

    epoch = 1
    for n_elems, expected_mode in [(4096, "1shot"), (200000, "2shot")]:
        x0 = torch.randn((n_elems,), dtype=torch.float16, device="cuda:0") * 0.5
        x1 = torch.randn((n_elems,), dtype=torch.float16, device="cuda:1") * 0.5
        o0 = torch.empty_like(x0)
        o1 = torch.empty_like(x1)
        ref = (x0.float().cpu() + x1.float().cpu()).to(torch.float16)

        with torch.cuda.device(0):
            m0 = ar.allreduce_fp16(0, 2, x0, o0, symm_ptrs[0], flag_ptrs[0], flags[0], epoch)
        with torch.cuda.device(1):
            m1 = ar.allreduce_fp16(1, 2, x1, o1, symm_ptrs[1], flag_ptrs[1], flags[1], epoch)
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        epoch += 1

        err0 = (o0.cpu() - ref).abs().max().item()
        err1 = (o1.cpu() - ref).abs().max().item()
        print(f"P2P AllReduce n_elems={n_elems} mode={m0}/{m1}: err0={err0:.5f} err1={err1:.5f}")
        assert m0 == expected_mode and err0 < 1e-2 and err1 < 1e-2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
