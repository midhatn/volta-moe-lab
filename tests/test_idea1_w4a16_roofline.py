#!/usr/bin/env python3
"""Test 1: W4A16 sm_70 WMMA grouped GEMM + SwiGLU parity & roofline table."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import torch
from volta_moe_lab.idea1_roofline import (
    HARDWARE_SPECS,
    analyze_expert_overlap,
    pack_w4a16,
    unpack_w4a16,
)
from volta_moe_lab.idea2_mini_megamoe import reference_w4a16_linear_fp16
from volta_moe_lab.native_lib import load_native_lib


def main() -> int:
    print("=== Idea 1: Roofline Table (H=4096, I=2048, W4A16 vs NVFP4) ===")
    for key, bits in [
        ("GB300_NVFP4", 4.0),
        ("V100_2X_NV6_W4A16", 4.0),
        ("V100_8X_1BRICK_W4A16", 4.0),
        ("V100_PCIE_NVDRIVER_W4A16", 4.0),
    ]:
        hw = HARDWARE_SPECS[key]
        rows = analyze_expert_overlap(hw, tokens_list=[32, 1024, 4096], bits=bits)
        print(f"\n{hw.name} (device ratio = {hw.device_flop_per_byte_link:.0f} FLOP/B):")
        for r in rows:
            print(f"  T={r['tokens']:4d} | wire={r['wire_us']:6.1f}us | compute={r['compute_us']:7.1f}us | "
                  f"ratio={r['overlap_ratio_compute_vs_wire']:5.2f}x | hides_copy={r['hides_copy']}")

    if not torch.cuda.is_available():
        print("CUDA unavailable; skipped GPU kernel check.")
        return 0

    native = load_native_lib()
    torch.manual_seed(7)
    dev = torch.device("cuda:0")
    E, M0, M1, K, N, gs = 2, 37, 65, 256, 128, 128
    M_total = M0 + M1
    A = torch.randn((M_total, K), dtype=torch.float16, device=dev) * 0.25
    W = torch.randn((E, N, K), dtype=torch.float16, device=dev) * 0.25
    wq, sc, zp = pack_w4a16(W, group_size=gs)

    dq_err = (unpack_w4a16(wq, sc, zp, gs) - W).abs().mean().item()
    assert dq_err < 0.05, f"Unexpected quant error: {dq_err}"

    C = torch.empty((M_total, N), dtype=torch.float16, device=dev)
    eids = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    offs = torch.tensor([0, M0], dtype=torch.int32, device=dev)
    cnts = torch.tensor([M0, M1], dtype=torch.int32, device=dev)

    native.w4a16_grouped_gemm_fp16(A, wq, sc, zp, C, eids, offs, cnts, num_active_slots=2, N=N, K=K, group_size=gs)
    torch.cuda.synchronize()

    ref0 = reference_w4a16_linear_fp16(A[:M0], wq[0], sc[0], zp[0], gs)
    ref1 = reference_w4a16_linear_fp16(A[M0:], wq[1], sc[1], zp[1], gs)
    ref = torch.cat([ref0, ref1], dim=0)
    max_err = (C - ref).abs().max().item()
    print(f"\nGrouped W4A16 sm_70 WMMA parity: max_abs_err={max_err:.6f}")
    assert max_err < 1e-2, f"W4A16 WMMA mismatch: {max_err}"

    # Check SwiGLU kernel
    gate_up = torch.randn((M_total, N), dtype=torch.float16, device=dev)
    sw_out = torch.empty((M_total, N // 2), dtype=torch.float16, device=dev)
    native.swiglu_fp16(gate_up, sw_out, M_total, N // 2)
    torch.cuda.synchronize()
    g = gate_up[:, : N // 2].float()
    u = gate_up[:, N // 2 :].float()
    sw_ref = (torch.nn.functional.silu(g) * u).to(torch.float16)
    sw_err = (sw_out - sw_ref).abs().max().item()
    print(f"SwiGLU sm_70 parity: max_abs_err={sw_err:.6f}")
    assert sw_err < 1e-2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
