#!/usr/bin/env python3
"""Option 1 Verification: MarlinOptionAMegaMoELayer numerical parity vs Static Unbalanced 1Cat-vLLM Marlin."""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import torch
from volta_moe_lab.config import load_topology_config
from volta_moe_lab.marlin_megamoe import (
    MarlinOptionAMegaMoELayer,
    MarlinSharedForeignSlotPool,
    quantize_experts_to_marlin_u4b8,
)
from volta_moe_lab.native_lib import load_native_lib


def _enable_p2p(world_size: int) -> None:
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


def check_shape(H: int, I: int, num_experts: int = 8, T_per_gpu: int = 512, top_k: int = 2) -> None:
    native = load_native_lib()
    topo = load_topology_config("2x_v100_nv6")
    epr = num_experts // 2
    torch.manual_seed(123)

    rank_banks = []
    pools = []
    for r in range(2):
        w1 = torch.randn((epr, 2 * I, H), dtype=torch.float16, device=f"cuda:{r}") * 0.03
        w2 = torch.randn((epr, H, I), dtype=torch.float16, device=f"cuda:{r}") * 0.03
        rank_banks.append(quantize_experts_to_marlin_u4b8(w1, w2, group_size=128))
        pools.append(MarlinSharedForeignSlotPool(r, topo.shared_foreign_slots, H, I, group_size=128, num_banks=2, native=native))

    layer = MarlinOptionAMegaMoELayer(native, topo, rank_banks, pools)

    xs, ids_l, ws_l = [], [], []
    for r in range(2):
        x = torch.randn((T_per_gpu, H), dtype=torch.float16, device=f"cuda:{r}") * 0.2
        # Heavy skew: 85% route to GPU 0's expert 0, remainder spread
        ids = torch.zeros((T_per_gpu, top_k), dtype=torch.int32, device=f"cuda:{r}")
        hot_rows = int(T_per_gpu * 0.85)
        ids[:hot_rows, 0] = 0
        ids[hot_rows:, 0] = torch.randint(1, num_experts, (T_per_gpu - hot_rows,), dtype=torch.int32, device=f"cuda:{r}")
        if top_k > 1:
            ids[:, 1:] = torch.randint(1, num_experts, (T_per_gpu, top_k - 1), dtype=torch.int32, device=f"cuda:{r}")
        w = torch.full((T_per_gpu, top_k), 1.0 / top_k, dtype=torch.float32, device=f"cuda:{r}")
        xs.append(x); ids_l.append(ids); ws_l.append(w)

    ref_outs = layer.forward_static_unbalanced(xs, ids_l, ws_l)
    opt_a_outs, plan = layer.forward_option_a(xs, ids_l, ws_l, layer_id=0)

    err0 = (opt_a_outs[0] - ref_outs[0]).abs().max().item()
    err1 = (opt_a_outs[1] - ref_outs[1]).abs().max().item()
    print(f"[Option 1 Parity H={H}, I={I}, top_k={top_k}] rank_loads={[plan.rank_total_load[0], plan.rank_total_load[1]]} "
          f"foreign_used1={plan.foreign_used[1]} | max_err=({err0:.6f}, {err1:.6f})")
    assert plan.foreign_used[1] >= 1, "Expected skewed hot expert 0 to spill to GPU 1"
    assert err0 < 1e-2 and err1 < 1e-2, f"Parity failed: {(err0, err1)}"


def main() -> int:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print("Need 2 GPUs for Marlin Option A P2P test; skipping.")
        return 0
    try:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe  # noqa: F401
    except ImportError as exc:
        print(f"Optional 1Cat-vLLM sm_70 Marlin op unavailable ({exc}); skipping.")
        return 0
    _enable_p2p(2)
    check_shape(H=4096, I=2048, num_experts=8, T_per_gpu=512, top_k=2)
    check_shape(H=5120, I=2304, num_experts=8, T_per_gpu=512, top_k=2)
    print("Option 1 MarlinOptionAMegaMoE parity: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
