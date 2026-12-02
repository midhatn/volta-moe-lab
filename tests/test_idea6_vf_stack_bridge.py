#!/usr/bin/env python3
"""Test 6: Hybrid Stack (volta-forever Control Plane + Native sm_70 Leaves + Host->Foreign Prefetch)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import torch
from volta_moe_lab.idea3_foreign_slots import SharedForeignSlotPool
from volta_moe_lab.idea6_hybrid_stack import (
    HostToForeignSlotPrefetcher,
    Sm70LeafDispatch,
    build_vf_command,
    probe_hybrid_stack,
)
from volta_moe_lab.native_lib import load_native_lib


def main() -> int:
    status = probe_hybrid_stack()
    print(f"HybridStackStatus: {status}")
    print("Example vf launch:", " ".join(build_vf_command(["python", "-m", "vllm.entrypoints.openai.api_server", "--tp", "2"])))

    if not torch.cuda.is_available():
        return 0

    native = load_native_lib()
    dispatch = Sm70LeafDispatch(native)
    print(f"Selected sm_70 leaf backend: {dispatch.backend_name}")

    pool = SharedForeignSlotPool(device_id=0, num_slots=2, N=256, K=256, group_size=128, num_banks=2, native=native)
    prefetcher = HostToForeignSlotPrefetcher(pool)

    host_wq = torch.randint(0, 100, (256, 256 // 8), dtype=torch.int32).pin_memory()
    host_sc = torch.ones((256, 256 // 128), dtype=torch.float16).pin_memory()
    host_zp = torch.zeros((256, 256 // 128), dtype=torch.float16).pin_memory()

    comp_stream = torch.cuda.current_stream(device="cuda:0")
    ev = prefetcher.prefetch_expert_async(next_layer_id=1, slot_idx=0, host_wq_pinned=host_wq, host_scales_pinned=host_sc, host_zeros_pinned=host_zp)
    prefetcher.wait_prefetch(comp_stream, ev)
    torch.cuda.synchronize()
    assert torch.equal(pool.wq_banks[1][0].cpu(), host_wq)
    print("Host->ForeignSlot async pinned prefetch parity: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
