#!/usr/bin/env python3
"""Test 3: Cross-Layer Shared Foreign Slots (VRAM savings + static addresses + CUDA Graph)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import torch
from volta_moe_lab.idea3_foreign_slots import SharedForeignSlotPool, compute_vram_savings
from volta_moe_lab.native_lib import load_native_lib


def main() -> int:
    rep = compute_vram_savings(num_layers=43, slots_per_rank=2, hidden=4096, intermediate=2048, bits=4.0)
    print(f"VRAM savings (43 layers x 2 slots W4A16): per_layer={rep.per_layer_resident_mb} MB "
          f"vs shared_banks={rep.shared_banks_2_mb} MB (saved {rep.vram_saved_mb} MB, {rep.vram_savings_ratio}x)")
    assert rep.vram_savings_ratio > 15.0

    if not torch.cuda.is_available():
        return 0

    native = load_native_lib()
    pool = SharedForeignSlotPool(device_id=0, num_slots=2, N=256, K=256, group_size=128, num_banks=2, native=native)
    print(f"Allocated SharedForeignSlotPool bytes={pool.memory_footprint_bytes()} ({pool.memory_footprint_bytes()/1024:.1f} KiB)")

    ptrs_bank0 = set()
    ptrs_bank1 = set()
    for step in range(2):
        for layer in range(6):
            epoch = step * 6 + layer + 1
            b, slot_dict = pool.acquire_bank_for_layer(layer, epoch)
            ptr = slot_dict["wq"].data_ptr()
            (ptrs_bank0 if b == 0 else ptrs_bank1).add(ptr)
            # Simulate weight ready for epoch so next layer reuse guard passes cleanly
            slot_dict["ready_flags"].fill_(epoch)

    assert len(ptrs_bank0) == 1 and len(ptrs_bank1) == 1, "Pointers must remain static across layers"

    # CUDA Graph compatibility test
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(s):
        pool.acquire_bank_for_layer(0, 100, stream=s)
        pool.ready_flags_banks[0].fill_(100)
    torch.cuda.synchronize()
    with torch.cuda.graph(g, stream=s):
        pool.acquire_bank_for_layer(0, 100, stream=s)
        pool.ready_flags_banks[0].fill_(100)
    g.replay()
    torch.cuda.synchronize()
    print("SharedForeignSlotPool static-address & CUDA Graph replay: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
