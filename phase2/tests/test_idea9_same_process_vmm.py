"""Unit & Driver-API VMM CUDA-Graph tests for Idea 9 (Same-Process TP Fixed-VA Arenas)."""

from __future__ import annotations

import sys
from pathlib import Path

_PY_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from volta_phase2.idea9_same_process_vmm import (
    LINUX_DEVICE_BASE,
    LINUX_HOST_BASE_HIGH,
    LINUX_HOST_BASE_LOW,
    RANK_ARENA_STRIDE,
    SameProcessVmmArena,
    VmmAddressLayout,
)
from volta_phase2.native_lib import VoltaPhase2Native


def test_vmm_address_layout_2gpu_and_8gpu() -> None:
    tp2 = VmmAddressLayout.for_platform(num_ranks=2, os_name="linux")
    assert tp2.device_base == LINUX_DEVICE_BASE
    assert tp2.host_base == LINUX_HOST_BASE_LOW
    assert tp2.device_arena_base(1) == LINUX_DEVICE_BASE + RANK_ARENA_STRIDE

    tp4 = VmmAddressLayout.for_platform(num_ranks=4, os_name="linux")
    assert tp4.host_base == LINUX_HOST_BASE_LOW

    tp8 = VmmAddressLayout.for_platform(num_ranks=8, os_name="linux")
    assert tp8.host_base == LINUX_HOST_BASE_HIGH
    assert tp8.device_arena_base(7) < tp8.host_arena_base(0)

    win_tp8 = VmmAddressLayout.for_platform(num_ranks=8, os_name="windows")
    win_tp8.validate_disjoint()

    print(
        f"PASS CPU Idea 9 (VMM AddressLayout): TP2={tp2.summarize()[0]}, "
        f"TP8 host_base=0x{tp8.host_base:x}"
    )


def test_gpu_vmm_fixed_va_cuda_graph_remap_optional() -> None:
    native = VoltaPhase2Native.try_load()
    if native is None:
        print("SKIP GPU Idea 9: libvolta_phase2.so not built yet")
        return

    arena = SameProcessVmmArena(num_ranks=2, native=native)
    res = arena.run_fixed_va_remap_check(map_bytes=2 * 1024 * 1024)
    assert res["rc"] == 0, res
    assert res["va_stable_rank0"], res
    assert res["graph_remap_ok"], f"CUDA Graph replay across VMM physical remap failed: {res}"
    assert res["peer_read_ok"], f"Peer GPU read across VMM remapped VA failed: {res}"
    print(
        f"PASS GPU Idea 9 (CUDA VMM Fixed-VA + Graph Replay): ranks={res['ranks']} "
        f"exact_hint={res['exact_hint_matched']} graph_remap_ok={res['graph_remap_ok']} "
        f"peer_read_ok={res['peer_read_ok']} gran={res['granularity']} va={res['va_before']}"
    )


if __name__ == "__main__":
    test_vmm_address_layout_2gpu_and_8gpu()
    test_gpu_vmm_fixed_va_cuda_graph_remap_optional()
