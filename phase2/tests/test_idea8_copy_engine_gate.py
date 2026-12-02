"""Adversarial multi-thread & GPU tests for Idea 8 (Bounded CopyEngineGate)."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

_PY_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from volta_phase2.idea8_copy_engine_gate import (
    CopyEngineContentionHarness,
    CopyEngineGate,
    MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING,
)


def test_copy_engine_gate_multithread_starvation_reentrancy_and_timeout() -> None:
    # 1. Adversarial 4-peer-thread vs 2-offload-thread overlapping contention!
    #    Catches bugs where overlapping peer threads keep peer_active >= 1 forever.
    active_peer = 0
    active_offload = 0
    violations = 0
    lock = threading.Lock()

    def peer_step(_idx: int) -> None:
        nonlocal active_peer, violations
        with lock:
            if active_offload > 0:
                violations += 1
            active_peer += 1
        time.sleep(0.001)
        with lock:
            active_peer -= 1

    def offload_step(_idx: int) -> None:
        nonlocal active_offload, violations
        with lock:
            if active_peer > 0:
                violations += 1
            active_offload += 1
        time.sleep(0.001)
        with lock:
            active_offload -= 1

    stats = CopyEngineContentionHarness.run_concurrent_stress(
        peer_iters=25,
        offload_iters=12,
        num_peer_threads=4,
        num_offload_threads=2,
        work_fn_peer=peer_step,
        work_fn_offload=offload_step,
    )
    assert violations == 0, f"Detected {violations} mutual exclusion violations"
    assert stats.peer_admissions == 100 and stats.offload_admissions == 24
    assert stats.offload_waves_granted >= 1, "Expected bounded offload waves under 4-thread peer load"

    # 2. Single-thread 2-frame reentrancy (allow_reentrant_peer=True) + should_yield_to_offload()
    gate = CopyEngineGate(max_peer_streak=2, timeout_sec=2.0)
    with gate.acquire_peer_graph(allow_reentrant_peer=True):
        with gate.acquire_peer_graph(allow_reentrant_peer=True):
            assert not gate.should_yield_to_offload()

    # 3. Timeout & waiter cleanup verification (no false-positive hang or leaked _peer_waiting)
    with gate.acquire_offload_batch():
        timed_out = False
        try:
            gate.acquire_peer_graph(timeout_sec=0.05)
        except TimeoutError:
            timed_out = True
        assert timed_out, "Expected TimeoutError while offload batch held"
    # After offload releases, peer must acquire immediately
    with gate.acquire_peer_graph(timeout_sec=0.2):
        pass

    # 4. Exception unwind safety
    try:
        with gate.acquire_peer_graph():
            raise RuntimeError("simulated graph failure")
    except RuntimeError:
        pass
    with gate.acquire_offload_batch(timeout_sec=0.2):
        pass

    print(
        f"PASS CPU Idea 8 (4x2 Multi-Thread CopyEngineGate): peer={stats.peer_admissions}, "
        f"offload={stats.offload_admissions}, waves_granted={stats.offload_waves_granted}, "
        f"max_streak={MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING}, violations=0, timeout+reentrancy=OK"
    )


def test_gpu_copy_engine_streams_optional() -> None:
    try:
        import torch
    except ImportError:
        print("SKIP GPU Idea 8: torch not installed")
        return
    if not torch.cuda.is_available():
        print("SKIP GPU Idea 8: CUDA not available")
        return

    pinned = torch.randn((512, 1024), dtype=torch.float16).pin_memory()
    dst_hbm = torch.empty_like(pinned, device="cuda:0")
    s_off = torch.cuda.Stream(device="cuda:0")
    s_peer = torch.cuda.Stream(device="cuda:0")

    def offload_fn(_i: int) -> None:
        with torch.cuda.stream(s_off):
            dst_hbm.copy_(pinned, non_blocking=True)
        s_off.synchronize()

    if torch.cuda.device_count() >= 2:
        dst_peer = torch.empty_like(pinned, device="cuda:1")

        def peer_fn(_i: int) -> None:
            with torch.cuda.stream(s_peer):
                dst_peer.copy_(dst_hbm, non_blocking=True)
            s_peer.synchronize()
    else:
        src_dev = torch.randn_like(dst_hbm)

        def peer_fn(_i: int) -> None:
            with torch.cuda.stream(s_peer):
                dst_hbm.copy_(src_dev, non_blocking=True)
            s_peer.synchronize()

    stats = CopyEngineContentionHarness.run_concurrent_stress(
        peer_iters=12,
        offload_iters=6,
        num_peer_threads=2,
        num_offload_threads=2,
        work_fn_peer=peer_fn,
        work_fn_offload=offload_fn,
    )
    print(
        f"PASS GPU Idea 8 (2x2 Stream Contention): peer_dma={stats.peer_admissions}, "
        f"offload_dma={stats.offload_admissions}, waves={stats.offload_waves_granted}"
    )


if __name__ == "__main__":
    test_copy_engine_gate_multithread_starvation_reentrancy_and_timeout()
    test_gpu_copy_engine_streams_optional()
