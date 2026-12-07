"""Idea 8: Starvation-bounded CopyEngineGate (Peer Copy vs Host Offload arbitration).

Aligned 1-to-1 with NVIDIA/hyperflare-inference (helios/src/offload/copy_gate.rs):
- `should_yield_to_offload()` signals pipelined executors to drain peer frames when
  `peer_entries_while_offload_waiting >= MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING`.
- Multi-threaded peer callers (default `allow_reentrant_peer=False`) wait once yield is
  armed so overlapping peer threads cannot starve waiting offload batches indefinitely.
- Single-threaded 2-frame pipelined callers pass `allow_reentrant_peer=True` (matching
  Hyperflare's `peer_graphs_active == 0` check) so a thread holding frame 0 never
  self-deadlocks before dropping frame 0.
- Waiter counters increment ONLY when entering the blocking wait loop (preventing
  spurious peer-streak increments on uncontended entries).
- Explicit context-manager / `.close()` release (never acquires locks inside `__del__`).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

PEER_GRAPH_GATE_TIMEOUT: float = 120.0
MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING: int = 4


class GateTurn(Enum):
    PEER = "peer"
    OFFLOAD = "offload"


@dataclass
class CopyGateStats:
    peer_admissions: int = 0
    offload_admissions: int = 0
    offload_waves_granted: int = 0
    peer_wait_events: int = 0
    offload_wait_events: int = 0


class CopyEngineGate:
    """Thread-safe Copy-Engine fairness gate matching Hyperflare copy_gate.rs semantics."""

    def __init__(
        self,
        max_peer_streak: int = MAX_PEER_STREAK_WHILE_OFFLOAD_WAITING,
        timeout_sec: float = PEER_GRAPH_GATE_TIMEOUT,
    ) -> None:
        self.max_peer_streak = max(1, int(max_peer_streak))
        self.timeout_sec = float(timeout_sec)

        self._cond = threading.Condition()
        self._peer_active = 0
        self._peer_waiting = 0
        self._offload_active = 0
        self._offload_waiting = 0
        self._peer_entries_while_offload_waiting = 0
        self._turn = GateTurn.PEER
        self._offload_wave_remaining = 0
        self.stats = CopyGateStats()

    def _should_yield_locked(self) -> bool:
        return self._turn == GateTurn.OFFLOAD or (
            self._offload_waiting > 0
            and self._peer_entries_while_offload_waiting >= self.max_peer_streak
        )

    def should_yield_to_offload(self) -> bool:
        """True when waiting offload batches have earned the next Copy-Engine turn."""
        with self._cond:
            return self._should_yield_locked()

    def has_peer_activity(self) -> bool:
        """True when any peer-copy graph holds or is waiting on the Copy Engine gate."""
        with self._cond:
            return self._peer_active > 0 or self._peer_waiting > 0

    def _maybe_arm_offload_wave_locked(self) -> bool:
        if (
            self._peer_active == 0
            and self._turn == GateTurn.PEER
            and self._offload_waiting > 0
            and self._peer_entries_while_offload_waiting >= self.max_peer_streak
        ):
            self._turn = GateTurn.OFFLOAD
            self._offload_wave_remaining = self._offload_waiting
            self._peer_entries_while_offload_waiting = 0
            self.stats.offload_waves_granted += 1
            return True
        return False

    def acquire_peer_graph(
        self,
        *,
        timeout_sec: float | None = None,
        allow_reentrant_peer: bool = False,
    ) -> "PeerGraphGuard":
        timeout = self.timeout_sec if timeout_sec is None else float(timeout_sec)
        with self._cond:
            if self._maybe_arm_offload_wave_locked():
                self._cond.notify_all()

            def needs_wait() -> bool:
                if self._offload_active > 0:
                    return True
                if allow_reentrant_peer:
                    # Single-thread pipelined frame submission: never self-deadlock while own frame is active
                    return (
                        self._peer_active == 0
                        and self._turn == GateTurn.OFFLOAD
                        and self._offload_wave_remaining > 0
                    )
                # Multi-threaded callers pause once yield threshold is reached so active peer
                # threads drain to 0 and grant the bounded offload wave.
                return self._should_yield_locked()

            if needs_wait():
                self._peer_waiting += 1
                self.stats.peer_wait_events += 1
                deadline = time.monotonic() + timeout
                try:
                    while needs_wait():
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TimeoutError(
                                f"CopyEngineGate peer timeout after {timeout:.2f}s "
                                f"(offload_active={self._offload_active}, "
                                f"offload_waiting={self._offload_waiting}, "
                                f"turn={self._turn.value}, wave_rem={self._offload_wave_remaining})"
                            )
                        self._cond.wait(timeout=rem)
                finally:
                    self._peer_waiting -= 1
                    if self._peer_waiting == 0:
                        self._cond.notify_all()

            self._turn = GateTurn.PEER
            if self._offload_waiting > 0:
                self._peer_entries_while_offload_waiting += 1
            else:
                self._peer_entries_while_offload_waiting = 0
            self._peer_active += 1
            self.stats.peer_admissions += 1
            return PeerGraphGuard(self)

    def _release_peer_graph(self) -> None:
        with self._cond:
            assert self._peer_active > 0
            self._peer_active -= 1
            if self._peer_active == 0:
                if not self._maybe_arm_offload_wave_locked() and self._offload_waiting == 0:
                    self._peer_entries_while_offload_waiting = 0
                    if self._offload_wave_remaining == 0:
                        self._turn = GateTurn.PEER
                self._cond.notify_all()

    def acquire_offload_batch(self, *, timeout_sec: float | None = None) -> "OffloadBatchGuard":
        timeout = self.timeout_sec if timeout_sec is None else float(timeout_sec)
        with self._cond:
            def must_wait() -> bool:
                return self._peer_active > 0 or (
                    self._peer_waiting > 0
                    and not (self._turn == GateTurn.OFFLOAD and self._offload_wave_remaining > 0)
                )

            if must_wait():
                self._offload_waiting += 1
                self.stats.offload_wait_events += 1
                deadline = time.monotonic() + timeout
                try:
                    while must_wait():
                        rem = deadline - time.monotonic()
                        if rem <= 0:
                            raise TimeoutError(
                                f"CopyEngineGate offload timeout after {timeout:.2f}s "
                                f"(peer_active={self._peer_active}, peer_waiting={self._peer_waiting})"
                            )
                        self._cond.wait(timeout=rem)
                finally:
                    self._offload_waiting -= 1

            if self._turn == GateTurn.OFFLOAD and self._offload_wave_remaining > 0:
                self._offload_wave_remaining -= 1
                if self._offload_wave_remaining == 0:
                    self._turn = GateTurn.PEER
            self._offload_active += 1
            self.stats.offload_admissions += 1
            return OffloadBatchGuard(self)

    def _release_offload_batch(self) -> None:
        with self._cond:
            assert self._offload_active > 0
            self._offload_active -= 1
            if self._offload_active == 0:
                self._cond.notify_all()


class PeerGraphGuard:
    """RAII context guard for peer-copy graph submission (no lock acquisition in __del__)."""

    def __init__(self, gate: CopyEngineGate) -> None:
        self._gate: CopyEngineGate | None = gate

    def __enter__(self) -> "PeerGraphGuard":
        return self

    def close(self) -> None:
        if self._gate is not None:
            g = self._gate
            self._gate = None
            g._release_peer_graph()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class OffloadBatchGuard:
    """RAII context guard for host<->device offload DMA batch (no lock acquisition in __del__)."""

    def __init__(self, gate: CopyEngineGate) -> None:
        self._gate: CopyEngineGate | None = gate

    def __enter__(self) -> "OffloadBatchGuard":
        return self

    def close(self) -> None:
        if self._gate is not None:
            g = self._gate
            self._gate = None
            g._release_offload_batch()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class CopyEngineContentionHarness:
    """Stress harness running competing multi-thread peer & offload workers through CopyEngineGate."""

    @staticmethod
    def run_concurrent_stress(
        peer_iters: int = 40,
        offload_iters: int = 20,
        num_peer_threads: int = 1,
        num_offload_threads: int = 1,
        work_fn_peer: Callable[[int], None] | None = None,
        work_fn_offload: Callable[[int], None] | None = None,
    ) -> CopyGateStats:
        gate = CopyEngineGate()
        errors: list[BaseException] = []

        def peer_worker(tid: int) -> None:
            try:
                for i in range(peer_iters):
                    with gate.acquire_peer_graph():
                        if work_fn_peer is not None:
                            work_fn_peer(tid * 10000 + i)
                        else:
                            time.sleep(0.0005)
            except BaseException as exc:
                errors.append(exc)

        def offload_worker(tid: int) -> None:
            try:
                for i in range(offload_iters):
                    with gate.acquire_offload_batch():
                        if work_fn_offload is not None:
                            work_fn_offload(tid * 10000 + i)
                        else:
                            time.sleep(0.0008)
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=peer_worker, args=(t,)) for t in range(num_peer_threads)
        ] + [
            threading.Thread(target=offload_worker, args=(t,)) for t in range(num_offload_threads)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=20.0)
        if errors:
            raise errors[0]
        alive = [t for t in threads if t.is_alive()]
        if alive:
            raise TimeoutError(f"CopyEngineContentionHarness deadlock: {len(alive)} threads hung.")
        return gate.stats
