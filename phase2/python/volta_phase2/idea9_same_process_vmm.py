"""Idea 9: Same-Process TP via Fixed-VA CUDA VMM Arenas (cuMemCreate / cuMemMap / cuMemSetAccess).

Adapts NVIDIA/hyperflare-inference `docs/same-process-tp.md` address-layout rules
so multi-GPU V100 TP/EP execution (2-GPU NV6 and 8-GPU SXM2/PCIe) can pin per-rank
device & mapped-host virtual address windows identically across CUDA Graph replays.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass
from typing import Dict, Optional

from .native_lib import VmmArenaProbeInfoC, VoltaPhase2Native

LINUX_DEVICE_BASE = 0x0800_0000_0000
WINDOWS_DEVICE_BASE = 0x0400_0000_0000
LINUX_HOST_BASE_LOW = 0x0C00_0000_0000
LINUX_HOST_BASE_HIGH = 0x2000_0000_0000
RANK_ARENA_STRIDE = 1 << 40  # 1 TiB per rank


@dataclass
class VmmProbeResult:
    rc: int
    info: VmmArenaProbeInfoC


@dataclass(frozen=True)
class VmmAddressLayout:
    """Deterministic per-rank virtual address slice layout matching Hyperflare."""

    num_ranks: int
    device_base: int
    host_base: int
    rank_stride: int = RANK_ARENA_STRIDE

    @classmethod
    def for_platform(
        cls, num_ranks: int, os_name: Optional[str] = None
    ) -> "VmmAddressLayout":
        if num_ranks <= 0:
            raise ValueError(f"num_ranks must be > 0, got {num_ranks}")
        name = (os_name or platform.system()).lower()
        stride = RANK_ARENA_STRIDE
        if "windows" in name:
            dev_base = WINDOWS_DEVICE_BASE
            host_base = 0x1000_0000_0000
        else:
            dev_base = LINUX_DEVICE_BASE
            dev_end = dev_base + num_ranks * stride
            host_base = (
                LINUX_HOST_BASE_LOW
                if dev_end <= LINUX_HOST_BASE_LOW
                else LINUX_HOST_BASE_HIGH
            )
        layout = cls(
            num_ranks=num_ranks,
            device_base=dev_base,
            host_base=host_base,
            rank_stride=stride,
        )
        layout.validate_disjoint()
        return layout

    def device_arena_base(self, rank: int) -> int:
        if not (0 <= rank < self.num_ranks):
            raise IndexError(f"rank {rank} out of bounds for num_ranks={self.num_ranks}")
        return self.device_base + rank * self.rank_stride

    def host_arena_base(self, rank: int) -> int:
        if not (0 <= rank < self.num_ranks):
            raise IndexError(f"rank {rank} out of bounds for num_ranks={self.num_ranks}")
        return self.host_base + rank * self.rank_stride

    def validate_disjoint(self) -> None:
        dev_lo = self.device_base
        dev_hi = self.device_base + self.num_ranks * self.rank_stride
        host_lo = self.host_base
        host_hi = self.host_base + self.num_ranks * self.rank_stride
        if max(dev_lo, host_lo) < min(dev_hi, host_hi):
            raise ValueError(
                f"VMM device window [0x{dev_lo:x}, 0x{dev_hi:x}) overlaps "
                f"host window [0x{host_lo:x}, 0x{host_hi:x})"
            )

    def summarize(self) -> Dict[int, Dict[str, str]]:
        return {
            r: {
                "device_va": f"0x{self.device_arena_base(r):012x}",
                "host_va": f"0x{self.host_arena_base(r):012x}",
            }
            for r in range(self.num_ranks)
        }


class SameProcessVmmArena:
    """Driver-API VMM fixed-VA wrapper calling into libvolta_phase2.so when built."""

    def __init__(
        self,
        num_ranks: int,
        native: Optional[VoltaPhase2Native] = None,
    ) -> None:
        self.layout = VmmAddressLayout.for_platform(num_ranks=num_ranks, os_name="linux")
        self.native = native if native is not None else VoltaPhase2Native.try_load()

    def probe(self, test_bytes: int = 2 * 1024 * 1024) -> VmmProbeResult:
        if self.native is None:
            raise RuntimeError("libvolta_phase2.so not built; run ./scripts/build_phase2.sh first.")
        rc, info = self.native.vmm_probe(
            max_ranks=self.layout.num_ranks,
            base_va=self.layout.device_base,
            stride_bytes=self.layout.rank_stride,
            test_bytes=test_bytes,
        )
        return VmmProbeResult(rc=rc, info=info)

    def run_fixed_va_remap_check(self, map_bytes: int = 2 * 1024 * 1024) -> dict[str, object]:
        if self.native is None:
            raise RuntimeError("libvolta_phase2.so not built; run ./scripts/build_phase2.sh first.")
        probe = self.probe(test_bytes=map_bytes)
        if probe.rc != 0 or not probe.info.vmm_supported:
            raise RuntimeError(
                f"CUDA VMM unavailable: rc={probe.rc}, vmm_supported={probe.info.vmm_supported}"
            )
        ranks = int(probe.info.num_ranks)
        rc, before, after, exact_hint, graph_ok, peer_ok = self.native.vmm_fixed_va_remap_test(
            rank_count=ranks,
            base_va=self.layout.device_base,
            stride_bytes=self.layout.rank_stride,
            map_bytes=probe.info.map_bytes_per_rank,
        )
        return {
            "rc": rc,
            "ranks": ranks,
            "granularity": int(probe.info.granularity),
            "p2p_verified": bool(probe.info.p2p_verified),
            "exact_hint_matched": exact_hint,
            "va_before": [hex(x) for x in before],
            "va_after": [hex(x) for x in after],
            "va_stable_rank0": len(before) > 0 and before[0] == after[0],
            "graph_remap_ok": graph_ok,
            "peer_read_ok": peer_ok,
        }
