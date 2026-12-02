"""Idea 6: Hybrid Split Stack — volta-forever Control Plane + Native sm_70 Leaf Kernels."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .idea3_foreign_slots import SharedForeignSlotPool
from .native_lib import VoltaMoeNative


@dataclass
class HybridStackStatus:
    vf_bin: Optional[str]
    evenmoe_available: bool
    llep_available: bool
    cat1_vllm_marlin_sm70: bool
    native_lib_loaded: bool
    abi_version: Optional[int]


def _resolve_vf_bin(vf_bin: str | None = None) -> Optional[str]:
    if vf_bin and Path(vf_bin).exists():
        return vf_bin
    env_vf = os.environ.get("VF_BIN")
    if env_vf and Path(env_vf).exists():
        return env_vf
    which_vf = shutil.which("vf")
    if which_vf:
        return which_vf
    return None


def probe_hybrid_stack(lab_root: Path | None = None) -> HybridStackStatus:
    if lab_root is None:
        lab_root = Path(__file__).resolve().parents[2]

    vf_bin = _resolve_vf_bin()

    evenmoe_ok = False
    try:
        import evenmoe  # type: ignore # noqa: F401
        evenmoe_ok = True
    except Exception:
        evenmoe_ok = (lab_root / "third_party" / "evenmoe" / "src" / "evenmoe").exists()

    llep_ok = False
    try:
        import llep  # type: ignore # noqa: F401
        llep_ok = True
    except Exception:
        llep_ok = (lab_root / "third_party" / "LeastLoadedEP").exists()

    marlin_ok = False
    try:
        from vllm import _custom_ops as ops  # type: ignore
        marlin_ok = hasattr(ops, "moe_wna16_marlin_gemm")
    except Exception:
        marlin_ok = False

    native_ok = False
    abi = None
    try:
        native = VoltaMoeNative(lab_root / "build" / "libvolta_moe.so")
        abi = native.abi_version
        native_ok = True
    except Exception:
        pass

    return HybridStackStatus(
        vf_bin=vf_bin,
        evenmoe_available=evenmoe_ok,
        llep_available=llep_ok,
        cat1_vllm_marlin_sm70=marlin_ok,
        native_lib_loaded=native_ok,
        abi_version=abi,
    )


def build_vf_command(cmd: list[str], vf_bin: str | None = None) -> list[str]:
    """Wrap any CUDA 13 control-plane command (PyTorch 2.14+, EvenMoE, vLLM/SGLang) with volta-forever."""
    vf = _resolve_vf_bin(vf_bin) or "vf"
    return [vf, "--", *cmd]


class Sm70LeafDispatch:
    """Routes W4A16 MoE GEMM execution to 1Cat-vLLM's sm70 Marlin op when loaded, else libvolta_moe.so."""

    def __init__(self, native: VoltaMoeNative) -> None:
        self.native = native
        self._vllm_marlin = None
        try:
            from vllm import _custom_ops as ops  # type: ignore
            if hasattr(ops, "moe_wna16_marlin_gemm"):
                self._vllm_marlin = ops.moe_wna16_marlin_gemm
        except Exception:
            pass

    @property
    def backend_name(self) -> str:
        return "1cat_vllm_sm70_marlin" if self._vllm_marlin is not None else "libvolta_moe_sm70_wmma"


class HostToForeignSlotPrefetcher:
    """Async pinned-Host-RAM -> GPU SharedForeignSlotPool prefetcher for large MoEs on 16 GB V100s.

    Allows cold experts of Layer L+1 (stored in pinned CPU RAM) to stream asynchronously
    into the inactive double-buffered foreign bank while Layer L computes.
    """

    def __init__(self, slot_pool: SharedForeignSlotPool) -> None:
        import torch

        self.pool = slot_pool
        self.copy_stream = torch.cuda.Stream(device=slot_pool.device, priority=-1)

    def prefetch_expert_async(
        self,
        next_layer_id: int,
        slot_idx: int,
        host_wq_pinned,
        host_scales_pinned,
        host_zeros_pinned,
    ):
        import torch

        bank = self.pool.bank_index(next_layer_id)
        with torch.cuda.stream(self.copy_stream):
            self.pool.wq_banks[bank][slot_idx].copy_(host_wq_pinned, non_blocking=True)
            self.pool.scale_banks[bank][slot_idx].copy_(host_scales_pinned, non_blocking=True)
            self.pool.zero_banks[bank][slot_idx].copy_(host_zeros_pinned, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(self.copy_stream)
        return ev

    @staticmethod
    def wait_prefetch(compute_stream, event) -> None:
        compute_stream.wait_event(event)


def run_under_vf(cmd: list[str], dry_run: bool = True) -> list[str] | subprocess.CompletedProcess:
    wrapped = build_vf_command(cmd)
    if dry_run:
        return wrapped
    return subprocess.run(wrapped, check=False)
