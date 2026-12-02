#!/usr/bin/env python3
"""Read-only stack & artifact detector for Volta MoE Lab.

Supports:
  --static : Inspect files, CUDA toolkit, optional bridges, and compiled build
             artifacts WITHOUT launching any CUDA kernels.
  --full   : Also run build/volta_silicon_probe on GPUs.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


LAB_ROOT = Path(__file__).resolve().parent.parent


def _run_ro(cmd: list[str], timeout: int = 8) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip()
    except Exception as exc:
        return -1, str(exc)


def _check_path(label: str, path: Path | str | None, required: bool = True) -> bool:
    if path is None:
        tag = "MISSING" if required else "OPT"
        print(f"  [{tag:7s}] {label}: (not configured)")
        return False
    p = Path(path)
    exists = p.exists()
    tag = "OK" if exists else ("MISSING" if required else "OPT")
    print(f"  [{tag:7s}] {label}: {p}")
    return exists


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect 3-layer Volta MoE stack.")
    parser.add_argument(
        "--static",
        action="store_true",
        help="Static/read-only inspection only (do not run GPU probe binaries).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also execute build/volta_silicon_probe on GPUs.",
    )
    args = parser.parse_args()
    if not args.static and not args.full:
        args.static = True

    print("=" * 72)
    print("Volta MoE Lab — 3-Layer Stack Inspection")
    print("=" * 72)

    all_ok = True

    print("\n[Layer 1] Driver / HBM2 OC & Optional nvdriver Artifacts (Read-Only):")
    rc, smi = _run_ro([
        "nvidia-smi",
        "--query-gpu=index,name,pci.bus_id,driver_version,clocks.mem,clocks.gr,power.limit,ecc.mode.current",
        "--format=csv,noheader",
    ])
    if rc == 0 and smi:
        for line in smi.splitlines():
            print(f"  [GPU    ] {line}")
    else:
        print(f"  [WARN   ] nvidia-smi unavailable: {smi}")

    unlock_bin = shutil.which("v100-unlock-exp") or ("/usr/local/sbin/v100-unlock-exp" if Path("/usr/local/sbin/v100-unlock-exp").exists() else None)
    _check_path("v100-unlock-exp (optional)", unlock_bin, required=False)
    nvdriver_dir = os.environ.get("NVDRIVER_BUILD_DIR")
    _check_path("NVDRIVER_BUILD_DIR (optional)", nvdriver_dir, required=False)

    print("\n[Layer 2] volta-forever (Optional CUDA 13 Bridge) & CUDA Toolkit:")
    vf_bin = os.environ.get("VF_BIN") or shutil.which("vf")
    _check_path("volta-forever vf (optional)", vf_bin, required=False)

    cuda_home = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    nvcc_bin = shutil.which("nvcc") or str(cuda_home / "bin" / "nvcc")
    all_ok &= _check_path("CUDA nvcc (native sm_70)", nvcc_bin, required=True)

    print("\n[Layer 3] Native Volta Silicon (sm_70) Kernels & Optional Integrations:")
    marlin_ok = False
    try:
        from vllm import _custom_ops as ops  # type: ignore
        marlin_ok = hasattr(ops, "moe_wna16_marlin_gemm")
    except Exception:
        marlin_ok = False
    print(f"  [{'OK' if marlin_ok else 'OPT':7s}] vLLM sm70 Marlin MoE (optional): {marlin_ok}")

    all_ok &= _check_path("libvolta_moe.so", LAB_ROOT / "build" / "libvolta_moe.so", required=True)
    all_ok &= _check_path("volta_silicon_probe", LAB_ROOT / "build" / "volta_silicon_probe", required=True)
    all_ok &= _check_path("w4a16_wire_bench", LAB_ROOT / "build" / "w4a16_wire_bench", required=True)

    print("\n[Optional Upstream Packages / third_party/]:")
    for pkg in ("evenmoe", "llep"):
        try:
            __import__(pkg)
            found = True
        except Exception:
            found = (LAB_ROOT / "third_party" / ("LeastLoadedEP" if pkg == "llep" else pkg)).exists()
        print(f"  [{'OK' if found else 'OPT':7s}] {pkg} (optional): {found}")

    if args.full:
        probe = LAB_ROOT / "build" / "volta_silicon_probe"
        if not probe.exists():
            print(f"\n[ERROR] Missing probe binary: {probe}. Run ./scripts/build_all.sh first.")
            return 2
        print("\n[Runtime Probe] Running build/volta_silicon_probe ...")
        rc, out = _run_ro([str(probe)], timeout=30)
        print(out)
        if rc != 0:
            return rc

    print("\nSummary:", "READY" if all_ok else "INCOMPLETE (see MISSING items above)")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
