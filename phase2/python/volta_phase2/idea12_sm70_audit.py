"""Idea 12: sm_70 static PTXAS/SASS audit + Batched Last-Arriver Router & NC streaming helpers.

Separates ptxas byte-level spill metrics (`ptxas_spill_store_bytes` / `ptxas_spill_load_bytes`)
from cuobjdump instruction counts (`sass_stl_ops` / `sass_ldl_ops`) so units are never mixed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .native_lib import VoltaPhase2Native


@dataclass
class SassKernelReport:
    kernel_name: str
    registers: int = 0
    stack_bytes: int = 0
    ptxas_spill_store_bytes: int = 0
    ptxas_spill_load_bytes: int = 0
    sass_stl_ops: int = 0
    sass_ldl_ops: int = 0
    smem_bytes: int = 0
    hmma_ops: int = 0
    imma_ops: int = 0
    ldg_ops: int = 0
    atom_ops: int = 0
    bar_ops: int = 0
    sass_sha256_128: str = ""
    raw_flags: Dict[str, int] = field(default_factory=dict)

    @property
    def has_spills(self) -> bool:
        return (
            self.stack_bytes > 0
            or self.ptxas_spill_store_bytes > 0
            or self.ptxas_spill_load_bytes > 0
            or self.sass_stl_ops > 0
            or self.sass_ldl_ops > 0
        )


_RE_FUNC = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
_RE_SPILL = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
_RE_SMEM = re.compile(r"(\d+)\s+bytes\s+smem")


def parse_ptxas_info(stderr_text: str) -> Dict[str, SassKernelReport]:
    """Parse `nvcc -Xptxas=-v` stderr output into per-kernel resource reports."""
    reports: Dict[str, SassKernelReport] = {}
    cur_name: Optional[str] = None
    for line in stderr_text.splitlines():
        m_fn = _RE_FUNC.search(line)
        if m_fn:
            cur_name = m_fn.group(1)
            reports.setdefault(cur_name, SassKernelReport(kernel_name=cur_name))
            continue
        if cur_name is None:
            continue
        rep = reports[cur_name]
        m_sp = _RE_SPILL.search(line)
        if m_sp:
            rep.stack_bytes = int(m_sp.group(1))
            rep.ptxas_spill_store_bytes = int(m_sp.group(2))
            rep.ptxas_spill_load_bytes = int(m_sp.group(3))
        m_rg = _RE_REGS.search(line)
        if m_rg:
            rep.registers = int(m_rg.group(1))
        m_sm = _RE_SMEM.search(line)
        if m_sm:
            rep.smem_bytes = int(m_sm.group(1))
    return reports


def parse_cuobjdump_sass(
    sass_text: str, reports: Optional[Dict[str, SassKernelReport]] = None
) -> Dict[str, SassKernelReport]:
    """Parse `cuobjdump --dump-sass` disassembly for Volta HMMA/LDG/ATOM/BAR/STL/LDL counts."""
    out = dict(reports) if reports else {}
    cur: Optional[SassKernelReport] = None
    opcodes: List[str] = []

    def _flush() -> None:
        if cur is not None and opcodes:
            digest = hashlib.sha256("\n".join(opcodes).encode("ascii")).hexdigest()
            cur.sass_sha256_128 = digest[:32]

    for raw in sass_text.splitlines():
        line = raw.strip()
        if line.startswith("Function :"):
            _flush()
            opcodes = []
            name = line.split("Function :", 1)[1].strip()
            cur = out.setdefault(name, SassKernelReport(kernel_name=name))
            continue
        if cur is None:
            continue
        m = re.match(r"^/\*[0-9a-fA-F]+\*/\s*(?:@[!]?P\d+\s+)?([A-Z0-9_.]+)", line)
        if not m:
            continue
        mnem = m.group(1)
        opcodes.append(mnem)
        base = mnem.split(".", 1)[0]
        if base == "HMMA":
            cur.hmma_ops += 1
        elif base == "IMMA":
            cur.imma_ops += 1
        elif base.startswith("LDG"):
            cur.ldg_ops += 1
        elif base.startswith("ATOM") or base.startswith("RED"):
            cur.atom_ops += 1
        elif base in ("BAR", "BSYNC", "MEMBAR", "FENCE"):
            cur.bar_ops += 1
        elif base == "STL":
            cur.sass_stl_ops += 1
        elif base == "LDL":
            cur.sass_ldl_ops += 1

    _flush()
    return out


def _find_cuda_binary_tool(name: str) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    spec = importlib.util.find_spec("triton")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            cand = Path(loc) / "backends" / "nvidia" / "bin" / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
    return None


def run_sm70_static_audit(binary_or_so: Path, ptxas_stderr: str = "") -> List[SassKernelReport]:
    """Run `cuobjdump --dump-sass` on a compiled `.so` or ELF and audit all kernels."""
    reports = parse_ptxas_info(ptxas_stderr) if ptxas_stderr else {}
    cuobjdump_bin = _find_cuda_binary_tool("cuobjdump")
    if not cuobjdump_bin:
        raise FileNotFoundError("cuobjdump not found in PATH or triton nvidia backend")

    env = dict(os.environ)
    if not env.get("NVDISASM_PATH") and shutil.which("nvdisasm") is None:
        sibling = Path(cuobjdump_bin).parent / "nvdisasm"
        nvdisasm_dir: Optional[str] = None
        if sibling.is_file() and os.access(sibling, os.X_OK):
            nvdisasm_dir = str(sibling.parent)
        else:
            nvdisasm_bin = _find_cuda_binary_tool("nvdisasm")
            if nvdisasm_bin:
                nvdisasm_dir = str(Path(nvdisasm_bin).parent)
        if nvdisasm_dir:
            env["NVDISASM_PATH"] = nvdisasm_dir
            env["PATH"] = f"{nvdisasm_dir}{os.pathsep}{env.get('PATH', '')}"

    proc = subprocess.run(
        [cuobjdump_bin, "--dump-sass", str(binary_or_so)],
        check=False,
        text=True,
        capture_output=True,
        env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"cuobjdump failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    merged = parse_cuobjdump_sass(proc.stdout, reports)
    return list(merged.values())


class LastArriverRouter:
    """Python launcher wrapper over batched (`M = 1..16`) `vml2_last_arriver_gate_topk`."""

    def __init__(self, native: Optional[VoltaPhase2Native] = None) -> None:
        self.native = native if native is not None else VoltaPhase2Native.try_load()

    def forward(
        self,
        hidden,
        gate_weight,
        gate_bias,
        top_k: int,
        *,
        logits_buf=None,
        barriers_buf=None,
    ):
        import torch

        if self.native is None:
            raise RuntimeError("libvolta_phase2.so not built; run ./scripts/build_phase2.sh.")
        squeeze_1d = hidden.ndim == 1
        h2d = hidden.unsqueeze(0) if squeeze_1d else hidden
        batch_size, hidden_dim = int(h2d.shape[0]), int(h2d.shape[1])
        num_experts = int(gate_weight.shape[0])
        assert int(gate_weight.shape[1]) == hidden_dim

        logits = (
            logits_buf
            if logits_buf is not None
            else torch.empty((batch_size, num_experts), dtype=torch.float32, device=h2d.device)
        )
        barriers = (
            barriers_buf
            if barriers_buf is not None
            else torch.zeros((batch_size,), dtype=torch.uint32, device=h2d.device)
        )
        topk_ids = torch.empty((batch_size, top_k), dtype=torch.int32, device=h2d.device)
        topk_weights = torch.empty((batch_size, top_k), dtype=torch.float32, device=h2d.device)
        bias_ptr = gate_bias.data_ptr() if gate_bias is not None else 0

        self.native.last_arriver_gate_topk(
            hidden_ptr=h2d.contiguous().data_ptr(),
            gate_w_ptr=gate_weight.contiguous().data_ptr(),
            gate_bias_ptr=bias_ptr,
            logits_ptr=logits.data_ptr(),
            barriers_ptr=barriers.data_ptr(),
            topk_ids_ptr=topk_ids.data_ptr(),
            topk_w_ptr=topk_weights.data_ptr(),
            batch_size=batch_size,
            hidden_dim=hidden_dim,
            num_experts=num_experts,
            top_k=top_k,
        )
        if squeeze_1d:
            return topk_ids.squeeze(0), topk_weights.squeeze(0), logits.squeeze(0)
        return topk_ids, topk_weights, logits
