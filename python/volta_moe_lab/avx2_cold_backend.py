# SPDX-License-Identifier: Apache-2.0
"""Host DDR4 AVX2/FMA3/F16C W4A16 cold-expert GEMV loader & reference fallback.

Extrapolated from Dual-Xeon HGCA-Exact bandwidth measurements:
  - Physical non-SMT cores (e.g. 36C): 30.81 GB/s sustained DDR4 streaming.
  - SMT hyperthreads (e.g. 72T):       22.09 GB/s (-28.3% bandwidth cliff).

Defaults strictly to physical non-SMT core count unless overridden via
`VOLTA_AVX2_THREADS` or an explicit `num_threads` argument.

Provides pure-NumPy, pure-PyTorch (CPU), and stdlib-only Python reference
fallbacks so numerical parity tests run anywhere without compiling `g++`.
"""

from __future__ import annotations

import array
import ctypes
import math
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - stdlib fallback
    _np = None

VML_AVX2_EXPECTED_ABI = 20261207


def _is_torch_tensor(obj: object) -> bool:
    cls = type(obj)
    return cls.__module__.split(".", 1)[0] == "torch" and hasattr(obj, "data_ptr")


def _is_numpy_array(obj: object) -> bool:
    return _np is not None and isinstance(obj, _np.ndarray)


def f32_to_f16_bits(val: float) -> int:
    """Convert Python float to IEEE-754 binary16 uint16 bit pattern."""
    if math.isnan(val):
        return 0x7E00
    if math.isinf(val):
        return 0xFC00 if val < 0.0 else 0x7C00
    try:
        packed = struct.pack("<e", float(val))
    except OverflowError:
        return 0xFC00 if val < 0.0 else 0x7C00
    return struct.unpack("<H", packed)[0]


def f16_bits_to_f32(bits: int) -> float:
    """Convert IEEE-754 binary16 uint16 bit pattern to Python float."""
    return float(struct.unpack("<e", struct.pack("<H", int(bits) & 0xFFFF))[0])


def _silu_scalar(x: float) -> float:
    if x < -80.0:
        return 0.0
    return x / (1.0 + math.exp(-x))


def _detect_physical_cores_linux() -> Optional[int]:
    cpu_root = Path("/sys/devices/system/cpu")
    pairs = set()
    if cpu_root.is_dir():
        try:
            for entry in cpu_root.iterdir():
                name = entry.name
                if not name.startswith("cpu") or len(name) <= 3 or not name[3:].isdigit():
                    continue
                online_p = entry / "online"
                if online_p.is_file():
                    try:
                        if int(online_p.read_text(encoding="utf-8").strip()) == 0:
                            continue
                    except (OSError, ValueError):
                        pass
                core_p = entry / "topology" / "core_id"
                pkg_p = entry / "topology" / "physical_package_id"
                if core_p.is_file():
                    try:
                        core_id = int(core_p.read_text(encoding="utf-8").strip())
                        pkg_id = int(pkg_p.read_text(encoding="utf-8").strip()) if pkg_p.is_file() else 0
                        pairs.add((pkg_id, core_id))
                    except (OSError, ValueError):
                        pass
        except OSError:
            pass
    if pairs:
        return len(pairs)

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            cur_pkg = 0
            cur_core: Optional[int] = None
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    if cur_core is not None:
                        pairs.add((cur_pkg, cur_core))
                    cur_pkg = 0
                    cur_core = None
                    continue
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                k = k.strip().lower()
                if k == "physical id":
                    cur_pkg = int(v.strip())
                elif k == "core id":
                    cur_core = int(v.strip())
            if cur_core is not None:
                pairs.add((cur_pkg, cur_core))
        except (OSError, ValueError):
            pass
    return len(pairs) if pairs else None


def _detect_physical_cores_windows() -> Optional[int]:
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        relation_processor_core = 0
        length = ctypes.c_uint32(0)
        kernel32.GetLogicalProcessorInformationEx.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        kernel32.GetLogicalProcessorInformationEx.restype = ctypes.c_int
        kernel32.GetLogicalProcessorInformationEx(
            relation_processor_core, None, ctypes.byref(length)
        )
        if length.value == 0:
            return None
        buf = (ctypes.c_uint8 * length.value)()
        ok = kernel32.GetLogicalProcessorInformationEx(
            relation_processor_core, ctypes.byref(buf), ctypes.byref(length)
        )
        if not ok:
            return None
        count = 0
        offset = 0
        raw = bytes(buf)
        while offset + 8 <= length.value:
            rel, size = struct.unpack_from("<II", raw, offset)
            if rel == relation_processor_core:
                count += 1
            if size == 0:
                break
            offset += size
        return count if count > 0 else None
    except Exception:
        return None


def detect_physical_cores() -> int:
    """Return physical (non-SMT) CPU core count; never returns SMT hyperthread count."""
    detected: Optional[int] = None
    if sys.platform.startswith("linux"):
        detected = _detect_physical_cores_linux()
    elif sys.platform == "win32":
        detected = _detect_physical_cores_windows()
    if detected is not None and detected > 0:
        return detected
    logical = os.cpu_count() or 2
    return max(1, logical // 2) if logical > 1 else 1


def resolve_avx2_threads(num_threads: Optional[int] = None) -> int:
    """Resolve OpenMP thread count: explicit arg > VOLTA_AVX2_THREADS > physical cores."""
    if num_threads is not None:
        nt = int(num_threads)
        if nt <= 0:
            raise ValueError(f"num_threads must be positive when specified, got {num_threads}")
        return nt
    env_val = os.environ.get("VOLTA_AVX2_THREADS")
    if env_val is not None and env_val.strip():
        try:
            parsed = int(env_val.strip())
            if parsed > 0:
                return parsed
        except ValueError as exc:
            raise ValueError(f"Invalid VOLTA_AVX2_THREADS={env_val!r}") from exc
    return detect_physical_cores()


def default_avx2_lib_path() -> Path:
    """Return default path to compiled libvolta_avx2_cold shared library."""
    env_path = os.environ.get("VOLTA_AVX2_LIB")
    if env_path:
        return Path(env_path)
    build_dir = Path(__file__).resolve().parents[2] / "build"
    if sys.platform == "win32":
        dll_path = build_dir / "libvolta_avx2_cold.dll"
        if dll_path.exists():
            return dll_path
    return build_dir / "libvolta_avx2_cold.so"


@dataclass
class RowMajorU4B8Expert:
    """Host row-major symmetric uint4b8 (q - 8) SwiGLU cold expert weights."""

    w1_q: object       # [2 * I, ceil(H / 8)] uint32/int32
    w1_s: object       # [2 * I, ceil(H / group_size)] float16 (or uint16 bits for pure Python)
    w2_q: object       # [H, ceil(I / 8)] uint32/int32
    w2_s: object       # [H, ceil(I / group_size)] float16 (or uint16 bits for pure Python)
    hidden: int
    intermediate: int
    group_size: int = 128

    @property
    def nbytes(self) -> int:
        if _is_torch_tensor(self.w1_q):
            return sum(
                int(t.numel() * t.element_size())
                for t in (self.w1_q, self.w1_s, self.w2_q, self.w2_s)
            )
        if _is_numpy_array(self.w1_q):
            return sum(int(t.nbytes) for t in (self.w1_q, self.w1_s, self.w2_q, self.w2_s))
        h_words = (self.hidden + 7) // 8
        h_grps = (self.hidden + self.group_size - 1) // self.group_size
        i_words = (self.intermediate + 7) // 8
        i_grps = (self.intermediate + self.group_size - 1) // self.group_size
        return (2 * self.intermediate) * (h_words * 4 + h_grps * 2) + self.hidden * (i_words * 4 + i_grps * 2)


def pack_rowmajor_u4b8(w, group_size: int = 128):
    """Quantize and pack a 2D `[N, K]` weight matrix into symmetric `uint4b8` `(q - 8)`.

    Matches the exact row-major layout of `csrc/avx2_cold_gemv/w4a16_avx2_gemv.cpp`:
      - `w_q`:    `[N, ceil(K / 8)]` uint32 (or int32 for torch), nibble `j` at bits `[4j..4j+3]`.
      - `scales`: `[N, ceil(K / group_size)]` float16 (or uint16 bits for pure-Python lists).
    Supports `torch.Tensor`, `numpy.ndarray`, and nested Python `list[list[float]]`.
    """
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}")

    if _is_torch_tensor(w):
        import torch

        if w.ndim != 2:
            raise ValueError(f"Expected 2D weight tensor, got shape {tuple(w.shape)}")
        n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
        wf = w.detach().to(device="cpu", dtype=torch.float32)
        n_groups = (k_cols + group_size - 1) // group_size
        k_pad_g = n_groups * group_size
        if k_pad_g != k_cols:
            wf_g = torch.zeros((n_rows, k_pad_g), dtype=torch.float32)
            wf_g[:, :k_cols] = wf
        else:
            wf_g = wf
        wf_g = wf_g.view(n_rows, n_groups, group_size)
        max_abs = wf_g.abs().amax(dim=2)
        # Use max_abs / 7.0 (avoiding zero scale); clamp into float16 representable range.
        scales_f16 = torch.where(max_abs > 0.0, max_abs / 7.0, torch.ones_like(max_abs)).to(torch.float16)
        scales_f32 = scales_f16.to(torch.float32).unsqueeze(2)
        safe_scales = torch.where(scales_f32 > 0.0, scales_f32, torch.ones_like(scales_f32))
        q = torch.round(wf_g / safe_scales).clamp(-8.0, 7.0).to(torch.int64) + 8
        q = q.view(n_rows, k_pad_g)[:, :k_cols]

        k_words = (k_cols + 7) // 8
        k_pad_8 = k_words * 8
        if k_pad_8 != k_cols:
            q_pad = torch.full((n_rows, k_pad_8), 8, dtype=torch.int64)
            q_pad[:, :k_cols] = q
        else:
            q_pad = q
        q_pad = q_pad.view(n_rows, k_words, 8)
        shifts = torch.arange(8, dtype=torch.int64).view(1, 1, 8) * 4
        packed_i64 = (q_pad << shifts).sum(dim=2)
        # Reinterpret lower 32 bits cleanly as signed int32 without requiring torch.uint32.
        packed_i32 = torch.where(
            packed_i64 >= (1 << 31),
            packed_i64 - (1 << 32),
            packed_i64,
        ).to(torch.int32).contiguous()
        return packed_i32, scales_f16.contiguous()

    if _is_numpy_array(w):
        if w.ndim != 2:
            raise ValueError(f"Expected 2D weight array, got shape {w.shape}")
        n_rows, k_cols = int(w.shape[0]), int(w.shape[1])
        wf = _np.asarray(w, dtype=_np.float32)
        n_groups = (k_cols + group_size - 1) // group_size
        k_pad_g = n_groups * group_size
        if k_pad_g != k_cols:
            wf_g = _np.zeros((n_rows, k_pad_g), dtype=_np.float32)
            wf_g[:, :k_cols] = wf
        else:
            wf_g = wf
        wf_g = wf_g.reshape(n_rows, n_groups, group_size)
        max_abs = _np.abs(wf_g).max(axis=2)
        scales_f16 = _np.where(max_abs > 0.0, max_abs / 7.0, 1.0).astype(_np.float16)
        scales_f32 = scales_f16.astype(_np.float32)[:, :, None]
        safe_scales = _np.where(scales_f32 > 0.0, scales_f32, 1.0)
        q = (_np.clip(_np.rint(wf_g / safe_scales), -8.0, 7.0).astype(_np.int32) + 8).astype(_np.uint32)
        q = q.reshape(n_rows, k_pad_g)[:, :k_cols]

        k_words = (k_cols + 7) // 8
        k_pad_8 = k_words * 8
        if k_pad_8 != k_cols:
            q_pad = _np.full((n_rows, k_pad_8), 8, dtype=_np.uint32)
            q_pad[:, :k_cols] = q
        else:
            q_pad = q
        q_pad = q_pad.reshape(n_rows, k_words, 8)
        shifts = (_np.arange(8, dtype=_np.uint32) * _np.uint32(4)).reshape(1, 1, 8)
        packed_u32 = _np.ascontiguousarray((q_pad << shifts).sum(axis=2, dtype=_np.uint32))
        return packed_u32, _np.ascontiguousarray(scales_f16)

    # Pure-Python stdlib fallback: list[list[float]] -> (list[list[int]] u32, list[list[int]] f16 bits)
    rows = [list(r) for r in w]
    n_rows = len(rows)
    k_cols = len(rows[0]) if n_rows > 0 else 0
    k_words = (k_cols + 7) // 8
    n_groups = (k_cols + group_size - 1) // group_size
    w_q_out: List[List[int]] = []
    s_out: List[List[int]] = []
    for r in rows:
        if len(r) != k_cols:
            raise ValueError("Ragged 2D weight matrix")
        q_row = [8] * (k_words * 8)
        s_row = [0] * n_groups
        for g in range(n_groups):
            ks = g * group_size
            ke = min(k_cols, ks + group_size)
            max_abs = max((abs(float(r[k])) for k in range(ks, ke)), default=0.0)
            s_bits = f32_to_f16_bits(max_abs / 7.0 if max_abs > 0.0 else 1.0)
            s_val = f16_bits_to_f32(s_bits)
            if s_val == 0.0:
                s_val = 1.0
            s_row[g] = s_bits
            for k in range(ks, ke):
                qi = int(round(float(r[k]) / s_val))
                if qi < -8:
                    qi = -8
                elif qi > 7:
                    qi = 7
                q_row[k] = qi + 8
        words = [0] * k_words
        for wi in range(k_words):
            base = wi * 8
            word = 0
            for j in range(8):
                word |= (q_row[base + j] & 0xF) << (4 * j)
            words[wi] = word
        w_q_out.append(words)
        s_out.append(s_row)
    return w_q_out, s_out


def dequant_rowmajor_u4b8(w_q, scales, k_cols: int, group_size: int = 128):
    """Dequantize row-major `uint4b8` weights back to FP32 `[N, k_cols]`."""
    if k_cols <= 0 or group_size <= 0:
        raise ValueError(f"k_cols ({k_cols}) and group_size ({group_size}) must be positive")

    if _is_torch_tensor(w_q):
        import torch

        n_rows, k_words = int(w_q.shape[0]), int(w_q.shape[1])
        u32 = w_q.detach().cpu()
        if u32.dtype == torch.int32:
            u64 = u32.to(torch.int64) & 0xFFFFFFFF
        else:
            u64 = u32.to(torch.int64)
        shifts = torch.arange(8, dtype=torch.int64).view(1, 1, 8) * 4
        nibbles = ((u64.unsqueeze(2) >> shifts) & 0xF).to(torch.float32) - 8.0
        nibbles = nibbles.view(n_rows, k_words * 8)[:, :k_cols]

        sc = scales.detach().cpu()
        if sc.dtype == torch.uint16:
            sc = sc.view(torch.float16)
        sc_f32 = sc.to(torch.float32)
        g_idx = torch.arange(k_cols, dtype=torch.int64) // group_size
        return nibbles * sc_f32[:, g_idx]

    if _is_numpy_array(w_q):
        n_rows, k_words = int(w_q.shape[0]), int(w_q.shape[1])
        u32 = _np.ascontiguousarray(w_q).view(_np.uint32)
        shifts = (_np.arange(8, dtype=_np.uint32) * _np.uint32(4)).reshape(1, 1, 8)
        nibbles = (((u32[:, :, None] >> shifts) & _np.uint32(0xF)).astype(_np.float32)) - 8.0
        nibbles = nibbles.reshape(n_rows, k_words * 8)[:, :k_cols]
        sc = _np.asarray(scales)
        if sc.dtype == _np.uint16:
            sc = sc.view(_np.float16)
        sc_f32 = sc.astype(_np.float32)
        g_idx = _np.arange(k_cols, dtype=_np.int64) // group_size
        return nibbles * sc_f32[:, g_idx]

    out: List[List[float]] = []
    for w_row, s_row in zip(w_q, scales):
        vals = [0.0] * k_cols
        for k in range(k_cols):
            word = int(w_row[k >> 3]) & 0xFFFFFFFF
            q = ((word >> (4 * (k & 7))) & 0xF) - 8
            sv = s_row[k // group_size]
            s_f32 = f16_bits_to_f32(sv) if isinstance(sv, int) else float(sv)
            vals[k] = float(q) * s_f32
        out.append(vals)
    return out


def reference_w4a16_gemv(x, w_q, scales, k_cols: Optional[int] = None, group_size: int = 128):
    """Reference `y = x @ dequant(w_q, scales)^T` supporting torch, numpy, and Python lists."""
    if _is_torch_tensor(x):
        import torch

        k = int(x.shape[1]) if k_cols is None else int(k_cols)
        if int(x.shape[0]) == 0:
            return torch.empty((0, int(w_q.shape[0])), dtype=x.dtype, device=x.device)
        w_f32 = dequant_rowmajor_u4b8(w_q, scales, k, group_size=group_size)
        y_f32 = x.detach().to(device="cpu", dtype=torch.float32) @ w_f32.t()
        return y_f32.to(dtype=x.dtype, device=x.device)

    if _is_numpy_array(x):
        k = int(x.shape[1]) if k_cols is None else int(k_cols)
        if int(x.shape[0]) == 0:
            return _np.empty((0, int(w_q.shape[0])), dtype=x.dtype)
        w_f32 = dequant_rowmajor_u4b8(w_q, scales, k, group_size=group_size)
        y_f32 = x.astype(_np.float32) @ w_f32.T
        return y_f32.astype(x.dtype)

    x_rows = [list(r) for r in x]
    if not x_rows:
        return []
    k = len(x_rows[0]) if k_cols is None else int(k_cols)
    w_f32 = dequant_rowmajor_u4b8(w_q, scales, k, group_size=group_size)
    return [
        [sum(float(xr[j]) * wr[j] for j in range(k)) for wr in w_f32]
        for xr in x_rows
    ]


def reference_w4a16_swiglu_mlp(
    x,
    w1_q,
    w1_s,
    w2_q,
    w2_s,
    hidden: Optional[int] = None,
    intermediate: Optional[int] = None,
    routing_weights=None,
    group_size: int = 128,
):
    """Reference W4A16 SwiGLU expert MLP: `w * ((silu(x@gate^T) * (x@up^T)) @ down^T)`."""
    if _is_torch_tensor(x):
        import torch
        import torch.nn.functional as F

        h = int(x.shape[1]) if hidden is None else int(hidden)
        inter = int(w1_q.shape[0]) // 2 if intermediate is None else int(intermediate)
        if int(x.shape[0]) == 0:
            return torch.empty((0, h), dtype=x.dtype, device=x.device)
        w1_f32 = dequant_rowmajor_u4b8(w1_q, w1_s, h, group_size=group_size)
        w2_f32 = dequant_rowmajor_u4b8(w2_q, w2_s, inter, group_size=group_size)
        xf = x.detach().to(device="cpu", dtype=torch.float32)
        gu = xf @ w1_f32.t()
        act = F.silu(gu[:, :inter]) * gu[:, inter:]
        y = act @ w2_f32.t()
        if routing_weights is not None:
            rw = routing_weights.detach().to(device="cpu", dtype=torch.float32).reshape(-1, 1)
            y = y * rw
        return y.to(dtype=x.dtype, device=x.device)

    if _is_numpy_array(x):
        h = int(x.shape[1]) if hidden is None else int(hidden)
        inter = int(w1_q.shape[0]) // 2 if intermediate is None else int(intermediate)
        if int(x.shape[0]) == 0:
            return _np.empty((0, h), dtype=x.dtype)
        w1_f32 = dequant_rowmajor_u4b8(w1_q, w1_s, h, group_size=group_size)
        w2_f32 = dequant_rowmajor_u4b8(w2_q, w2_s, inter, group_size=group_size)
        xf = x.astype(_np.float32)
        gu = xf @ w1_f32.T
        gate = gu[:, :inter]
        up = gu[:, inter:]
        gate_clip = _np.clip(gate, -80.0, 80.0)
        silu = _np.where(gate < -80.0, 0.0, gate / (1.0 + _np.exp(-gate_clip))).astype(_np.float32)
        act = silu * up
        y = act @ w2_f32.T
        if routing_weights is not None:
            rw = _np.asarray(routing_weights, dtype=_np.float32).reshape(-1, 1)
            y = y * rw
        return y.astype(x.dtype)

    x_rows = [list(r) for r in x]
    if not x_rows:
        return []
    h = len(x_rows[0]) if hidden is None else int(hidden)
    inter = len(w1_q) // 2 if intermediate is None else int(intermediate)
    w1_f32 = dequant_rowmajor_u4b8(w1_q, w1_s, h, group_size=group_size)
    w2_f32 = dequant_rowmajor_u4b8(w2_q, w2_s, inter, group_size=group_size)
    out: List[List[float]] = []
    for t_idx, xr in enumerate(x_rows):
        act = [0.0] * inter
        for i in range(inter):
            wg = w1_f32[i]
            wu = w1_f32[inter + i]
            g = sum(float(xr[j]) * wg[j] for j in range(h))
            u = sum(float(xr[j]) * wu[j] for j in range(h))
            act[i] = _silu_scalar(g) * u
        rw = float(routing_weights[t_idx]) if routing_weights is not None else 1.0
        out.append([
            rw * sum(act[i] * w2_f32[r][i] for i in range(inter))
            for r in range(h)
        ])
    return out


class Avx2ColdExpertBackend:
    """Wrapper around `libvolta_avx2_cold.{so,dll}` with transparent reference fallback."""

    def __init__(
        self,
        lib_path: Optional[Path | str] = None,
        num_threads: Optional[int] = None,
        require_native: bool = False,
    ) -> None:
        self.lib_path = Path(lib_path) if lib_path is not None else default_avx2_lib_path()
        self._explicit_threads = num_threads
        self._lib: Optional[ctypes.CDLL] = None

        if self.lib_path.is_file():
            self._lib = self._load_cdll(self.lib_path)
            self._bind_signatures(self._lib)
            abi = int(self._lib.vml_avx2_abi_version())
            if abi != VML_AVX2_EXPECTED_ABI:
                raise RuntimeError(
                    f"libvolta_avx2_cold ABI mismatch: got {abi}, expected {VML_AVX2_EXPECTED_ABI}"
                )
        elif require_native:
            raise FileNotFoundError(
                f"AVX2 cold-expert library not found at {self.lib_path}. "
                "Build via: make -C csrc/avx2_cold_gemv"
            )

    @staticmethod
    def _load_cdll(path: Path) -> ctypes.CDLL:
        if sys.platform == "win32":
            # Ensure DLL dependencies (e.g. libgomp) in the same directory or compiler PATH resolve.
            return ctypes.CDLL(str(path), winmode=0)
        return ctypes.CDLL(str(path))

    @staticmethod
    def _bind_signatures(lib: ctypes.CDLL) -> None:
        c = ctypes
        lib.vml_avx2_abi_version.argtypes = []
        lib.vml_avx2_abi_version.restype = c.c_int32

        lib.vml_avx2_has_avx2_isa.argtypes = []
        lib.vml_avx2_has_avx2_isa.restype = c.c_int32

        lib.vml_avx2_physical_core_count.argtypes = []
        lib.vml_avx2_physical_core_count.restype = c.c_int32

        lib.vml_avx2_default_threads.argtypes = []
        lib.vml_avx2_default_threads.restype = c.c_int32

        gemv_args = [
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.c_int32,
        ]
        lib.vml_avx2_w4a16_gemv_f32.argtypes = gemv_args
        lib.vml_avx2_w4a16_gemv_f32.restype = c.c_int32
        lib.vml_avx2_w4a16_gemv_f16.argtypes = gemv_args
        lib.vml_avx2_w4a16_gemv_f16.restype = c.c_int32

        mlp_args = [
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p,
            c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.c_int32,
        ]
        lib.vml_avx2_w4a16_swiglu_mlp_f32.argtypes = mlp_args
        lib.vml_avx2_w4a16_swiglu_mlp_f32.restype = c.c_int32
        lib.vml_avx2_w4a16_swiglu_mlp_f16.argtypes = mlp_args
        lib.vml_avx2_w4a16_swiglu_mlp_f16.restype = c.c_int32

    @classmethod
    def try_load(
        cls,
        lib_path: Optional[Path | str] = None,
        num_threads: Optional[int] = None,
    ) -> "Avx2ColdExpertBackend":
        return cls(lib_path=lib_path, num_threads=num_threads, require_native=False)

    @property
    def is_native_available(self) -> bool:
        return self._lib is not None

    @property
    def has_avx2_isa(self) -> bool:
        if self._lib is None:
            return False
        return bool(self._lib.vml_avx2_has_avx2_isa())

    @property
    def physical_cores(self) -> int:
        if self._lib is not None:
            return int(self._lib.vml_avx2_physical_core_count())
        return detect_physical_cores()

    @property
    def num_threads(self) -> int:
        if self._explicit_threads is not None:
            return resolve_avx2_threads(self._explicit_threads)
        if self._lib is not None:
            return int(self._lib.vml_avx2_default_threads())
        return resolve_avx2_threads(None)

    def _effective_threads(self, num_threads: Optional[int]) -> int:
        if num_threads is not None:
            return resolve_avx2_threads(num_threads)
        if self._explicit_threads is not None:
            return resolve_avx2_threads(self._explicit_threads)
        return 0  # Let C++ honor VOLTA_AVX2_THREADS or physical core count.

    @staticmethod
    def _check_rc(rc: int, name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{name} failed with error code {rc}")

    def gemv(
        self,
        x,
        w_q,
        scales,
        k_cols: Optional[int] = None,
        group_size: int = 128,
        num_threads: Optional[int] = None,
    ):
        """Compute `y[T, N] = x[T, K] @ dequant(w_q, scales)^T` via AVX2 or reference fallback."""
        if self._lib is None:
            return reference_w4a16_gemv(x, w_q, scales, k_cols=k_cols, group_size=group_size)

        nt = self._effective_threads(num_threads)

        if _is_torch_tensor(x):
            import torch

            if x.device.type != "cpu":
                raise ValueError("Avx2ColdExpertBackend.gemv expects a CPU tensor")
            t_rows = int(x.shape[0])
            k = int(x.shape[1]) if k_cols is None else int(k_cols)
            n_rows = int(w_q.shape[0])
            xc = x.contiguous()
            wqc = w_q.contiguous()
            scc = scales.contiguous()
            if xc.dtype == torch.float32:
                out = torch.empty((t_rows, n_rows), dtype=torch.float32)
                rc = self._lib.vml_avx2_w4a16_gemv_f32(
                    xc.data_ptr(), wqc.data_ptr(), scc.data_ptr(), out.data_ptr(),
                    t_rows, n_rows, k, int(group_size), nt,
                )
                self._check_rc(rc, "vml_avx2_w4a16_gemv_f32")
                return out
            if xc.dtype == torch.float16:
                out = torch.empty((t_rows, n_rows), dtype=torch.float16)
                rc = self._lib.vml_avx2_w4a16_gemv_f16(
                    xc.data_ptr(), wqc.data_ptr(), scc.data_ptr(), out.data_ptr(),
                    t_rows, n_rows, k, int(group_size), nt,
                )
                self._check_rc(rc, "vml_avx2_w4a16_gemv_f16")
                return out
            raise TypeError(f"Unsupported torch dtype for AVX2 GEMV: {xc.dtype}")

        if _is_numpy_array(x):
            t_rows = int(x.shape[0])
            k = int(x.shape[1]) if k_cols is None else int(k_cols)
            n_rows = int(w_q.shape[0])
            xc = _np.ascontiguousarray(x)
            wqc = _np.ascontiguousarray(w_q)
            scc = _np.ascontiguousarray(scales)
            if xc.dtype == _np.float32:
                out = _np.empty((t_rows, n_rows), dtype=_np.float32)
                rc = self._lib.vml_avx2_w4a16_gemv_f32(
                    xc.ctypes.data, wqc.ctypes.data, scc.ctypes.data, out.ctypes.data,
                    t_rows, n_rows, k, int(group_size), nt,
                )
                self._check_rc(rc, "vml_avx2_w4a16_gemv_f32")
                return out
            if xc.dtype == _np.float16:
                out = _np.empty((t_rows, n_rows), dtype=_np.float16)
                rc = self._lib.vml_avx2_w4a16_gemv_f16(
                    xc.ctypes.data, wqc.ctypes.data, scc.ctypes.data, out.ctypes.data,
                    t_rows, n_rows, k, int(group_size), nt,
                )
                self._check_rc(rc, "vml_avx2_w4a16_gemv_f16")
                return out
            raise TypeError(f"Unsupported numpy dtype for AVX2 GEMV: {xc.dtype}")

        # Pure-Python lists -> flat array.array buffers directly into C-ABI!
        x_rows = [list(r) for r in x]
        t_rows = len(x_rows)
        if t_rows == 0:
            return []
        k = len(x_rows[0]) if k_cols is None else int(k_cols)
        n_rows = len(w_q)
        x_buf = array.array("f", (float(v) for row in x_rows for v in row))
        wq_buf = array.array("I", (int(v) & 0xFFFFFFFF for row in w_q for v in row))
        sc_buf = array.array(
            "H",
            (int(v) & 0xFFFF if isinstance(v, int) else f32_to_f16_bits(float(v)) for row in scales for v in row),
        )
        y_buf = array.array("f", [0.0] * (t_rows * n_rows))
        rc = self._lib.vml_avx2_w4a16_gemv_f32(
            x_buf.buffer_info()[0],
            wq_buf.buffer_info()[0],
            sc_buf.buffer_info()[0],
            y_buf.buffer_info()[0],
            t_rows, n_rows, k, int(group_size), nt,
        )
        self._check_rc(rc, "vml_avx2_w4a16_gemv_f32")
        return [list(y_buf[t * n_rows : (t + 1) * n_rows]) for t in range(t_rows)]

    def swiglu_mlp(
        self,
        x,
        w1_q,
        w1_s,
        w2_q,
        w2_s,
        hidden: Optional[int] = None,
        intermediate: Optional[int] = None,
        routing_weights=None,
        group_size: int = 128,
        num_threads: Optional[int] = None,
    ):
        """Compute W4A16 SwiGLU MLP `weight * ((silu(x@gate^T)*(x@up^T)) @ down^T)`."""
        if self._lib is None:
            return reference_w4a16_swiglu_mlp(
                x, w1_q, w1_s, w2_q, w2_s,
                hidden=hidden, intermediate=intermediate,
                routing_weights=routing_weights, group_size=group_size,
            )

        nt = self._effective_threads(num_threads)

        if _is_torch_tensor(x):
            import torch

            if x.device.type != "cpu":
                raise ValueError("Avx2ColdExpertBackend.swiglu_mlp expects a CPU tensor")
            t_rows = int(x.shape[0])
            h = int(x.shape[1]) if hidden is None else int(hidden)
            inter = int(w1_q.shape[0]) // 2 if intermediate is None else int(intermediate)
            xc = x.contiguous()
            w1qc, w1sc = w1_q.contiguous(), w1_s.contiguous()
            w2qc, w2sc = w2_q.contiguous(), w2_s.contiguous()
            rwc = (
                routing_weights.detach().to(device="cpu", dtype=torch.float32).reshape(-1).contiguous()
                if routing_weights is not None
                else None
            )
            rw_ptr = rwc.data_ptr() if rwc is not None else 0
            if xc.dtype == torch.float32:
                out = torch.empty((t_rows, h), dtype=torch.float32)
                rc = self._lib.vml_avx2_w4a16_swiglu_mlp_f32(
                    xc.data_ptr(), w1qc.data_ptr(), w1sc.data_ptr(),
                    w2qc.data_ptr(), w2sc.data_ptr(), out.data_ptr(), rw_ptr,
                    t_rows, h, inter, int(group_size), nt,
                )
                self._check_rc(rc, "vml_avx2_w4a16_swiglu_mlp_f32")
                return out
            if xc.dtype == torch.float16:
                out = torch.empty((t_rows, h), dtype=torch.float16)
                rc = self._lib.vml_avx2_w4a16_swiglu_mlp_f16(
                    xc.data_ptr(), w1qc.data_ptr(), w1sc.data_ptr(),
                    w2qc.data_ptr(), w2sc.data_ptr(), out.data_ptr(), rw_ptr,
                    t_rows, h, inter, int(group_size), nt,
                )
                self._check_rc(rc, "vml_avx2_w4a16_swiglu_mlp_f16")
                return out
            raise TypeError(f"Unsupported torch dtype for AVX2 SwiGLU MLP: {xc.dtype}")

        if _is_numpy_array(x):
            t_rows = int(x.shape[0])
            h = int(x.shape[1]) if hidden is None else int(hidden)
            inter = int(w1_q.shape[0]) // 2 if intermediate is None else int(intermediate)
            xc = _np.ascontiguousarray(x)
            w1qc, w1sc = _np.ascontiguousarray(w1_q), _np.ascontiguousarray(w1_s)
            w2qc, w2sc = _np.ascontiguousarray(w2_q), _np.ascontiguousarray(w2_s)
            rwc = (
                _np.ascontiguousarray(routing_weights, dtype=_np.float32).reshape(-1)
                if routing_weights is not None
                else None
            )
            rw_ptr = rwc.ctypes.data if rwc is not None else 0
            if xc.dtype == _np.float32:
                out = _np.empty((t_rows, h), dtype=_np.float32)
                rc = self._lib.vml_avx2_w4a16_swiglu_mlp_f32(
                    xc.ctypes.data, w1qc.ctypes.data, w1sc.ctypes.data,
                    w2qc.ctypes.data, w2sc.ctypes.data, out.ctypes.data, rw_ptr,
                    t_rows, h, inter, int(group_size), nt,
                )
                self._check_rc(rc, "vml_avx2_w4a16_swiglu_mlp_f32")
                return out
            if xc.dtype == _np.float16:
                out = _np.empty((t_rows, h), dtype=_np.float16)
                rc = self._lib.vml_avx2_w4a16_swiglu_mlp_f16(
                    xc.ctypes.data, w1qc.ctypes.data, w1sc.ctypes.data,
                    w2qc.ctypes.data, w2sc.ctypes.data, out.ctypes.data, rw_ptr,
                    t_rows, h, inter, int(group_size), nt,
                )
                self._check_rc(rc, "vml_avx2_w4a16_swiglu_mlp_f16")
                return out
            raise TypeError(f"Unsupported numpy dtype for AVX2 SwiGLU MLP: {xc.dtype}")

        # Pure-Python lists -> flat array.array buffers directly into C-ABI
        x_rows = [list(r) for r in x]
        t_rows = len(x_rows)
        if t_rows == 0:
            return []
        h = len(x_rows[0]) if hidden is None else int(hidden)
        inter = len(w1_q) // 2 if intermediate is None else int(intermediate)
        x_buf = array.array("f", (float(v) for row in x_rows for v in row))
        w1q_buf = array.array("I", (int(v) & 0xFFFFFFFF for row in w1_q for v in row))
        w1s_buf = array.array(
            "H",
            (int(v) & 0xFFFF if isinstance(v, int) else f32_to_f16_bits(float(v)) for row in w1_s for v in row),
        )
        w2q_buf = array.array("I", (int(v) & 0xFFFFFFFF for row in w2_q for v in row))
        w2s_buf = array.array(
            "H",
            (int(v) & 0xFFFF if isinstance(v, int) else f32_to_f16_bits(float(v)) for row in w2_s for v in row),
        )
        rw_buf = array.array("f", (float(v) for v in routing_weights)) if routing_weights is not None else None
        rw_ptr = rw_buf.buffer_info()[0] if rw_buf is not None else 0
        y_buf = array.array("f", [0.0] * (t_rows * h))
        rc = self._lib.vml_avx2_w4a16_swiglu_mlp_f32(
            x_buf.buffer_info()[0],
            w1q_buf.buffer_info()[0],
            w1s_buf.buffer_info()[0],
            w2q_buf.buffer_info()[0],
            w2s_buf.buffer_info()[0],
            y_buf.buffer_info()[0],
            rw_ptr,
            t_rows, h, inter, int(group_size), nt,
        )
        self._check_rc(rc, "vml_avx2_w4a16_swiglu_mlp_f32")
        return [list(y_buf[t * h : (t + 1) * h]) for t in range(t_rows)]

    def swiglu_mlp_expert(
        self,
        x,
        expert: RowMajorU4B8Expert,
        routing_weights=None,
        num_threads: Optional[int] = None,
    ):
        """Convenience helper running `RowMajorU4B8Expert`."""
        return self.swiglu_mlp(
            x,
            expert.w1_q,
            expert.w1_s,
            expert.w2_q,
            expert.w2_s,
            hidden=expert.hidden,
            intermediate=expert.intermediate,
            routing_weights=routing_weights,
            group_size=expert.group_size,
            num_threads=num_threads,
        )
