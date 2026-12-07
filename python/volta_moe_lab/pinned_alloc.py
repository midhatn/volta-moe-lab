# SPDX-License-Identifier: Apache-2.0
# Algorithmic pattern for exact-size cudaHostRegister pinned host slab allocation
# adapted from Ruleryak/seventy (Apache-2.0).
"""Exact-size 256-byte-aligned pinned host memory allocator via `cudaHostRegister`.

PyTorch's `CachingHostAllocator` (`pin_memory=True`) rounds large pinned allocations
up to power-of-two size classes (for example, `9 GiB -> 16 GiB`, locking `7 GiB` of
unused host RAM). For long-lived multi-GiB cold-expert weight slabs, allocating an
exact-size 256-byte-aligned contiguous host buffer and calling `cudaHostRegister`
directly eliminates power-of-two rounding (`~40-50%` locked RAM savings near bin
boundaries) while preserving 256-byte alignment for AVX2/AVX-512 SIMD and PCIe DMA.

Lifetime management uses `weakref.finalize` on a lightweight `__array_interface__`
owner object referenced by `aligned_ndarray.base` (which PyTorch's `torch.from_numpy`
storage deleter holds strongly). As a result:
  1. Derived views/slices (`t[i]`, `t.view(...)`, `as_stacked_strided_views()`) keep
     the registration alive even after the original `torch.Tensor` reference is dropped.
  2. When the final view drops, `cudaHostUnregister(ptr)` runs strictly once while
     the backing `raw` buffer is still mapped and referenced by the finalizer args.
  3. After unregistration completes, the backing buffer is released with zero leaks
     and zero double-unregisters (no reference cycles).

Note: Keep tiny transient per-forward activation buffers on PyTorch's cached
`pin_memory=True` allocator to avoid paying per-step `cudaHostRegister` OS page-lock
ioctl latency in the decode hot path.
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
import threading
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - allows stdlib-only CPU tests to import module
    np = None  # type: ignore[assignment]

DEFAULT_PIN_ALIGNMENT_BYTES = 256
CUDA_HOST_REGISTER_DEFAULT = 0
CUDA_SUCCESS = 0

_POSIX_CUDART_CANDIDATES: Tuple[str, ...] = (
    "libcudart.so.12",
    "libcudart.so.13",
    "libcudart.so.11.0",
    "libcudart.so",
)

_WINDOWS_CUDART_CANDIDATES: Tuple[str, ...] = (
    "cudart64_12.dll",
    "cudart64_120.dll",
    "cudart64_13.dll",
    "cudart64_130.dll",
    "cudart64_110.dll",
)

_CUDART_LOCK = threading.Lock()
_CUDART_CACHED: Optional[Any] = None
_CUDART_SEARCHED = False


def validate_alignment(alignment: int) -> int:
    """Validate that `alignment` is a positive power of two."""
    value = int(alignment)
    if value <= 0 or (value & (value - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment!r}")
    return value


def next_power_of_two(nbytes: int) -> int:
    """Return the smallest power of two `>= nbytes` (`0` for `nbytes == 0`)."""
    value = int(nbytes)
    if value < 0:
        raise ValueError(f"nbytes must be non-negative, got {nbytes!r}")
    if value == 0:
        return 0
    return 1 << (value - 1).bit_length()


@dataclass(frozen=True)
class ExactPinAccounting:
    """Byte-level locked-RAM comparison between exact pinning and power-of-two rounding."""

    requested_bytes: int
    alignment_bytes: int
    overalloc_bytes: int
    registered_bytes: int
    pow2_rounded_bytes: int
    saved_locked_bytes: int
    saved_fraction: float


def estimate_exact_pin_savings(
    requested_bytes: int,
    alignment: int = DEFAULT_PIN_ALIGNMENT_BYTES,
) -> ExactPinAccounting:
    """Compute exact locked-RAM savings vs PyTorch power-of-two `pin_memory=True` rounding."""
    align = validate_alignment(alignment)
    req = int(requested_bytes)
    if req < 0:
        raise ValueError(f"requested_bytes must be non-negative, got {requested_bytes!r}")
    if req == 0:
        return ExactPinAccounting(
            requested_bytes=0,
            alignment_bytes=align,
            overalloc_bytes=0,
            registered_bytes=0,
            pow2_rounded_bytes=0,
            saved_locked_bytes=0,
            saved_fraction=0.0,
        )
    overalloc = req + (align - 1)
    pow2 = next_power_of_two(req)
    saved = max(0, pow2 - req)
    frac = float(saved) / float(pow2) if pow2 > 0 else 0.0
    return ExactPinAccounting(
        requested_bytes=req,
        alignment_bytes=align,
        overalloc_bytes=overalloc,
        registered_bytes=req,
        pow2_rounded_bytes=pow2,
        saved_locked_bytes=saved,
        saved_fraction=frac,
    )


@dataclass(frozen=True)
class PinnedAllocationInfo:
    """Metadata describing how a host slab tensor was allocated and pinned."""

    method: str  # "cuda_host_register" | "torch_pin_memory" | "pageable_aligned" | "empty"
    requested_bytes: int
    overalloc_bytes: int
    registered_bytes: int
    alignment_bytes: int
    data_ptr: int
    pow2_rounded_bytes: int
    saved_locked_bytes: int
    is_pinned: bool
    is_exact_pinned: bool
    register_error: Optional[int] = None
    fallback_reason: Optional[str] = None


def _configure_cudart_signatures(lib: Any) -> Any:
    """Configure ctypes argtypes/restype on real `ctypes.CDLL` handles."""
    if not (hasattr(lib, "cudaHostRegister") and hasattr(lib, "cudaHostUnregister")):
        raise AttributeError("cudart library handle missing cudaHostRegister/cudaHostUnregister")
    if isinstance(lib, ctypes.CDLL):
        lib.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        lib.cudaHostRegister.restype = ctypes.c_int
        lib.cudaHostUnregister.argtypes = [ctypes.c_void_p]
        lib.cudaHostUnregister.restype = ctypes.c_int
    return lib


def _candidate_cudart_paths() -> Tuple[str, ...]:
    names = list(_WINDOWS_CUDART_CANDIDATES if sys.platform == "win32" else _POSIX_CUDART_CANDIDATES)
    if sys.platform == "win32":
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            bin_dir = Path(cuda_path) / "bin"
            if bin_dir.is_dir():
                for dll in sorted(bin_dir.glob("cudart64_*.dll"), reverse=True):
                    names.append(str(dll))
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and getattr(torch_mod, "__file__", None):
        torch_lib = Path(torch_mod.__file__).resolve().parent / "lib"
        if torch_lib.is_dir():
            pattern = "cudart64_*.dll" if sys.platform == "win32" else "libcudart.so*"
            for entry in sorted(torch_lib.glob(pattern), reverse=True):
                names.append(str(entry))
    # Preserve order while deduplicating
    seen = set()
    ordered = []
    for item in names:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    return tuple(ordered)


def load_cudart(
    lib_names: Optional[Sequence[str]] = None,
    *,
    use_cache: bool = True,
) -> Optional[ctypes.CDLL]:
    """Load the CUDA runtime library for `cudaHostRegister`/`cudaHostUnregister`.

    Prefers `libcudart.so.12` on POSIX and `cudart64_*.dll` on Windows. Returns
    `None` cleanly if no compatible CUDA runtime library is installed.
    """
    global _CUDART_CACHED, _CUDART_SEARCHED

    if lib_names is None and use_cache:
        with _CUDART_LOCK:
            if _CUDART_SEARCHED:
                return _CUDART_CACHED

    candidates = tuple(lib_names) if lib_names is not None else _candidate_cudart_paths()
    found: Optional[ctypes.CDLL] = None
    for name in candidates:
        try:
            lib = ctypes.CDLL(name)
            _configure_cudart_signatures(lib)
            found = lib
            break
        except (OSError, AttributeError):
            continue

    if lib_names is None and use_cache:
        with _CUDART_LOCK:
            _CUDART_CACHED = found
            _CUDART_SEARCHED = True
    return found


def _reset_cudart_cache() -> None:
    """Clear the cached default `cudart` handle (intended for unit tests)."""
    global _CUDART_CACHED, _CUDART_SEARCHED
    with _CUDART_LOCK:
        _CUDART_CACHED = None
        _CUDART_SEARCHED = False


class _AlignedBufferOwner:
    """Weakrefable `__array_interface__` owner backed by an over-allocated `uint8` buffer.

    Holds a strong reference to `raw` so memory stays mapped even if a finalizer is
    invoked explicitly before all views drop, while `raw` holds zero references back
    to this owner (no reference cycle).
    """

    __slots__ = ("__array_interface__", "__weakref__", "_raw")

    def __init__(self, aligned_ptr: int, nbytes: int, raw: Any) -> None:
        self._raw = raw
        self.__array_interface__ = {
            "version": 3,
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (aligned_ptr, False),
            "strides": None,
        }


def _unregister_host_memory(
    cudart: Any,
    ptr: int,
    raw_keepalive: Any,
    state: list,
    lock: threading.Lock,
) -> None:
    """One-shot finalizer calling `cudaHostUnregister(ptr)` while `raw_keepalive` is alive."""
    with lock:
        if state[0]:
            return
        state[0] = True
    try:
        # `raw_keepalive` stays strongly referenced across this call so the virtual
        # pages backing `ptr` cannot be unmapped before CUDA unregisters them.
        if raw_keepalive is not None:
            cudart.cudaHostUnregister(ptr)
    except Exception:
        # Never raise from a GC / interpreter-shutdown finalizer (e.g. cudart unloading).
        pass


def allocate_aligned_u8_numpy(
    nbytes: int,
    *,
    alignment: int = DEFAULT_PIN_ALIGNMENT_BYTES,
    zero: bool = False,
) -> Tuple[Any, _AlignedBufferOwner, Any, int, int]:
    """Allocate a contiguous 1D `uint8` NumPy array aligned to `alignment` bytes.

    Returns `(aligned_arr, owner, raw_buf, aligned_ptr, overalloc_bytes)`.
    """
    if np is None:
        raise ImportError("numpy is required for aligned exact-size pinned slab allocation")
    align = validate_alignment(alignment)
    req = int(nbytes)
    if req < 0:
        raise ValueError(f"nbytes must be non-negative, got {nbytes!r}")
    if req == 0:
        raw = np.empty(0, dtype=np.uint8)
        ptr = int(raw.ctypes.data)
        owner = _AlignedBufferOwner(ptr, 0, raw)
        return raw, owner, raw, ptr, 0

    overalloc = req + (align - 1)
    raw = np.zeros(overalloc, dtype=np.uint8) if zero else np.empty(overalloc, dtype=np.uint8)
    base_ptr = int(raw.ctypes.data)
    pad = (-base_ptr) & (align - 1)
    aligned_ptr = base_ptr + pad

    owner = _AlignedBufferOwner(aligned_ptr, req, raw)
    aligned_arr = np.asarray(owner)
    if int(aligned_arr.ctypes.data) != aligned_ptr or aligned_arr.base is not owner:
        raise RuntimeError("Failed to create zero-copy aligned NumPy view over backing buffer")
    if aligned_ptr % align != 0:
        raise RuntimeError(f"Aligned pointer 0x{aligned_ptr:x} is not {align}-byte aligned")
    return aligned_arr, owner, raw, aligned_ptr, overalloc


def register_aligned_u8_numpy(
    nbytes: int,
    *,
    alignment: int = DEFAULT_PIN_ALIGNMENT_BYTES,
    flags: int = CUDA_HOST_REGISTER_DEFAULT,
    zero: bool = False,
    cudart: Optional[Any] = None,
) -> Tuple[Any, Optional[weakref.finalize], PinnedAllocationInfo]:
    """Allocate an aligned `uint8` NumPy array and register it via `cudaHostRegister`.

    Raises `RuntimeError` if `cudart` is unavailable or `cudaHostRegister` returns a
    non-zero CUDA error code.
    """
    align = validate_alignment(alignment)
    accounting = estimate_exact_pin_savings(nbytes, alignment=align)
    if accounting.requested_bytes == 0:
        arr = np.empty(0, dtype=np.uint8) if np is not None else None
        if arr is None:
            raise ImportError("numpy is required for aligned exact-size pinned slab allocation")
        info = PinnedAllocationInfo(
            method="empty",
            requested_bytes=0,
            overalloc_bytes=0,
            registered_bytes=0,
            alignment_bytes=align,
            data_ptr=int(arr.ctypes.data),
            pow2_rounded_bytes=0,
            saved_locked_bytes=0,
            is_pinned=False,
            is_exact_pinned=False,
        )
        return arr, None, info

    lib = cudart if cudart is not None else load_cudart()
    if lib is None:
        raise RuntimeError("CUDA runtime library (libcudart/cudart64) is unavailable")
    _configure_cudart_signatures(lib)

    aligned_arr, owner, raw, aligned_ptr, overalloc = allocate_aligned_u8_numpy(
        accounting.requested_bytes, alignment=align, zero=zero
    )
    rc = int(lib.cudaHostRegister(aligned_ptr, accounting.requested_bytes, int(flags)))
    if rc != CUDA_SUCCESS:
        # Registration failed: do NOT attach an unregister finalizer.
        del aligned_arr, owner, raw
        raise RuntimeError(
            f"cudaHostRegister(size={accounting.requested_bytes}, flags={flags}) failed with cudaError={rc}"
        )

    state = [False]
    lock = threading.Lock()
    finalizer = weakref.finalize(owner, _unregister_host_memory, lib, aligned_ptr, raw, state, lock)
    info = PinnedAllocationInfo(
        method="cuda_host_register",
        requested_bytes=accounting.requested_bytes,
        overalloc_bytes=overalloc,
        registered_bytes=accounting.requested_bytes,
        alignment_bytes=align,
        data_ptr=aligned_ptr,
        pow2_rounded_bytes=accounting.pow2_rounded_bytes,
        saved_locked_bytes=accounting.saved_locked_bytes,
        is_pinned=True,
        is_exact_pinned=True,
        register_error=CUDA_SUCCESS,
        fallback_reason=None,
    )
    return aligned_arr, finalizer, info


def allocate_exact_pinned_tensor(
    shape: Sequence[int],
    *,
    dtype: Any = None,
    alignment: int = DEFAULT_PIN_ALIGNMENT_BYTES,
    flags: int = CUDA_HOST_REGISTER_DEFAULT,
    zero: bool = False,
    exact_pin: bool = True,
    fallback_to_torch_pin: bool = True,
    allow_pageable_fallback: bool = True,
    cudart: Optional[Any] = None,
    cuda_available: Optional[bool] = None,
    return_info: bool = False,
) -> Any:
    """Allocate an exact-size 256B-aligned pinned CPU `torch.Tensor` with graceful fallback.

    Args:
        shape: Target tensor shape (all dimensions must be non-negative).
        dtype: PyTorch dtype (defaults to `torch.uint8`). Any dtype is supported via
            zero-copy `.view(dtype).reshape(shape)` over the aligned `uint8` buffer.
        alignment: Required byte alignment (positive power of two, default 256).
        flags: `cudaHostRegister` flags (default `0` = `cudaHostRegisterDefault`).
        zero: If `True`, zero-initialize the allocated buffer.
        exact_pin: If `False`, bypass `cudaHostRegister` and allocate with standard
            PyTorch `pin_memory=True` (opt-out toggle).
        fallback_to_torch_pin: If `True`, fall back to PyTorch `pin_memory=True` when
            `cudaHostRegister` is unavailable or returns an error (e.g. `ulimit -l`).
        allow_pageable_fallback: If `True` and `pin_memory=True` also fails (e.g.
            CPU-only PyTorch builds/tests), return an aligned pageable CPU tensor.
        cudart: Optional injected CUDA runtime handle (real `ctypes.CDLL` or mock).
        cuda_available: Optional override for `torch.cuda.is_available()`. Defaults to
            `True` when an explicit `cudart` handle is provided, else `torch.cuda.is_available()`.
        return_info: If `True`, return `(tensor, PinnedAllocationInfo)`.
    """
    import torch

    align = validate_alignment(alignment)
    norm_shape = tuple(int(d) for d in shape)
    if any(d < 0 for d in norm_shape):
        raise ValueError(f"shape dimensions must be non-negative, got {norm_shape}")
    target_dtype = torch.uint8 if dtype is None else dtype
    numel = int(math.prod(norm_shape)) if norm_shape else 1
    itemsize = int(torch.empty((), dtype=target_dtype).element_size())
    nbytes = numel * itemsize
    accounting = estimate_exact_pin_savings(nbytes, alignment=align)

    if nbytes == 0:
        tensor = torch.empty(norm_shape, dtype=target_dtype, device="cpu")
        info = PinnedAllocationInfo(
            method="empty",
            requested_bytes=0,
            overalloc_bytes=0,
            registered_bytes=0,
            alignment_bytes=align,
            data_ptr=int(tensor.data_ptr()),
            pow2_rounded_bytes=0,
            saved_locked_bytes=0,
            is_pinned=False,
            is_exact_pinned=False,
        )
        return (tensor, info) if return_info else tensor

    def _finish_torch_pin(reason: Optional[str], reg_err: Optional[int]) -> Any:
        fn = torch.zeros if zero else torch.empty
        t = fn(norm_shape, dtype=target_dtype, device="cpu", pin_memory=True)
        inf = PinnedAllocationInfo(
            method="torch_pin_memory",
            requested_bytes=nbytes,
            overalloc_bytes=nbytes,
            registered_bytes=0,
            alignment_bytes=align,
            data_ptr=int(t.data_ptr()),
            pow2_rounded_bytes=accounting.pow2_rounded_bytes,
            saved_locked_bytes=0,
            is_pinned=True,
            is_exact_pinned=False,
            register_error=reg_err,
            fallback_reason=reason,
        )
        return (t, inf) if return_info else t

    def _finish_pageable_aligned(reason: str, reg_err: Optional[int]) -> Any:
        if np is not None:
            aligned_arr, _owner, _raw, aligned_ptr, overalloc = allocate_aligned_u8_numpy(
                nbytes, alignment=align, zero=zero
            )
            t = torch.from_numpy(aligned_arr).view(target_dtype).reshape(norm_shape)
        else:
            fn = torch.zeros if zero else torch.empty
            t = fn(norm_shape, dtype=target_dtype, device="cpu")
            aligned_ptr = int(t.data_ptr())
            overalloc = nbytes
        inf = PinnedAllocationInfo(
            method="pageable_aligned",
            requested_bytes=nbytes,
            overalloc_bytes=overalloc,
            registered_bytes=0,
            alignment_bytes=align,
            data_ptr=aligned_ptr,
            pow2_rounded_bytes=accounting.pow2_rounded_bytes,
            saved_locked_bytes=0,
            is_pinned=False,
            is_exact_pinned=False,
            register_error=reg_err,
            fallback_reason=reason,
        )
        return (t, inf) if return_info else t

    if not exact_pin:
        try:
            return _finish_torch_pin(reason="exact_pin_disabled", reg_err=None)
        except RuntimeError as exc:
            if not allow_pageable_fallback:
                raise
            return _finish_pageable_aligned(
                reason=f"exact_pin_disabled_torch_pin_failed:{exc}", reg_err=None
            )

    has_cuda = (cudart is not None) if cuda_available is None else bool(cuda_available)
    if not has_cuda and cudart is None:
        has_cuda = bool(torch.cuda.is_available())

    fallback_reason: Optional[str] = None
    reg_error: Optional[int] = None

    if np is None:
        fallback_reason = "numpy_unavailable"
    elif not has_cuda:
        fallback_reason = "cuda_unavailable"
    else:
        lib = cudart if cudart is not None else load_cudart()
        if lib is None:
            fallback_reason = "cudart_unavailable"
        else:
            try:
                _configure_cudart_signatures(lib)
                aligned_arr, owner, raw, aligned_ptr, overalloc = allocate_aligned_u8_numpy(
                    nbytes, alignment=align, zero=zero
                )
                rc = int(lib.cudaHostRegister(aligned_ptr, nbytes, int(flags)))
                if rc == CUDA_SUCCESS:
                    state = [False]
                    lock = threading.Lock()
                    weakref.finalize(
                        owner, _unregister_host_memory, lib, aligned_ptr, raw, state, lock
                    )
                    tensor = torch.from_numpy(aligned_arr).view(target_dtype).reshape(norm_shape)
                    # Drop local refs so lifetime is strictly governed by `tensor`'s storage.
                    del aligned_arr, owner, raw
                    info = PinnedAllocationInfo(
                        method="cuda_host_register",
                        requested_bytes=nbytes,
                        overalloc_bytes=overalloc,
                        registered_bytes=nbytes,
                        alignment_bytes=align,
                        data_ptr=aligned_ptr,
                        pow2_rounded_bytes=accounting.pow2_rounded_bytes,
                        saved_locked_bytes=accounting.saved_locked_bytes,
                        is_pinned=True,
                        is_exact_pinned=True,
                        register_error=CUDA_SUCCESS,
                        fallback_reason=None,
                    )
                    return (tensor, info) if return_info else tensor
                # Drop raw backing allocation before attempting fallback to avoid 2x peak RAM.
                del aligned_arr, owner, raw
                reg_error = rc
                fallback_reason = f"cudaHostRegister_error_{rc}"
            except (OSError, AttributeError, RuntimeError) as exc:
                fallback_reason = f"cudaHostRegister_exception:{exc}"

    if fallback_to_torch_pin:
        try:
            return _finish_torch_pin(reason=fallback_reason, reg_err=reg_error)
        except RuntimeError as exc:
            if not allow_pageable_fallback:
                raise
            return _finish_pageable_aligned(
                reason=f"{fallback_reason};torch_pin_failed:{exc}",
                reg_err=reg_error,
            )

    if allow_pageable_fallback:
        return _finish_pageable_aligned(
            reason=fallback_reason or "exact_pin_unavailable",
            reg_err=reg_error,
        )

    raise RuntimeError(
        f"Exact pinned allocation failed ({fallback_reason}) and all fallbacks are disabled"
    )


def concat_exact_pinned(
    tensors: Sequence[Any],
    *,
    dim: int = 0,
    alignment: int = DEFAULT_PIN_ALIGNMENT_BYTES,
    exact_pin: bool = True,
    fallback_to_torch_pin: bool = True,
    allow_pageable_fallback: bool = True,
    cudart: Optional[Any] = None,
    cuda_available: Optional[bool] = None,
    return_info: bool = False,
) -> Any:
    """Concatenate CPU tensors directly into an exact-size pinned destination buffer.

    Avoids both the temporary full-size pageable copy from `torch.cat(...).pin_memory()`
    and PyTorch's power-of-two locked-RAM rounding when `exact_pin=True`.
    """
    import torch

    if not tensors:
        raise ValueError("tensors must be a non-empty sequence")
    first = tensors[0]
    ndim = first.ndim
    norm_dim = dim if dim >= 0 else dim + ndim
    if norm_dim < 0 or norm_dim >= ndim:
        raise ValueError(f"dim {dim} out of range for tensor with ndim={ndim}")

    out_shape = list(int(d) for d in first.shape)
    out_shape[norm_dim] = sum(int(t.shape[norm_dim]) for t in tensors)
    dst, info = allocate_exact_pinned_tensor(
        out_shape,
        dtype=first.dtype,
        alignment=alignment,
        exact_pin=exact_pin,
        fallback_to_torch_pin=fallback_to_torch_pin,
        allow_pageable_fallback=allow_pageable_fallback,
        cudart=cudart,
        cuda_available=cuda_available,
        return_info=True,
    )
    if dst.numel() > 0:
        torch.cat(list(tensors), dim=norm_dim, out=dst)
    return (dst, info) if return_info else dst


__all__ = [
    "CUDA_HOST_REGISTER_DEFAULT",
    "CUDA_SUCCESS",
    "DEFAULT_PIN_ALIGNMENT_BYTES",
    "ExactPinAccounting",
    "PinnedAllocationInfo",
    "allocate_aligned_u8_numpy",
    "allocate_exact_pinned_tensor",
    "concat_exact_pinned",
    "estimate_exact_pin_savings",
    "load_cudart",
    "next_power_of_two",
    "register_aligned_u8_numpy",
    "validate_alignment",
]
