# SPDX-License-Identifier: Apache-2.0
# Algorithmic pattern for exact lossless BF16 -> FP16 * 2^e router and shared-expert
# gate fusion adapted from Ruleryak/seventy (Apache-2.0).
"""Exact lossless `BF16 -> FP16 * 2^e` `[router; shared_expert_gate]` weight fusion.

Volta (`sm_70`) Tensor Cores (`hmma.884`) execute native `FP16 -> FP32` GEMMs but have
no native `BF16` hardware support. Because IEEE-754 `BF16` has 7 explicit mantissa bits
while `FP16` has 10 explicit mantissa bits, multiplying a `BF16` (or low-mantissa `FP32`)
weight matrix by an exact power of two `2^e` (`e = floor(log2(32768.0 / max_abs))`) shifts
only the exponent and fits losslessly into `FP16` whenever the matrix's dynamic range does
not spill past `FP16` subnormal precision.

Every fused matrix is guarded by an explicit bit-exactness proof:
  1. `torch.equal((w * 2^e).to(torch.float16).to(w.dtype), w * 2^e)`
  2. `torch.equal(w_fp16.to(torch.float32) * 2^-e, w.to(torch.float32))`
     (guards against silent underflow during `w * 2^e` on extreme dynamic ranges).

If any element fails bit-exactness (or is non-finite, or `|e| > 126` where `2^-e` leaves
normal `FP32` range), `fuse_router_and_shared_gate` fails closed and retains the original
unfused weights for safe FP32 fallback execution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

FP16_SAFE_TARGET_MAX = 32768.0
MAX_FP32_NORMAL_EXPONENT = 126


@dataclass(frozen=True)
class FusedRouterWeights:
    """Result of exact lossless `[w_router; w_shared_gate]` FP16 power-of-two scaling."""

    weight_fp16: Optional[Any]
    fallback_router: Optional[Any]
    fallback_shared_gate: Optional[Any]
    exponent: int
    scale: float
    inv_scale: float
    num_experts: int
    hidden_size: int
    has_shared_gate: bool
    source_dtype: Any
    is_exact: bool
    fallback_reason: Optional[str] = None

    @property
    def fused_rows(self) -> int:
        return self.num_experts + (1 if self.has_shared_gate else 0)


def compute_exact_fp16_exponent(max_abs: float) -> int:
    """Compute `e = floor(log2(32768.0 / max_abs))` exactly for finite `max_abs >= 0`.

    Returns `0` for all-zero tensors (`max_abs == 0.0`). Uses `math.frexp` so exact
    powers of two cannot suffer division/log2 ULP drift and tiny subnormals cannot
    overflow `32768.0 / max_abs`.
    """
    val = float(max_abs)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"max_abs must be finite and non-negative, got {max_abs!r}")
    if val == 0.0:
        return 0
    # val = m * 2^k with 0.5 <= m < 1.0  =>  32768 / val = (1 / m) * 2^(15 - k).
    # For m == 0.5, 1/m == 2.0 so floor(log2) = 16 - k; otherwise 1 < 1/m < 2 so 15 - k.
    mant, exp = math.frexp(val)
    return (16 - exp) if mant == 0.5 else (15 - exp)


def try_scale_to_exact_fp16(
    weight: Any,
) -> Tuple[Optional[Any], int, float, Optional[str]]:
    """Attempt lossless power-of-two scaling of a BF16/FP32/FP16 tensor into FP16.

    Returns `(weight_fp16_or_none, exponent, inv_scale, failure_reason)`.
    When `weight_fp16_or_none` is not `None`, it is contiguous `torch.float16` and
    proven bit-exact against `weight` via `torch.equal`.
    """
    import torch

    if weight.dtype not in (torch.bfloat16, torch.float32, torch.float16):
        raise TypeError(
            f"Unsupported weight dtype {weight.dtype}; expected bfloat16, float32, or float16"
        )

    if weight.numel() == 0:
        return torch.empty_like(weight, dtype=torch.float16).contiguous(), 0, 1.0, None

    w_det = weight.detach()
    if not bool(torch.isfinite(w_det).all().item()):
        return None, 0, 1.0, "non_finite"

    max_abs = float(w_det.abs().max().item())
    if max_abs == 0.0:
        w_zero = torch.zeros_like(w_det, dtype=torch.float16).contiguous()
        return w_zero, 0, 1.0, None

    if w_det.dtype == torch.float16:
        return w_det.contiguous(), 0, 1.0, None

    exp = compute_exact_fp16_exponent(max_abs)
    if exp < -MAX_FP32_NORMAL_EXPONENT or exp > MAX_FP32_NORMAL_EXPONENT:
        return None, 0, 1.0, "exponent_out_of_fp32_normal_range"

    scale = math.ldexp(1.0, exp)
    inv_scale = math.ldexp(1.0, -exp)

    # Multiply in `w_det.dtype` using exact normal power-of-two scalar (exponent shift only).
    scale_t = torch.tensor(scale, dtype=w_det.dtype, device=w_det.device)
    w_scaled = w_det * scale_t
    if not bool(torch.isfinite(w_scaled).all().item()):
        return None, 0, 1.0, "scaled_non_finite"

    w_fp16 = w_scaled.to(torch.float16)
    if not bool(torch.isfinite(w_fp16).all().item()):
        return None, 0, 1.0, "fp16_overflow"

    # Explicit bit-exactness proof requested for lossless FP16 conversion.
    if not torch.equal(w_fp16.to(w_det.dtype), w_scaled):
        return None, 0, 1.0, "fp16_not_bit_exact"

    # Secondary round-trip proof in FP32 to catch silent underflow during `w * 2^e`
    # when a matrix spans huge exponents (e.g. [2^120, 2^-30] in BF16).
    inv_scale_f32 = torch.tensor(inv_scale, dtype=torch.float32, device=w_det.device)
    if not torch.equal(w_fp16.to(torch.float32) * inv_scale_f32, w_det.to(torch.float32)):
        return None, 0, 1.0, "scale_roundtrip_not_bit_exact"

    return w_fp16.contiguous(), exp, inv_scale, None


def fuse_router_and_shared_gate(
    w_router: Any,
    w_shared_gate: Optional[Any] = None,
    *,
    strict: bool = False,
) -> FusedRouterWeights:
    """Fuse `w_router [E, H]` and optional `w_shared_gate [1, H]` into one exact FP16 matrix.

    Args:
        w_router: 2D routing weight tensor of shape `[E, H]` (`bfloat16`, `float32`, or `float16`).
        w_shared_gate: Optional 2D shared-expert gate tensor of shape `[1, H]` matching
            `w_router`'s dtype and device.
        strict: If `True`, raise `ValueError` instead of returning a fail-closed fallback
            when the joint matrix cannot be represented bit-exactly in scaled `FP16`.

    Returns:
        `FusedRouterWeights` containing either:
          - `is_exact=True`, contiguous `weight_fp16` of shape `[E(+1), H]` and scalar
            `inv_scale = 2^-e` suitable for a single-launch `FP16 -> FP32` Tensor Core GEMM
            (e.g. `cublasGemmEx(..., CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, alpha=inv_scale)`), or
          - `is_exact=False`, `weight_fp16=None`, and contiguous fallback tensors.
    """
    import torch

    if w_router.ndim != 2:
        raise ValueError(f"w_router must be 2D [E, H], got shape {tuple(w_router.shape)}")
    num_experts, hidden_size = int(w_router.shape[0]), int(w_router.shape[1])

    has_shared = w_shared_gate is not None
    if has_shared:
        if w_shared_gate.ndim != 2 or tuple(int(d) for d in w_shared_gate.shape) != (1, hidden_size):
            raise ValueError(
                f"w_shared_gate must have shape (1, {hidden_size}), "
                f"got {tuple(w_shared_gate.shape)}"
            )
        if w_shared_gate.dtype != w_router.dtype:
            raise ValueError(
                f"w_shared_gate dtype ({w_shared_gate.dtype}) must match "
                f"w_router dtype ({w_router.dtype})"
            )
        if w_shared_gate.device != w_router.device:
            raise ValueError(
                f"w_shared_gate device ({w_shared_gate.device}) must match "
                f"w_router device ({w_router.device})"
            )
        w_cat = torch.cat([w_router, w_shared_gate], dim=0)
    else:
        w_cat = w_router

    w_fp16, exp, inv_scale, reason = try_scale_to_exact_fp16(w_cat)
    if w_fp16 is not None:
        return FusedRouterWeights(
            weight_fp16=w_fp16,
            fallback_router=None,
            fallback_shared_gate=None,
            exponent=exp,
            scale=math.ldexp(1.0, exp),
            inv_scale=inv_scale,
            num_experts=num_experts,
            hidden_size=hidden_size,
            has_shared_gate=has_shared,
            source_dtype=w_router.dtype,
            is_exact=True,
            fallback_reason=None,
        )

    if strict:
        raise ValueError(
            f"Cannot losslessly fuse router weights into scaled FP16 (reason={reason})"
        )

    return FusedRouterWeights(
        weight_fp16=None,
        fallback_router=w_router.detach().contiguous(),
        fallback_shared_gate=(
            w_shared_gate.detach().contiguous() if w_shared_gate is not None else None
        ),
        exponent=0,
        scale=1.0,
        inv_scale=1.0,
        num_experts=num_experts,
        hidden_size=hidden_size,
        has_shared_gate=has_shared,
        source_dtype=w_router.dtype,
        is_exact=False,
        fallback_reason=reason,
    )


def fused_router_gemm(
    x: Any,
    fused: FusedRouterWeights,
) -> Tuple[Any, Optional[Any]]:
    """Compute `(router_logits, shared_gate_logit)` in FP32 from `FusedRouterWeights`.

    When `fused.is_exact` is `True`, runs a single fused matrix multiplication against
    `fused.weight_fp16` with FP32 accumulation and applies `fused.inv_scale = 2^-e` in FP32
    (preventing FP16 output overflow when weights are scaled up to `32768.0`). On CUDA
    `sm_70`, callers with a direct cuBLAS binding can pass `fused.weight_fp16` and
    `alpha=fused.inv_scale` straight into `cublasGemmEx(CUDA_R_16F, CUDA_R_16F, CUDA_R_32F)`.

    When `fused.is_exact` is `False` (fail-closed fallback), runs separate FP32 matmuls
    against `fallback_router` and `fallback_shared_gate`.
    """
    import torch

    if x.ndim < 1 or int(x.shape[-1]) != fused.hidden_size:
        raise ValueError(
            f"x last dimension must equal hidden_size={fused.hidden_size}, "
            f"got shape {tuple(x.shape)}"
        )
    lead_shape = tuple(int(d) for d in x.shape[:-1])
    x_2d = x.reshape(-1, fused.hidden_size).to(torch.float32)

    if fused.is_exact:
        assert fused.weight_fp16 is not None
        if fused.fused_rows == 0 or x_2d.shape[0] == 0:
            all_logits = torch.empty(
                (x_2d.shape[0], fused.fused_rows), dtype=torch.float32, device=x.device
            )
        else:
            all_logits = torch.mm(x_2d, fused.weight_fp16.to(torch.float32).t())
            if fused.exponent != 0:
                all_logits = all_logits * fused.inv_scale
        router_logits = all_logits[:, : fused.num_experts].reshape(*lead_shape, fused.num_experts)
        shared_logits = (
            all_logits[:, fused.num_experts :].reshape(*lead_shape, 1)
            if fused.has_shared_gate
            else None
        )
        return router_logits, shared_logits

    assert fused.fallback_router is not None
    router_logits = torch.mm(x_2d, fused.fallback_router.to(torch.float32).t()).reshape(
        *lead_shape, fused.num_experts
    )
    shared_logits = (
        torch.mm(x_2d, fused.fallback_shared_gate.to(torch.float32).t()).reshape(*lead_shape, 1)
        if fused.has_shared_gate and fused.fallback_shared_gate is not None
        else None
    )
    return router_logits, shared_logits


__all__ = [
    "FP16_SAFE_TARGET_MAX",
    "FusedRouterWeights",
    "MAX_FP32_NORMAL_EXPONENT",
    "compute_exact_fp16_exponent",
    "fuse_router_and_shared_gate",
    "fused_router_gemm",
    "try_scale_to_exact_fp16",
]
