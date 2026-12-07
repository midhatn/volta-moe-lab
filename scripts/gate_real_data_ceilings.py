#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unified Real-Data Ceiling Gate Suite for Volta MoE Lab (pre-kernel Go/No-Go gates).

Per the `real-data-perf-gate` workflow, NO custom GPU quantization kernel
(`W2A16`, `FP4-NoPE` KV, or `hmma.884` Marlin rewrite) is implemented until real
captured model weights, KV tensors, activations, and sequential routing traces
clear these pre-registered theoretical and empirical ceiling bars.

Subcommands (also invocable via `--mode <name>`):
  - `lfu-trace`       : Replay real sequential top-k routing traces through
                        `LfuColdSlotCache` vs equal-VRAM static hot-tier across
                        stationary, domain-shift, and interleaved multi-domain regimes.
  - `w2-cold-tail`    : Offline W2A16 (sym/asym, g=64/128) & W1.58A16 (5 trits/B)
                        footprint + SQNR/MSE/KL/PPL ceiling on coldest 65-75% experts.
  - `kv-fp4-vcenter`  : Offline Q8_0_64 & FP4-NoPE (E2M1, g=32) +/- exact per-channel
                        V-centering (`mu`) KV quantization gate (replaces NO-GO Idea 10).
  - `spec-ev-tau`     : Exact coupon-collector cold-expert union curve vs break-even
                        `tau(B)` for B in 1..16 + dynamic union-aware EV-tau simulator.
  - `prefill-h884`    : Live `fused_marlin_moe` vs cuBLAS FP16 comparison + real
                        activation `max |partial_dot|` FP16-accumulator safety check.
  - `cold-crossover`  : Live 1x vs 2x concurrent pinned H2D BW (4-copy vs 1-slab) +
                        physical-core vs SMT AVX2 W4A16 GEMV crossover calibration.
  - `self-test`       : Pure-CPU verification of all gate math (zero GPU/checkpoint).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_ROOT = _REPO_ROOT / "python"
_P2_PY_ROOT = _REPO_ROOT / "phase2" / "python"
for _p in (str(_PY_ROOT), str(_P2_PY_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - stdlib-only self-test supported
    np = None  # type: ignore[assignment]

from volta_phase2.idea7_ptr_table_lfu import (
    ExpertHotSwapInvariants,
    HybridOffloadV2Runner,
    LfuColdSlotCache,
)

# OCP / IEEE MXFP4 E2M1 representable value ladder (15 distinct finite values; -0 duplicates 0).
FP4_E2M1_LEVELS: Tuple[float, ...] = (
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
    0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
)
FP4_E2M1_MAX = 6.0
FP16_MAX_FINITE = 65504.0

# ---------------------------------------------------------------------------
# Idle-GPU Preflight (Phase 0 of real-data-perf-gate)
# ---------------------------------------------------------------------------


def check_gpus_idle(*, allow_busy: bool = False) -> Dict[str, Any]:
    """Query `nvidia-smi` to confirm target GPUs are idle (0% util, 0 compute apps)."""
    try:
        util_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        ).strip()
        apps_out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        ).strip()
    except Exception as exc:
        if allow_busy:
            return {"checked": False, "warning": str(exc)}
        raise RuntimeError(f"Idle-GPU preflight failed (nvidia-smi unavailable): {exc}") from exc

    gpus = []
    busy_reasons = []
    for line in util_out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            idx, name, util_pct, mem_mb = int(parts[0]), parts[1], int(parts[2]), int(parts[3])
            gpus.append({"index": idx, "name": name, "util_pct": util_pct, "mem_used_mib": mem_mb})
            if util_pct > 0:
                busy_reasons.append(f"GPU {idx} utilization={util_pct}%")

    apps = [ln.strip() for ln in apps_out.splitlines() if ln.strip()]
    if apps:
        busy_reasons.append(f"{len(apps)} active compute process(es)")

    info = {"checked": True, "idle": len(busy_reasons) == 0, "gpus": gpus, "compute_apps": len(apps)}
    if busy_reasons and not allow_busy:
        raise RuntimeError(
            "Idle-GPU preflight BLOCKED benchmark: "
            + "; ".join(busy_reasons)
            + ". Pass --allow-busy-gpu to override (not valid for final A/B records)."
        )
    return info


# ---------------------------------------------------------------------------
# Gate 1: Real Sequential LFU Routing Trace Replay (`lfu-trace`)
# ---------------------------------------------------------------------------


def load_routing_trace(path: Path | str, top_k: Optional[int] = None) -> List[List[int]]:
    """Load sequential token-level routing trace as `list[list[int]]` (`[num_tokens, top_k]`).

    Supports `.npy`, `.npz`, `.pt`, `.json`, `.jsonl`, and raw little-endian int32 `.bin`.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Routing trace file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("topk_ids") or raw.get("routes") or raw.get("trace")
        if not isinstance(raw, list):
            raise ValueError(f"JSON trace {p} must be a list of token top-k lists")
        if raw and isinstance(raw[0], list) and raw[0] and isinstance(raw[0][0], list):
            # Flatten [steps, tokens, top_k] -> [steps*tokens, top_k]
            return [[int(e) for e in tok] for step in raw for tok in step]
        return [[int(e) for e in row] for row in raw]
    if suf == ".jsonl":
        rows: List[List[int]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            if isinstance(item, dict):
                item = item.get("topk_ids", item.get("experts"))
            rows.append([int(e) for e in item])
        return rows
    if suf == ".bin":
        if top_k is None or top_k <= 0:
            raise ValueError("Raw .bin int32 trace requires --top-k")
        data = p.read_bytes()
        if len(data) % (4 * top_k) != 0:
            raise ValueError(f"Trace byte size {len(data)} not divisible by 4 * top_k ({4 * top_k})")
        total_ints = len(data) // 4
        flat = struct.unpack(f"<{total_ints}i", data)
        return [list(flat[i : i + top_k]) for i in range(0, total_ints, top_k)]
    if suf in (".npy", ".npz"):
        if np is None:
            raise ImportError("numpy is required to read .npy/.npz routing traces")
        arr = np.load(str(p))
        if suf == ".npz":
            key = "topk_ids" if "topk_ids" in arr else list(arr.keys())[0]
            arr = arr[key]
        arr = np.asarray(arr, dtype=np.int64)
        if arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D or 3D trace array, got shape {arr.shape}")
        return [[int(x) for x in row] for row in arr.tolist()]
    if suf in (".pt", ".pth"):
        import torch

        obj = torch.load(str(p), map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            obj = obj.get("topk_ids") or obj.get("routes") or next(iter(obj.values()))
        t = obj.to(dtype=torch.int64, device="cpu")
        if t.ndim == 3:
            t = t.reshape(-1, t.shape[-1])
        return [[int(x) for x in row] for row in t.tolist()]
    raise ValueError(f"Unsupported routing trace extension: {suf}")


def build_regime_steps(
    trace_a: Sequence[Sequence[int]],
    trace_b: Optional[Sequence[Sequence[int]]] = None,
    *,
    regime: str = "stationary",
    tokens_per_step: int = 1,
) -> List[List[List[int]]]:
    """Slice sequential token traces into `[steps][tokens][top_k]` for a named regime."""
    if tokens_per_step <= 0:
        raise ValueError(f"tokens_per_step must be positive, got {tokens_per_step}")
    if regime == "stationary":
        seq = [list(r) for r in trace_a]
    elif regime == "domain_shift":
        if trace_b is None:
            mid = len(trace_a) // 2
            seq = [list(r) for r in trace_a[:mid]] + [list(r) for r in trace_a[mid:]]
        else:
            half_a = [list(r) for r in trace_a]
            half_b = [list(r) for r in trace_b]
            n = min(len(half_a), len(half_b))
            seq = half_a[:n] + half_b[:n]
    elif regime == "interleaved":
        if trace_b is None:
            mid = len(trace_a) // 2
            a_part = trace_a[:mid]
            b_part = trace_a[mid:]
        else:
            a_part = trace_a
            b_part = trace_b
        n = min(len(a_part), len(b_part))
        seq = []
        for i in range(n):
            seq.append(list(a_part[i]))
            seq.append(list(b_part[i]))
    else:
        raise ValueError(f"Unsupported regime={regime!r}")

    return [
        seq[i : i + tokens_per_step]
        for i in range(0, len(seq), tokens_per_step)
        if i + tokens_per_step <= len(seq)
    ]


def _top_experts_from_steps(
    steps: Sequence[Sequence[Sequence[int]]],
    num_experts: int,
    count: int,
) -> List[int]:
    freq = [0] * num_experts
    for step in steps:
        for tok in step:
            for e in tok:
                if 0 <= e < num_experts:
                    freq[e] += 1
    ranked = sorted(range(num_experts), key=lambda e: (-freq[e], e))
    return ranked[: min(count, num_experts)]


def replay_lfu_vs_static(
    steps: Sequence[Sequence[Sequence[int]]],
    *,
    num_experts: int,
    num_hot: int,
    num_cache_slots: int,
    hot_ids: Optional[Sequence[int]] = None,
    calibration_steps: int = 0,
    decay: float = 0.875,
    promote_min_hits: float = 1.5,
    max_swaps: int = 8,
    check_invariants: bool = True,
) -> Dict[str, Any]:
    """Replay sequential routing steps through `LfuColdSlotCache` vs equal-VRAM static hot tier."""
    if not steps:
        raise ValueError("steps must be non-empty")
    cal_n = max(1, calibration_steps) if calibration_steps > 0 else max(1, len(steps) // 5)
    cal_slice = steps[: min(cal_n, len(steps))]

    if hot_ids is None:
        ranked_all = _top_experts_from_steps(cal_slice, num_experts, num_hot + num_cache_slots)
        base_hot = ranked_all[:num_hot]
        eq_vram_hot = set(ranked_all[: min(num_experts, num_hot + num_cache_slots)])
    else:
        base_hot = [int(e) for e in hot_ids]
        extra_needed = max(0, num_cache_slots)
        base_set = set(base_hot)
        freq_order = [
            e for e in _top_experts_from_steps(cal_slice, num_experts, num_experts)
            if e not in base_set
        ]
        eq_vram_hot = base_set | set(freq_order[:extra_needed])

    base_hot_set = set(base_hot)
    cache = LfuColdSlotCache(
        num_experts=num_experts,
        resident_hot_ids=base_hot,
        num_cache_slots=num_cache_slots,
        decay=decay,
        promote_min_hits=promote_min_hits,
    )
    runner = HybridOffloadV2Runner(cache=cache)

    total_routes = 0
    static_hot_hits = 0
    eq_vram_hits = 0
    stateless_unique_cold = 0
    eq_vram_unique_cold = 0
    lfu_unique_misses = 0

    mid_step = len(steps) // 2
    h1_cold_req = h1_cold_hits = 0
    h2_cold_req = h2_cold_hits = 0

    for s_idx, step in enumerate(steps):
        flat = [int(e) for tok in step for e in tok]
        total_routes += len(flat)
        cold_flat = []
        eq_cold_uniq: Set[int] = set()
        for e in flat:
            if e in base_hot_set:
                static_hot_hits += 1
            else:
                cold_flat.append(e)
            if e in eq_vram_hot:
                eq_vram_hits += 1
            else:
                eq_cold_uniq.add(e)

        stateless_unique_cold += len(set(cold_flat))
        eq_vram_unique_cold += len(eq_cold_uniq)
        st = runner.simulate_step(cold_flat, max_swaps=max_swaps)
        lfu_unique_misses += int(st["misses"])
        if s_idx < mid_step:
            h1_cold_req += len(cold_flat)
            h1_cold_hits += int(st["hits"])
        else:
            h2_cold_req += len(cold_flat)
            h2_cold_hits += int(st["hits"])

    if check_invariants:
        total_slots = len(base_hot) + num_cache_slots
        slot_owner = [-1] * total_slots
        slot_dma = [False] * total_slots
        ptr_loc = ["host"] * num_experts
        ptr_slot = [cache.host_backing[e] for e in range(num_experts)]
        hbm_mask = [False] * num_experts
        for s, e in enumerate(base_hot):
            slot_owner[s] = e
            ptr_loc[e] = "hbm"
            ptr_slot[e] = s
            hbm_mask[e] = True
        for e, cs in cache.expert_to_cache_slot.items():
            gs = len(base_hot) + cs
            slot_owner[gs] = e
            ptr_loc[e] = "hbm"
            ptr_slot[e] = gs
            hbm_mask[e] = True
        for cs in range(num_cache_slots):
            if cache.cache_slot_dma[cs]:
                gs = len(base_hot) + cs
                slot_dma[gs] = True
                slot_owner[gs] = cache.cache_slot_owner[cs]
        ExpertHotSwapInvariants.verify(
            num_experts, total_slots, slot_owner, slot_dma,
            ptr_loc, ptr_slot, hbm_mask, cache.host_backing,
        )

    lfu_overall_hits = static_hot_hits + cache.cache_hits
    static_hr = static_hot_hits / max(total_routes, 1)
    eq_vram_hr = eq_vram_hits / max(total_routes, 1)
    lfu_overall_hr = lfu_overall_hits / max(total_routes, 1)
    saved_vs_stateless = (
        100.0 * (stateless_unique_cold - lfu_unique_misses) / max(stateless_unique_cold, 1)
    )
    saved_vs_eq_vram = (
        100.0 * (eq_vram_unique_cold - lfu_unique_misses) / max(eq_vram_unique_cold, 1)
    )

    return {
        "num_steps": len(steps),
        "total_routes": total_routes,
        "num_hot": len(base_hot),
        "num_cache_slots": num_cache_slots,
        "static_hot_hit_rate": round(static_hr, 6),
        "equal_vram_static_hit_rate": round(eq_vram_hr, 6),
        "lfu_overall_hit_rate": round(lfu_overall_hr, 6),
        "lfu_vs_equal_vram_delta": round(lfu_overall_hr - eq_vram_hr, 6),
        "lfu_cold_hit_rate": round(cache.hit_rate, 6),
        "first_half_cold_hit_rate": round(h1_cold_hits / max(h1_cold_req, 1), 6),
        "second_half_cold_hit_rate": round(h2_cold_hits / max(h2_cold_req, 1), 6),
        "stateless_unique_cold_copies": stateless_unique_cold,
        "equal_vram_unique_cold_copies": eq_vram_unique_cold,
        "lfu_unique_miss_copies": lfu_unique_misses,
        "lfu_promotes_issued": cache.dma_copies_issued,
        "lfu_patches_committed": cache.patches_committed,
        "pcie_saved_vs_stateless_pct": round(saved_vs_stateless, 2),
        "pcie_saved_vs_equal_vram_pct": round(saved_vs_eq_vram, 2),
        "invariants_verified": check_invariants,
    }


# ---------------------------------------------------------------------------
# Gate 2: Cold-Tail W2A16 & W1.58A16 (5 trits/B) Quantization (`w2-cold-tail`)
# ---------------------------------------------------------------------------

W_SCHEMES_BPW: Dict[str, float] = {
    "W4A16_sym_g128": 4.0 + 16.0 / 128.0,        # 4.125 bpw (Marlin uint4b8 baseline)
    "W2A16_sym_g128": 2.0 + 16.0 / 128.0,        # 2.125 bpw (1.941x vs W4A16)
    "W2A16_sym_g64": 2.0 + 16.0 / 64.0,          # 2.250 bpw (1.833x vs W4A16)
    "W2A16_asym_g128": 2.0 + 32.0 / 128.0,       # 2.250 bpw (scale + zp FP16)
    "W2A16_asym_g64": 2.0 + 32.0 / 64.0,         # 2.500 bpw (scale + zp FP16)
    "W1.58A16_5trit_g128": 1.6 + 16.0 / 128.0,   # 1.725 bpw (5 trits/B = 8/5 bpw, 2.391x vs W4A16)
    "W1.58A16_5trit_g64": 1.6 + 16.0 / 64.0,     # 1.850 bpw (2.230x vs W4A16)
}


def compute_w2_footprint_table(
    cold_fractions: Sequence[float] = (0.65, 0.70, 0.75),
    *,
    qwen38_w4_gib: float = (512 * 48 * 1720320) / (1024 ** 3),  # 39.375 GiB (~39.38 GiB)
    ds41_hidden: int = 5120,
    ds41_inter: int = 2304,
    ds41_experts: int = 384,
    ds41_layers: int = 40,
) -> List[Dict[str, Any]]:
    """Compute exact expert GiB fit (Qwen3.8-Flash-Next) & cold PCIe speedup (DS-V4.1-Flash)."""
    w4_bpw = W_SCHEMES_BPW["W4A16_sym_g128"]
    ds41_params_per_exp = 3 * ds41_hidden * ds41_inter
    ds41_w4_total_gib = (ds41_params_per_exp * w4_bpw / 8.0) * ds41_experts * ds41_layers / (1024 ** 3)
    rows: List[Dict[str, Any]] = []
    for scheme, cold_bpw in W_SCHEMES_BPW.items():
        pcie_speedup = w4_bpw / cold_bpw
        ds41_cold_exp_mib = (ds41_params_per_exp * cold_bpw / 8.0) / (1024 ** 2)
        for cf in cold_fractions:
            hot_f = 1.0 - cf
            eff_ratio = hot_f + cf * (cold_bpw / w4_bpw)
            qw_gib = qwen38_w4_gib * eff_ratio
            ds_gib = ds41_w4_total_gib * eff_ratio
            rows.append({
                "scheme": scheme,
                "cold_fraction": round(cf, 3),
                "cold_bpw": round(cold_bpw, 4),
                "cold_pcie_speedup_vs_w4": round(pcie_speedup, 4),
                "qwen38_w4_gib": round(qwen38_w4_gib, 4),
                "qwen38_mixed_gib": round(qw_gib, 4),
                "qwen38_fits_2x16gb_experts_only": qw_gib < 32.0,
                "ds41_cold_expert_mib": round(ds41_cold_exp_mib, 3),
                "ds41_mixed_total_gib": round(ds_gib, 2),
            })
    return rows


def pack_w2_codes_u8(codes: Sequence[int]) -> bytes:
    """Pack 2-bit unsigned codes `[0..3]` (4 codes per byte, LSB first)."""
    out = bytearray((len(codes) + 3) // 4)
    for idx, c in enumerate(codes):
        ci = int(c)
        if not (0 <= ci <= 3):
            raise ValueError(f"2-bit code out of range [0, 3]: {ci}")
        out[idx >> 2] |= ci << (2 * (idx & 3))
    return bytes(out)


def unpack_w2_codes_u8(packed: bytes, count: int) -> List[int]:
    """Unpack `count` 2-bit unsigned codes `[0..3]` from `pack_w2_codes_u8` output."""
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if len(packed) < (count + 3) // 4:
        raise ValueError("Packed W2 buffer shorter than expected")
    return [(packed[i >> 2] >> (2 * (i & 3))) & 0x3 for i in range(count)]


def pack_ternary_5trits_per_byte(trits: Sequence[int]) -> bytes:
    """Pack ternary weights `{-1, 0, +1}` into base-3 bytes (`3^5 = 243 <= 256`, 1.60 bpw)."""
    out = bytearray((len(trits) + 4) // 5)
    powers = (1, 3, 9, 27, 81)
    for b_idx in range(len(out)):
        base = b_idx * 5
        acc = 0
        for j in range(5):
            k = base + j
            t = int(trits[k]) if k < len(trits) else 0
            if t not in (-1, 0, 1):
                raise ValueError(f"Ternary weight must be in {{-1, 0, 1}}, got {t}")
            acc += (t + 1) * powers[j]
        out[b_idx] = acc
    return bytes(out)


def unpack_ternary_5trits_per_byte(packed: bytes, count: int) -> List[int]:
    """Unpack `count` ternary weights `{-1, 0, +1}` from 5-trits/byte base-3 encoding."""
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if len(packed) < (count + 4) // 5:
        raise ValueError("Packed ternary buffer shorter than expected")
    res = [0] * count
    for b_idx in range((count + 4) // 5):
        v = packed[b_idx]
        if v >= 243:
            raise ValueError(f"Invalid base-3 packed byte {v} >= 243 at index {b_idx}")
        base = b_idx * 5
        for j in range(5):
            k = base + j
            d = v % 3
            v //= 3
            if k < count:
                res[k] = d - 1
    return res


def compute_error_metrics(ref: Sequence[float], approx: Sequence[float]) -> Dict[str, float]:
    """Compute MSE, SQNR (dB), and max absolute error (NumPy fast path + stdlib fallback)."""
    if np is not None and isinstance(ref, np.ndarray):
        r = ref.astype(np.float64, copy=False).reshape(-1)
        a = np.asarray(approx, dtype=np.float64).reshape(-1)
        diff = r - a
        sig_p = float(np.mean(r * r))
        err_p = float(np.mean(diff * diff))
        max_e = float(np.max(np.abs(diff))) if diff.size else 0.0
    else:
        n = len(ref)
        if n == 0:
            return {"mse": 0.0, "sqnr_db": float("inf"), "max_abs_err": 0.0}
        sig_s = 0.0
        err_s = 0.0
        max_e = 0.0
        for rv, av in zip(ref, approx):
            rf = float(rv)
            df = rf - float(av)
            sig_s += rf * rf
            err_s += df * df
            ad = abs(df)
            if ad > max_e:
                max_e = ad
        sig_p = sig_s / n
        err_p = err_s / n
    if err_p <= 0.0:
        sqnr = float("inf") if sig_p > 0.0 else 0.0
    else:
        sqnr = 10.0 * math.log10(max(sig_p, 1e-30) / err_p)
    return {"mse": err_p, "sqnr_db": sqnr, "max_abs_err": max_e}


def _round_fp16_scalar(v: float) -> float:
    if not math.isfinite(v):
        return v
    try:
        return float(struct.unpack("<e", struct.pack("<e", v))[0])
    except OverflowError:
        return math.copysign(FP16_MAX_FINITE, v)


def quant_dequant_weight_flat(
    vals: Any,
    scheme: str,
    *,
    mse_grid: bool = True,
) -> Tuple[Any, Dict[str, float]]:
    """Offline quantize + dequantize weights for a scheme in `W_SCHEMES_BPW`."""
    if scheme not in W_SCHEMES_BPW:
        raise ValueError(f"Unknown scheme={scheme!r}; expected one of {tuple(W_SCHEMES_BPW)}")
    gs = 64 if scheme.endswith("_g64") else 128

    if np is not None and isinstance(vals, np.ndarray):
        orig_shape = vals.shape
        x = vals.astype(np.float32, copy=False).reshape(-1)
        n = int(x.size)
        pad = (gs - (n % gs)) % gs
        xp = np.pad(x, (0, pad)) if pad else x
        xg = xp.reshape(-1, gs)

        if scheme.startswith("W4A16_sym"):
            max_a = np.max(np.abs(xg), axis=1, keepdims=True)
            s = np.where(max_a > 0.0, max_a / 7.0, 1.0).astype(np.float16).astype(np.float32)
            s_safe = np.where(s > 0.0, s, 1.0)
            q = np.clip(np.rint(xg / s_safe), -8.0, 7.0)
            dq = q * s_safe
        elif scheme.startswith("W2A16_sym"):
            # Centered 2-bit levels {-1.5, -0.5, +0.5, +1.5} * s (q in {0,1,2,3}, val = (q - 1.5)*s)
            max_a = np.max(np.abs(xg), axis=1, keepdims=True)
            alphas = (0.60, 0.72, 0.84, 0.92, 1.0) if mse_grid else (1.0,)
            best_dq = np.zeros_like(xg)
            best_err = np.full((xg.shape[0], 1), np.inf, dtype=np.float32)
            for al in alphas:
                s = np.where(max_a > 0.0, (max_a * al) / 1.5, 1.0).astype(np.float16).astype(np.float32)
                s_safe = np.where(s > 0.0, s, 1.0)
                q = np.clip(np.rint(xg / s_safe + 1.5), 0.0, 3.0)
                cand = (q - 1.5) * s_safe
                err = np.sum((xg - cand) ** 2, axis=1, keepdims=True)
                better = err < best_err
                best_dq = np.where(better, cand, best_dq)
                best_err = np.where(better, err, best_err)
            dq = best_dq
        elif scheme.startswith("W2A16_asym"):
            lo = np.min(xg, axis=1, keepdims=True)
            hi = np.max(xg, axis=1, keepdims=True)
            span = hi - lo
            s = np.where(span > 0.0, span / 3.0, 1.0).astype(np.float16).astype(np.float32)
            z = lo.astype(np.float16).astype(np.float32)
            s_safe = np.where(s > 0.0, s, 1.0)
            q = np.clip(np.rint((xg - z) / s_safe), 0.0, 3.0)
            dq = q * s_safe + z
        else:  # W1.58A16_5trit
            abs_mean = np.mean(np.abs(xg), axis=1, keepdims=True)
            thresh_mults = (0.55, 0.70, 0.85, 1.0) if mse_grid else (0.70,)
            best_dq = np.zeros_like(xg)
            best_err = np.full((xg.shape[0], 1), np.inf, dtype=np.float32)
            for tm in thresh_mults:
                th = abs_mean * tm
                q = np.where(xg > th, 1.0, np.where(xg < -th, -1.0, 0.0)).astype(np.float32)
                denom = np.sum(q * q, axis=1, keepdims=True)
                numer = np.sum(q * xg, axis=1, keepdims=True)
                s = np.where(denom > 0.0, numer / np.maximum(denom, 1.0), 0.0).astype(np.float16).astype(np.float32)
                cand = q * s
                err = np.sum((xg - cand) ** 2, axis=1, keepdims=True)
                better = err < best_err
                best_dq = np.where(better, cand, best_dq)
                best_err = np.where(better, err, best_err)
            dq = best_dq

        out = dq.reshape(-1)[:n].reshape(orig_shape)
        return out, compute_error_metrics(vals, out)

    # Pure-Python stdlib fallback
    seq = [float(v) for v in vals]
    n = len(seq)
    dq_list = [0.0] * n
    for start in range(0, n, gs):
        end = min(n, start + gs)
        grp = seq[start:end]
        if scheme.startswith("W4A16_sym"):
            ma = max((abs(v) for v in grp), default=0.0)
            s = _round_fp16_scalar(ma / 7.0 if ma > 0.0 else 1.0) or 1.0
            for j, v in enumerate(grp):
                q = max(-8, min(7, int(round(v / s))))
                dq_list[start + j] = q * s
        elif scheme.startswith("W2A16_sym"):
            ma = max((abs(v) for v in grp), default=0.0)
            alphas = (0.60, 0.72, 0.84, 0.92, 1.0) if mse_grid else (1.0,)
            best_cand: List[float] = []
            best_err = float("inf")
            for al in alphas:
                s = _round_fp16_scalar((ma * al) / 1.5 if ma > 0.0 else 1.0) or 1.0
                cand = [(max(0, min(3, int(round(v / s + 1.5)))) - 1.5) * s for v in grp]
                err = sum((v - c) ** 2 for v, c in zip(grp, cand))
                if err < best_err:
                    best_err = err
                    best_cand = cand
            dq_list[start:end] = best_cand
        elif scheme.startswith("W2A16_asym"):
            lo = min(grp)
            hi = max(grp)
            span = hi - lo
            s = _round_fp16_scalar(span / 3.0 if span > 0.0 else 1.0) or 1.0
            z = _round_fp16_scalar(lo)
            for j, v in enumerate(grp):
                q = max(0, min(3, int(round((v - z) / s))))
                dq_list[start + j] = q * s + z
        else:  # W1.58A16_5trit
            am = sum(abs(v) for v in grp) / max(len(grp), 1)
            mults = (0.55, 0.70, 0.85, 1.0) if mse_grid else (0.70,)
            best_cand = []
            best_err = float("inf")
            for tm in mults:
                th = am * tm
                qs = [1 if v > th else (-1 if v < -th else 0) for v in grp]
                denom = sum(q * q for q in qs)
                s = _round_fp16_scalar(sum(q * v for q, v in zip(qs, grp)) / denom) if denom > 0 else 0.0
                cand = [q * s for q in qs]
                err = sum((v - c) ** 2 for v, c in zip(grp, cand))
                if err < best_err:
                    best_err = err
                    best_cand = cand
            dq_list[start:end] = best_cand

    return dq_list, compute_error_metrics(seq, dq_list)


def _softmax_1d_py(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(float(v) - m) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def compute_kl_divergence(logits_ref: Sequence[float], logits_q: Sequence[float]) -> float:
    """Compute discrete KL(softmax(logits_ref) || softmax(logits_q)) in nats."""
    p = _softmax_1d_py(logits_ref)
    q = _softmax_1d_py(logits_q)
    kl = 0.0
    for pv, qv in zip(p, q):
        if pv > 0.0:
            kl += pv * math.log(pv / max(qv, 1e-30))
    return max(0.0, kl)


def compute_ppl_delta_pct(nll_ref: float, nll_q: float) -> float:
    """Compute relative perplexity change `100 * (exp(nll_q - nll_ref) - 1)`."""
    return 100.0 * (math.exp(float(nll_q) - float(nll_ref)) - 1.0)


# ---------------------------------------------------------------------------
# Gate 3: KV Quantization (`Q8_0_64` & `FP4-NoPE g=32` +/- V-centering `mu`)
# ---------------------------------------------------------------------------


def compute_kv_bit_budget_table(seq_len: int = 2048, head_dim: int = 128) -> List[Dict[str, Any]]:
    """Return exact bits/elem, byte reduction %, and effective PCIe KV speedup vs FP16."""
    _ = head_dim  # Per-channel mu amortizes solely across sequence length S!
    mu_fp16_bpe = 16.0 / max(seq_len, 1)
    specs = [
        ("FP16_raw", 16.0, 0.0),
        ("Q8_0_64_fp32scale", 8.0 + 32.0 / 64.0, 0.0),          # 8.50 bpe -> -46.875%, 1.882x
        ("Q8_0_64_fp16scale", 8.0 + 16.0 / 64.0, 0.0),          # 8.25 bpe -> -48.438%, 1.939x
        ("FP4_NoPE_g32_fp32scale", 4.0 + 32.0 / 32.0, 0.0),     # 5.00 bpe -> -68.750%, 3.200x
        ("FP4_NoPE_g32_fp32scale_vcenter", 4.0 + 32.0 / 32.0, mu_fp16_bpe),
        ("FP4_NoPE_g32_fp16scale", 4.0 + 16.0 / 32.0, 0.0),     # 4.50 bpe -> -71.875%, 3.556x
        ("FP4_NoPE_g32_fp16scale_vcenter", 4.0 + 16.0 / 32.0, mu_fp16_bpe),
    ]
    rows = []
    for name, base_bpe, mu_bpe in specs:
        tot_bpe = base_bpe + mu_bpe
        red_pct = 100.0 * (1.0 - tot_bpe / 16.0)
        speedup = 16.0 / tot_bpe
        rows.append({
            "format": name,
            "base_bpe": round(base_bpe, 4),
            "mu_amortized_bpe": round(mu_bpe, 6),
            "total_bpe": round(tot_bpe, 6),
            "byte_reduction_pct": round(red_pct, 3),
            "effective_pcie_speedup": round(speedup, 4),
        })
    return rows


def _nearest_fp4_e2m1(val: float) -> float:
    best = 0.0
    best_d = abs(val)
    for lv in FP4_E2M1_LEVELS:
        d = abs(val - lv)
        if d < best_d:
            best_d = d
            best = lv
    return best


def quant_dequant_kv_2d(
    mat: Sequence[Sequence[float]],
    *,
    fmt: str,
    group_size: int,
    center_per_channel: bool = False,
) -> Tuple[Any, Dict[str, float]]:
    """Quantize+dequantize 2D `[S, D]` KV tensor with optional exact per-channel `mu` centering."""
    if np is not None and isinstance(mat, np.ndarray):
        x = mat.astype(np.float64, copy=False)
        mu = np.mean(x, axis=0, keepdims=True) if center_per_channel else np.zeros((1, x.shape[1]), dtype=np.float64)
        res = x - mu
        s_len, d_dim = res.shape
        pad = (group_size - (d_dim % group_size)) % group_size
        rp = np.pad(res, ((0, 0), (0, pad))) if pad else res
        rg = rp.reshape(s_len, -1, group_size)
        max_a = np.max(np.abs(rg), axis=2, keepdims=True)
        if fmt == "q8_0":
            scale = np.where(max_a > 0.0, max_a / 127.0, 1.0)
            q = np.clip(np.rint(rg / scale), -127.0, 127.0)
            dq_g = q * scale
        elif fmt == "fp4_e2m1":
            levels = np.asarray(FP4_E2M1_LEVELS, dtype=np.float64)
            scale = np.where(max_a > 0.0, max_a / FP4_E2M1_MAX, 1.0)
            norm = rg / scale
            idx = np.argmin(np.abs(norm[:, :, :, None] - levels[None, None, None, :]), axis=3)
            dq_g = levels[idx] * scale
        else:
            raise ValueError(f"Unsupported KV format {fmt!r}")
        dq = dq_g.reshape(s_len, d_dim + pad)[:, :d_dim] + mu
        return dq, compute_error_metrics(x, dq)

    # Pure-Python stdlib path: list[list[float]] [S, D]
    rows = [[float(v) for v in r] for r in mat]
    s_len = len(rows)
    d_dim = len(rows[0]) if s_len else 0
    if center_per_channel and s_len > 0:
        mu_vec = [sum(rows[t][c] for t in range(s_len)) / s_len for c in range(d_dim)]
    else:
        mu_vec = [0.0] * d_dim

    dq_rows: List[List[float]] = []
    flat_ref: List[float] = []
    flat_dq: List[float] = []
    for t in range(s_len):
        res_row = [rows[t][c] - mu_vec[c] for c in range(d_dim)]
        out_row = [0.0] * d_dim
        for cs in range(0, d_dim, group_size):
            ce = min(d_dim, cs + group_size)
            ma = max((abs(res_row[c]) for c in range(cs, ce)), default=0.0)
            if fmt == "q8_0":
                sc = (ma / 127.0) if ma > 0.0 else 1.0
                for c in range(cs, ce):
                    q = max(-127, min(127, int(round(res_row[c] / sc))))
                    out_row[c] = q * sc + mu_vec[c]
            elif fmt == "fp4_e2m1":
                sc = (ma / FP4_E2M1_MAX) if ma > 0.0 else 1.0
                for c in range(cs, ce):
                    out_row[c] = _nearest_fp4_e2m1(res_row[c] / sc) * sc + mu_vec[c]
            else:
                raise ValueError(f"Unsupported KV format {fmt!r}")
        dq_rows.append(out_row)
        flat_ref.extend(rows[t])
        flat_dq.extend(out_row)
    return dq_rows, compute_error_metrics(flat_ref, flat_dq)


def _attention_2d(Q: Any, K: Any, V: Any) -> Any:
    """Compute exact single-head scaled dot-product attention `softmax(Q K^T / sqrt(d)) @ V`."""
    if np is not None and isinstance(Q, np.ndarray):
        qf = Q.astype(np.float64, copy=False)
        kf = K.astype(np.float64, copy=False)
        vf = V.astype(np.float64, copy=False)
        inv_sqrt_d = 1.0 / math.sqrt(max(qf.shape[1], 1))
        scores = (qf @ kf.T) * inv_sqrt_d
        scores -= np.max(scores, axis=1, keepdims=True)
        exps = np.exp(scores)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        return probs @ vf

    nq = len(Q)
    nk = len(K)
    dk = len(Q[0])
    dv = len(V[0])
    inv_sqrt_d = 1.0 / math.sqrt(max(dk, 1))
    out: List[List[float]] = []
    for i in range(nq):
        qi = Q[i]
        scores = [sum(qi[c] * K[j][c] for c in range(dk)) * inv_sqrt_d for j in range(nk)]
        p = _softmax_1d_py(scores)
        out.append([sum(p[j] * V[j][c] for j in range(nk)) for c in range(dv)])
    return out


def _attn_similarity(ref_o: Any, q_o: Any) -> Dict[str, float]:
    if np is not None and isinstance(ref_o, np.ndarray):
        r = ref_o.astype(np.float64, copy=False)
        a = q_o.astype(np.float64, copy=False)
        dots = np.sum(r * a, axis=1)
        rn = np.linalg.norm(r, axis=1)
        an = np.linalg.norm(a, axis=1)
        cos = float(np.mean(dots / np.maximum(rn * an, 1e-30)))
        top1_agree = float(np.mean(np.argmax(r, axis=1) == np.argmax(a, axis=1)))
        max_err = float(np.max(np.abs(r - a)))
        return {"attn_cosine": cos, "top1_agreement": top1_agree, "attn_max_abs_err": max_err}

    cos_sum = 0.0
    agree = 0
    max_e = 0.0
    for rr, ar in zip(ref_o, q_o):
        dot = sum(x * y for x, y in zip(rr, ar))
        rn = math.sqrt(sum(x * x for x in rr))
        an = math.sqrt(sum(y * y for y in ar))
        cos_sum += dot / max(rn * an, 1e-30)
        r_top = max(range(len(rr)), key=lambda i: rr[i])
        a_top = max(range(len(ar)), key=lambda i: ar[i])
        if r_top == a_top:
            agree += 1
        for x, y in zip(rr, ar):
            d = abs(x - y)
            if d > max_e:
                max_e = d
    n = max(len(ref_o), 1)
    return {"attn_cosine": cos_sum / n, "top1_agreement": agree / n, "attn_max_abs_err": max_e}


def verify_v_centering_softmax_invariance(Q: Any, K: Any, V: Any) -> float:
    """Return `max |P(V - mu) + mu - P V|` (proves exact softmax shift invariance)."""
    o_direct = _attention_2d(Q, K, V)
    if np is not None and isinstance(V, np.ndarray):
        mu = np.mean(V.astype(np.float64), axis=0, keepdims=True)
        o_cent = _attention_2d(Q, K, V.astype(np.float64) - mu) + mu
        return float(np.max(np.abs(o_direct - o_cent)))
    s_len = len(V)
    dv = len(V[0])
    mu_v = [sum(V[t][c] for t in range(s_len)) / s_len for c in range(dv)]
    v_res = [[V[t][c] - mu_v[c] for c in range(dv)] for t in range(s_len)]
    o_cent = _attention_2d(Q, K, v_res)
    max_e = 0.0
    for i in range(len(o_direct)):
        for c in range(dv):
            d = abs(o_direct[i][c] - (o_cent[i][c] + mu_v[c]))
            if d > max_e:
                max_e = d
    return max_e


def evaluate_kv_vcenter_gate(
    Q: Any,
    K: Any,
    V: Any,
    *,
    group_size_q8: int = 64,
    group_size_fp4: int = 32,
) -> Dict[str, Any]:
    """Evaluate Q8_0_64 & FP4-E2M1 g=32 with and without exact per-channel `mu` centering."""
    inv_err = verify_v_centering_softmax_invariance(Q, K, V)
    o_ref = _attention_2d(Q, K, V)
    s_len = int(V.shape[0]) if (np is not None and isinstance(V, np.ndarray)) else len(V)
    d_dim = int(V.shape[1]) if (np is not None and isinstance(V, np.ndarray)) else len(V[0])

    results: Dict[str, Any] = {
        "seq_len": s_len,
        "head_dim": d_dim,
        "v_center_softmax_invariance_max_err": inv_err,
        "bit_budgets": compute_kv_bit_budget_table(seq_len=s_len, head_dim=d_dim),
        "configs": {},
    }

    configs = [
        ("q8_0_g64_raw", "q8_0", group_size_q8, False, False, 8.5),
        ("fp4_e2m1_g32_raw", "fp4_e2m1", group_size_fp4, False, False, 5.0),
        ("fp4_e2m1_g32_vcenter", "fp4_e2m1", group_size_fp4, False, True, 5.0 + 16.0 / max(s_len, 1)),
        ("fp4_e2m1_g32_kvcenter_nope", "fp4_e2m1", group_size_fp4, True, True, 5.0 + 32.0 / max(s_len, 1)),
    ]
    for label, fmt, gs, ck, cv, bpe in configs:
        kq, km = quant_dequant_kv_2d(K, fmt=fmt, group_size=gs, center_per_channel=ck)
        vq, vm = quant_dequant_kv_2d(V, fmt=fmt, group_size=gs, center_per_channel=cv)
        oq = _attention_2d(Q, kq, vq)
        sim = _attn_similarity(o_ref, oq)
        results["configs"][label] = {
            "bpe_fp32scale": round(bpe, 5),
            "byte_reduction_pct": round(100.0 * (1.0 - bpe / 16.0), 3),
            "pcie_speedup": round(16.0 / bpe, 4),
            "k_sqnr_db": round(km["sqnr_db"], 3),
            "k_mse": km["mse"],
            "v_sqnr_db": round(vm["sqnr_db"], 3),
            "v_mse": vm["mse"],
            "attn_cosine": round(sim["attn_cosine"], 6),
            "top1_agreement": round(sim["top1_agreement"], 4),
            "attn_max_abs_err": sim["attn_max_abs_err"],
        }

    raw_v = results["configs"]["fp4_e2m1_g32_raw"]["v_sqnr_db"]
    vc_v = results["configs"]["fp4_e2m1_g32_vcenter"]["v_sqnr_db"]
    results["fp4_vcenter_sqnr_gain_db"] = round(vc_v - raw_v, 3)
    vc_cfg = results["configs"]["fp4_e2m1_g32_vcenter"]
    results["go_fp4_vcenter"] = (
        vc_cfg["attn_cosine"] >= 0.995
        and vc_cfg["v_sqnr_db"] >= 14.0
        and vc_cfg["byte_reduction_pct"] >= 60.0
    )
    q8_cfg = results["configs"]["q8_0_g64_raw"]
    results["go_q8_0"] = (
        q8_cfg["attn_cosine"] >= 0.999
        and q8_cfg["v_sqnr_db"] >= 35.0
        and q8_cfg["byte_reduction_pct"] >= 45.0
    )
    return results


# ---------------------------------------------------------------------------
# Gate 4: Speculative Decoding Expert-Union Coupon Collector (`spec-ev-tau`)
# ---------------------------------------------------------------------------


def coupon_collector_analytical_union(
    cold_inclusion_probs: Sequence[float],
    max_b: int = 16,
) -> List[float]:
    """Exact i.i.d. union ratio `E[|U_{j<=B} E_cold(j)|] / E[|E_cold(1)|]` for B=1..max_b."""
    probs = [max(0.0, min(1.0, float(p))) for p in cold_inclusion_probs]
    e1 = sum(probs)
    if e1 <= 0.0:
        return [1.0] * max_b
    ratios: List[float] = []
    for b in range(1, max_b + 1):
        eb = sum(1.0 - ((1.0 - p) ** b) for p in probs)
        ratios.append(eb / e1)
    return ratios


def expected_accepted_tokens(alpha: float, draft_len: int) -> float:
    """Expected tokens accepted per verify step with draft length `B` (incl. bonus token)."""
    if draft_len <= 0:
        return 1.0
    a = max(0.0, min(1.0, float(alpha)))
    if abs(1.0 - a) < 1e-9:
        return float(draft_len + 1)
    return (1.0 - (a ** (draft_len + 1))) / (1.0 - a)


def solve_breakeven_tau(
    union_ratio_b: float,
    draft_len: int,
    *,
    draft_cost_ratio: float = 0.05,
    fixed_cost_frac: float = 0.15,
) -> Optional[float]:
    """Solve minimum geometric acceptance rate `tau(B)` where spec-decode beats AR decode.

    AR baseline produces 1 token at normalized cost `1.0 = fixed_cost_frac + (1 - fixed_cost_frac)`.
    Verifying `B` draft tokens (+ 1 root token -> `B + 1` tokens in batch) costs:
        `C(B) = B * draft_cost_ratio + fixed_cost_frac + (1 - fixed_cost_frac) * union_ratio_b`.
    Break-even solves `E_acc(tau, B) == C(B)`. Returns `None` if `C(B) > B + 1`.
    """
    cost_b = draft_len * draft_cost_ratio + fixed_cost_frac + (1.0 - fixed_cost_frac) * union_ratio_b
    if cost_b <= 1.0:
        return 0.0
    if cost_b > draft_len + 1.0:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if expected_accepted_tokens(mid, draft_len) < cost_b:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def empirical_cold_union_curve(
    token_cold_sets: Sequence[Set[int]],
    *,
    max_b: int = 16,
    draft_cost_ratio: float = 0.05,
    fixed_cost_frac: float = 0.15,
) -> List[Dict[str, Any]]:
    """Compute empirical union ratio `u(B)` and break-even `tau(B)` across B in 1..max_b."""
    n = len(token_cold_sets)
    if n == 0:
        raise ValueError("token_cold_sets must be non-empty")
    e1 = sum(len(s) for s in token_cold_sets) / n
    rows: List[Dict[str, Any]] = []
    for b in range(1, min(max_b, n) + 1):
        blocks = n // b
        tot_u = 0
        for blk in range(blocks):
            u: Set[int] = set()
            base = blk * b
            for j in range(b):
                u |= token_cold_sets[base + j]
            tot_u += len(u)
        mean_u = tot_u / max(blocks, 1)
        ratio = (mean_u / e1) if e1 > 0.0 else 1.0
        # Verify batch has `b` total tokens (root + b-1 drafts -> draft_len = b - 1) for b>=2,
        # and also report `draft_len = b` (b drafts + 1 root token verified).
        tau_b = solve_breakeven_tau(
            ratio,
            draft_len=b,
            draft_cost_ratio=draft_cost_ratio,
            fixed_cost_frac=fixed_cost_frac,
        )
        rows.append({
            "B": b,
            "num_blocks": blocks,
            "mean_unique_cold": round(mean_u, 4),
            "union_ratio_uB": round(ratio, 4),
            "breakeven_tau": round(tau_b, 4) if tau_b is not None else None,
        })
    return rows


def simulate_dynamic_ev_tau(
    token_cold_sets: Sequence[Set[int]],
    *,
    accept_prob: float = 0.75,
    max_b: int = 16,
    draft_cost_ratio: float = 0.05,
    fixed_cost_frac: float = 0.15,
) -> Dict[str, Any]:
    """Compare fixed-B speculation vs dynamic expert-union-aware EV-tau stopping rule."""
    n = len(token_cold_sets)
    e1 = max(sum(len(s) for s in token_cold_sets) / max(n, 1), 1e-9)

    def _cost(union_sz: int, b_draft: int) -> float:
        return b_draft * draft_cost_ratio + fixed_cost_frac + (1.0 - fixed_cost_frac) * (union_sz / e1)

    # Dynamic EV-tau: greedily extend draft step b while marginal expected tokens/cost rises!
    idx = 0
    dyn_tok = 0.0
    dyn_cost = 0.0
    chosen_bs: List[int] = []
    while idx < n:
        cur_u: Set[int] = set(token_cold_sets[idx])
        best_b = 0
        best_rate = 1.0 / max(_cost(len(cur_u), 0), 1e-9)
        for b in range(1, min(max_b, n - idx - 1) + 1):
            cur_u = cur_u | token_cold_sets[idx + b]
            rate = expected_accepted_tokens(accept_prob, b) / max(_cost(len(cur_u), b), 1e-9)
            if rate > best_rate:
                best_rate = rate
                best_b = b
            else:
                break
        final_u: Set[int] = set()
        for j in range(best_b + 1):
            final_u |= token_cold_sets[idx + j]
        dyn_tok += expected_accepted_tokens(accept_prob, best_b)
        dyn_cost += _cost(len(final_u), best_b)
        chosen_bs.append(best_b)
        idx += best_b + 1

    # Compare against fixed B in 0..max_b
    best_fixed_b = 0
    best_fixed_speedup = 1.0
    for b in range(0, min(max_b, max(0, n - 1)) + 1):
        stride = b + 1
        blocks = n // stride
        if blocks == 0:
            continue
        tot_c = 0.0
        for blk in range(blocks):
            u: Set[int] = set()
            base = blk * stride
            for j in range(stride):
                u |= token_cold_sets[base + j]
            tot_c += _cost(len(u), b)
        sp = (blocks * expected_accepted_tokens(accept_prob, b)) / max(tot_c, 1e-9)
        if sp > best_fixed_speedup:
            best_fixed_speedup = sp
            best_fixed_b = b

    dyn_speedup = dyn_tok / max(dyn_cost, 1e-9)
    return {
        "accept_prob": accept_prob,
        "best_fixed_B": best_fixed_b,
        "best_fixed_speedup": round(best_fixed_speedup, 4),
        "dynamic_ev_tau_speedup": round(dyn_speedup, 4),
        "dynamic_mean_B": round(sum(chosen_bs) / max(len(chosen_bs), 1), 3),
        "dynamic_gain_over_fixed_pct": round(
            100.0 * (dyn_speedup - best_fixed_speedup) / max(best_fixed_speedup, 1e-9), 2
        ),
    }


# ---------------------------------------------------------------------------
# Gate 5: Prefill `hmma.884` FP16-Accumulator Safety & cuBLAS Ceiling
# ---------------------------------------------------------------------------


def check_fp16_accum_safety(
    x: Any,
    w: Any,
    *,
    fp16_max: float = FP16_MAX_FINITE,
    tile_k: int = 16,
) -> Dict[str, Any]:
    """Track `max |partial_dot|` across K-tiles to gate FP16-accumulator safety (`<< 65,504`).

    Inputs: `x` `[M, K]`, `w` `[N, K]` (computes `x @ w^T`).
    """
    if np is not None and isinstance(x, np.ndarray):
        xf = np.asarray(x, dtype=np.float32)
        wf = np.asarray(w, dtype=np.float32)
        m, k = xf.shape
        n = wf.shape[0]
        acc_f32 = np.zeros((m, n), dtype=np.float32)
        acc_f16 = np.zeros((m, n), dtype=np.float16)
        max_partial = 0.0
        overflow = False
        for k0 in range(0, k, tile_k):
            k1 = min(k, k0 + tile_k)
            delta = xf[:, k0:k1] @ wf[:, k0:k1].T
            acc_f32 += delta
            cur_max = float(np.max(np.abs(acc_f32))) if acc_f32.size else 0.0
            if cur_max > max_partial:
                max_partial = cur_max
            with np.errstate(over="ignore", invalid="ignore"):
                acc_f16 = (acc_f16.astype(np.float32) + delta.astype(np.float16).astype(np.float32)).astype(np.float16)
            if not bool(np.all(np.isfinite(acc_f16))):
                overflow = True
        final_max = float(np.max(np.abs(acc_f32))) if acc_f32.size else 0.0
        if overflow:
            max_err = float("inf")
            rel_err = float("inf")
        else:
            diff = np.abs(acc_f32 - acc_f16.astype(np.float32))
            max_err = float(np.max(diff)) if diff.size else 0.0
            denom = float(np.linalg.norm(acc_f32))
            rel_err = float(np.linalg.norm(diff) / max(denom, 1e-12))
    else:
        x_rows = [[float(v) for v in r] for r in x]
        w_rows = [[float(v) for v in r] for r in w]
        m = len(x_rows)
        k = len(x_rows[0]) if m else 0
        n = len(w_rows)
        acc32 = [[0.0] * n for _ in range(m)]
        acc16 = [[0.0] * n for _ in range(m)]
        max_partial = 0.0
        overflow = False
        for k0 in range(0, k, tile_k):
            k1 = min(k, k0 + tile_k)
            for i in range(m):
                for j in range(n):
                    d = sum(x_rows[i][t] * w_rows[j][t] for t in range(k0, k1))
                    acc32[i][j] += d
                    if abs(acc32[i][j]) > max_partial:
                        max_partial = abs(acc32[i][j])
                    if not overflow:
                        nxt = acc16[i][j] + d
                        if abs(nxt) > fp16_max or not math.isfinite(nxt):
                            overflow = True
                        else:
                            acc16[i][j] = _round_fp16_scalar(nxt)
        final_max = max((abs(v) for row in acc32 for v in row), default=0.0)
        if overflow:
            max_err = float("inf")
            rel_err = float("inf")
        else:
            sq_d = 0.0
            sq_r = 0.0
            max_err = 0.0
            for i in range(m):
                for j in range(n):
                    e = abs(acc32[i][j] - acc16[i][j])
                    if e > max_err:
                        max_err = e
                    sq_d += e * e
                    sq_r += acc32[i][j] ** 2
            rel_err = math.sqrt(sq_d) / max(math.sqrt(sq_r), 1e-12)

    headroom = fp16_max / max(max_partial, 1e-12)
    safe = (not overflow) and (max_partial < 0.5 * fp16_max) and (rel_err < 1e-2)
    return {
        "max_abs_partial_dot": round(max_partial, 4),
        "max_abs_final_dot": round(final_max, 4),
        "fp16_max_finite": fp16_max,
        "headroom_factor": round(headroom, 3),
        "overflow_detected": overflow,
        "fp16_accum_max_abs_err": max_err if math.isfinite(max_err) else "inf",
        "fp16_accum_rel_err": rel_err if math.isfinite(rel_err) else "inf",
        "fp16_accum_safe": safe,
    }


# ---------------------------------------------------------------------------
# Gate 6: Cold Crossover Helper (`cold-crossover`)
# ---------------------------------------------------------------------------


def find_cpu_crossover_tokens(rows: Sequence[Dict[str, float]]) -> int:
    """Return the largest token count `T` where `cpu_ms <= gpu_ms` (or 0 if GPU always wins)."""
    best_t = 0
    for row in sorted(rows, key=lambda r: int(r["T"])):
        if float(row["cpu_ms"]) <= float(row["gpu_ms"]):
            best_t = int(row["T"])
        else:
            break
    return best_t


# ---------------------------------------------------------------------------
# CLI Subcommand Handlers
# ---------------------------------------------------------------------------


def _emit_result(payload: Dict[str, Any], json_out: Optional[str]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=False)
    print(text)
    if json_out:
        out_p = Path(json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n", encoding="utf-8")


def _cmd_lfu_trace(args: argparse.Namespace) -> int:
    if not args.trace:
        raise SystemExit(
            "ERROR: lfu-trace requires a real sequential routing trace via --trace <path> "
            "(supports .npy/.npz/.pt/.json/.jsonl/.bin). Run `self-test` for synthetic unit checks."
        )
    trace_a = load_routing_trace(args.trace, top_k=args.top_k)
    trace_b = load_routing_trace(args.trace_b, top_k=args.top_k) if args.trace_b else None
    regimes = ("stationary", "domain_shift", "interleaved") if args.regime == "all" else (args.regime,)

    report: Dict[str, Any] = {
        "gate": "lfu-trace",
        "trace_a_tokens": len(trace_a),
        "trace_b_tokens": len(trace_b) if trace_b is not None else 0,
        "params": {
            "num_experts": args.num_experts,
            "num_hot": args.num_hot,
            "num_cache_slots": args.num_cache_slots,
            "tokens_per_step": args.tokens_per_step,
            "decay": args.decay,
            "promote_min_hits": args.promote_min_hits,
            "max_swaps": args.max_swaps,
        },
        "regimes": {},
    }
    for reg in regimes:
        steps = build_regime_steps(trace_a, trace_b, regime=reg, tokens_per_step=args.tokens_per_step)
        report["regimes"][reg] = replay_lfu_vs_static(
            steps,
            num_experts=args.num_experts,
            num_hot=args.num_hot,
            num_cache_slots=args.num_cache_slots,
            calibration_steps=args.calibration_steps,
            decay=args.decay,
            promote_min_hits=args.promote_min_hits,
            max_swaps=args.max_swaps,
        )

    # Pre-registered Go/No-Go: net hit-rate gain >= +2% over equal-VRAM static on shift/stationary
    # without >5% regression on interleaved multi-domain batches.
    best_delta = max(r["lfu_vs_equal_vram_delta"] for r in report["regimes"].values())
    inter_delta = report["regimes"].get("interleaved", {}).get("lfu_vs_equal_vram_delta", 0.0)
    report["verdict"] = "GO" if (best_delta >= 0.02 and inter_delta >= -0.05) else "NO-GO"
    _emit_result(report, args.json_out)
    return 0


def _load_array_file(path: str, key: Optional[str] = None):
    if np is None:
        raise ImportError("numpy is required to load real tensor files")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Tensor file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".npy":
        return np.load(str(p))
    if suf == ".npz":
        z = np.load(str(p))
        k = key if (key and key in z) else list(z.keys())[0]
        return z[k]
    if suf == ".safetensors":
        from safetensors import safe_open  # type: ignore[import-not-found]

        with safe_open(str(p), framework="numpy", device="cpu") as f:
            keys = list(f.keys())
            k = key if (key and key in keys) else keys[0]
            return f.get_tensor(k)
    if suf in (".pt", ".pth"):
        import torch

        obj = torch.load(str(p), map_location="cpu", weights_only=True)
        if isinstance(obj, dict):
            k = key if (key and key in obj) else next(iter(obj.keys()))
            obj = obj[k]
        return obj.detach().cpu().float().numpy()
    raise ValueError(f"Unsupported tensor format: {suf}")


def _cmd_w2_cold_tail(args: argparse.Namespace) -> int:
    cold_fracs = tuple(float(x) for x in args.cold_fracs.split(",") if x.strip())
    table = compute_w2_footprint_table(cold_fractions=cold_fracs)
    report: Dict[str, Any] = {
        "gate": "w2-cold-tail",
        "footprint_table": table,
        "pre_registered_go_bar": {
            "min_sqnr_db_w2": 10.0,
            "max_kl_div_vs_w4": 0.05,
            "max_ppl_delta_pct": 2.0,
        },
        "weight_eval": {},
    }
    if args.weights:
        w = _load_array_file(args.weights, key=args.tensor_key)
        w_f32 = np.asarray(w, dtype=np.float32)
        if args.max_elems > 0 and w_f32.size > args.max_elems:
            w_f32 = w_f32.reshape(-1)[: args.max_elems]
        for scheme in W_SCHEMES_BPW:
            _dq, metrics = quant_dequant_weight_flat(w_f32, scheme, mse_grid=not args.no_mse_grid)
            report["weight_eval"][scheme] = {
                "bpw": W_SCHEMES_BPW[scheme],
                "sqnr_db": round(metrics["sqnr_db"], 3),
                "mse": metrics["mse"],
                "max_abs_err": round(metrics["max_abs_err"], 6),
                "clears_sqnr_bar": metrics["sqnr_db"] >= 10.0,
            }
        w2_sqnr = report["weight_eval"]["W2A16_sym_g128"]["sqnr_db"]
        report["verdict"] = "GO_WEIGHT_CHECK" if w2_sqnr >= 10.0 else "NO-GO"
    else:
        report["verdict"] = "FOOTPRINT_ONLY_PASS_WEIGHTS_FOR_GO_NOGO"
    _emit_result(report, args.json_out)
    return 0


def _cmd_kv_fp4_vcenter(args: argparse.Namespace) -> int:
    if not args.kv_file:
        report = {
            "gate": "kv-fp4-vcenter",
            "bit_budgets": compute_kv_bit_budget_table(seq_len=args.seq_len, head_dim=args.head_dim),
            "verdict": "BUDGET_ONLY_PASS_KV_FILE_FOR_GO_NOGO",
        }
        _emit_result(report, args.json_out)
        return 0
    if np is None:
        raise ImportError("numpy is required to evaluate captured KV files")
    p = Path(args.kv_file)
    if p.suffix.lower() == ".npz":
        z = np.load(str(p))
        K = np.asarray(z["K" if "K" in z else "k"], dtype=np.float64)
        V = np.asarray(z["V" if "V" in z else "v"], dtype=np.float64)
        Q = np.asarray(z["Q" if "Q" in z else "q"], dtype=np.float64) if ("Q" in z or "q" in z) else None
    elif p.suffix.lower() in (".pt", ".pth"):
        import torch

        d = torch.load(str(p), map_location="cpu", weights_only=True)
        K = d["K" if "K" in d else "k"].detach().cpu().float().numpy().astype(np.float64)
        V = d["V" if "V" in d else "v"].detach().cpu().float().numpy().astype(np.float64)
        Q = d["Q" if "Q" in d else "q"].detach().cpu().float().numpy().astype(np.float64) if ("Q" in d or "q" in d) else None
    else:
        raise ValueError("kv-fp4-vcenter expects .npz or .pt containing K, V (and optional Q)")

    if K.ndim > 2:
        K = K.reshape(-1, K.shape[-1])
        V = V.reshape(-1, V.shape[-1])
    if args.max_tokens > 0 and K.shape[0] > args.max_tokens:
        K = K[: args.max_tokens]
        V = V[: args.max_tokens]
    if Q is None:
        rng = np.random.default_rng(args.seed)
        Q = rng.standard_normal((min(64, K.shape[0]), K.shape[1])) * (1.0 / math.sqrt(max(K.shape[1], 1)))
    elif Q.ndim > 2:
        Q = Q.reshape(-1, Q.shape[-1])[: min(64, K.shape[0])]

    res = evaluate_kv_vcenter_gate(Q, K, V, group_size_q8=args.group_size_q8, group_size_fp4=args.group_size_fp4)
    res["gate"] = "kv-fp4-vcenter"
    res["verdict"] = "GO_FP4" if res["go_fp4_vcenter"] else ("GO_Q8_ONLY" if res["go_q8_0"] else "NO-GO")
    _emit_result(res, args.json_out)
    return 0


def _cmd_spec_ev_tau(args: argparse.Namespace) -> int:
    if not args.trace:
        raise SystemExit(
            "ERROR: spec-ev-tau requires a real sequential routing trace via --trace <path>."
        )
    trace = load_routing_trace(args.trace, top_k=args.top_k)
    steps = [[tok] for tok in trace]
    hot_set = set(_top_experts_from_steps(steps[: max(1, len(steps) // 5)], args.num_experts, args.num_hot))
    cold_sets: List[Set[int]] = [
        {int(e) for e in tok if int(e) not in hot_set}
        for tok in trace
    ]
    # Empirical per-expert inclusion probability q_e for analytical i.i.d. coupon-collector comparison
    counts = [0] * args.num_experts
    for cs in cold_sets:
        for e in cs:
            if 0 <= e < args.num_experts:
                counts[e] += 1
    q_probs = [c / max(len(cold_sets), 1) for e, c in enumerate(counts) if e not in hot_set]
    analytical = coupon_collector_analytical_union(q_probs, max_b=args.max_b)
    emp = empirical_cold_union_curve(
        cold_sets,
        max_b=args.max_b,
        draft_cost_ratio=args.draft_cost_ratio,
        fixed_cost_frac=args.fixed_cost_frac,
    )
    for row in emp:
        row["analytical_iid_uB"] = round(analytical[row["B"] - 1], 4)

    ev_sim = simulate_dynamic_ev_tau(
        cold_sets,
        accept_prob=args.accept_prob,
        max_b=args.max_b,
        draft_cost_ratio=args.draft_cost_ratio,
        fixed_cost_frac=args.fixed_cost_frac,
    )
    report = {
        "gate": "spec-ev-tau",
        "num_tokens": len(cold_sets),
        "num_experts": args.num_experts,
        "num_hot": args.num_hot,
        "curve": emp,
        "ev_tau_simulation": ev_sim,
        "verdict": "GO" if ev_sim["dynamic_ev_tau_speedup"] >= 1.15 else "NO-GO",
    }
    _emit_result(report, args.json_out)
    return 0


def _cmd_prefill_h884(args: argparse.Namespace) -> int:
    report: Dict[str, Any] = {"gate": "prefill-h884", "H": args.hidden, "I": args.intermediate}
    if args.activations and args.weights:
        x = _load_array_file(args.activations, key=args.act_key)
        w = _load_array_file(args.weights, key=args.weight_key)
        if x.ndim > 2:
            x = x.reshape(-1, x.shape[-1])
        if w.ndim > 2:
            w = w.reshape(-1, w.shape[-1])
        x = x[: min(args.max_rows, x.shape[0])]
        w = w[: min(args.max_cols, w.shape[0])]
        report["fp16_accum_safety"] = check_fp16_accum_safety(x, w)

    if not args.cpu_only:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available; pass --cpu-only with --activations/--weights for offline check")
        report["preflight"] = check_gpus_idle(allow_busy=args.allow_busy_gpu)
        from volta_moe_lab.marlin_megamoe import _run_marlin_expert_subset, quantize_experts_to_marlin_u4b8
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new

        h, inter, gs = args.hidden, args.intermediate, args.group_size
        w1 = torch.randn((1, 2 * inter, h), dtype=torch.float16, device="cuda:0") * 0.03
        w2 = torch.randn((1, h, inter), dtype=torch.float16, device="cuda:0") * 0.03
        bank = quantize_experts_to_marlin_u4b8(w1, w2, group_size=gs)
        ws = marlin_make_workspace_new(torch.device("cuda:0"), 4)
        w1_t = w1[0].t().contiguous()
        w2_t = w2[0].t().contiguous()

        t_list = [int(x) for x in args.t_list.split(",") if x.strip()]
        rows = []
        for t in t_list:
            x = torch.randn((t, h), dtype=torch.float16, device="cuda:0") * 0.2
            ids = torch.zeros((t, 1), dtype=torch.int32, device="cuda:0")
            rw = torch.ones((t, 1), dtype=torch.float32, device="cuda:0")
            flops = 6.0 * t * h * inter  # gate + up + down

            def _run_marlin():
                return _run_marlin_expert_subset(x, bank.w1_q, bank.w1_s, bank.w2_q, bank.w2_s, ids, rw, ws, 1)

            def _run_cublas():
                gu = torch.matmul(x, w1_t)
                act = torch.nn.functional.silu(gu[:, :inter]) * gu[:, inter:]
                return torch.matmul(act, w2_t)

            for _ in range(args.warmup):
                _run_marlin(); _run_cublas()
            torch.cuda.synchronize(0)

            t0 = time.perf_counter()
            for _ in range(args.iters):
                _run_marlin()
            torch.cuda.synchronize(0)
            m_ms = (time.perf_counter() - t0) / args.iters * 1e3

            t0 = time.perf_counter()
            for _ in range(args.iters):
                _run_cublas()
            torch.cuda.synchronize(0)
            c_ms = (time.perf_counter() - t0) / args.iters * 1e3

            rows.append({
                "T": t,
                "marlin_w4a16_ms": round(m_ms, 4),
                "marlin_tflops": round(flops / (m_ms * 1e-3) / 1e12, 2),
                "cublas_fp16_ms": round(c_ms, 4),
                "cublas_tflops": round(flops / (c_ms * 1e-3) / 1e12, 2),
                "headroom_cublas_over_marlin": round(m_ms / max(c_ms, 1e-9), 3),
            })
        report["gpu_sweep"] = rows

    safe_ok = report.get("fp16_accum_safety", {}).get("fp16_accum_safe", None)
    max_gap = max((r["headroom_cublas_over_marlin"] for r in report.get("gpu_sweep", [])), default=0.0)
    if safe_ok is False:
        report["verdict"] = "NO-GO_FP16_OVERFLOW"
    elif max_gap >= 1.25 and safe_ok is True:
        report["verdict"] = "GO"
    elif max_gap >= 1.25:
        report["verdict"] = "PASS_REAL_ACTIVATIONS_TO_VERIFY_FP16_SAFETY"
    else:
        report["verdict"] = "NO-GO_OR_INCOMPLETE"
    _emit_result(report, args.json_out)
    return 0


def _cmd_cold_crossover(args: argparse.Namespace) -> int:
    from volta_moe_lab.avx2_cold_backend import (
        Avx2ColdExpertBackend,
        detect_physical_cores,
        pack_rowmajor_u4b8,
    )
    from volta_moe_lab.option2_hybrid_offload import compute_cold_slab_layout

    h, inter, gs = args.hidden, args.intermediate, args.group_size
    t_list = [int(x) for x in args.t_list.split(",") if x.strip()]
    phys = detect_physical_cores()
    logical = os.cpu_count() or phys
    threads_list = (
        [int(x) for x in args.threads_list.split(",") if x.strip()]
        if args.threads_list
        else sorted({phys, logical})
    )
    backend = Avx2ColdExpertBackend.try_load(lib_path=args.avx2_lib)
    layout = compute_cold_slab_layout(h, inter, group_size=gs)
    report: Dict[str, Any] = {
        "gate": "cold-crossover",
        "shape": {"H": h, "I": inter, "group_size": gs, "expert_slab_mib": round(layout.slab_bytes / (1024 ** 2), 3)},
        "avx2_native_loaded": backend.is_native_available,
        "avx2_isa": backend.has_avx2_isa,
        "physical_cores": phys,
        "logical_cpus": logical,
    }

    # 1. Host DDR4 AVX2 W4A16 SwiGLU sweep (e.g. 36C vs 72T SMT cliff).
    # Cycling across `num_cpu_experts` distinct copies (e.g. 16 x 17.4 MiB = 278 MiB)
    # defeats large server L3 caches (e.g. 90 MiB LLC on dual Xeon) to measure true DDR4 BW.
    if np is not None:
        rng = np.random.default_rng(7)
        w1 = (rng.standard_normal((2 * inter, h)) * 0.03).astype(np.float32)
        w2 = (rng.standard_normal((h, inter)) * 0.03).astype(np.float32)
        w1q, w1s = pack_rowmajor_u4b8(w1, group_size=gs)
        w2q, w2s = pack_rowmajor_u4b8(w2, group_size=gs)
        exp_bytes = int(w1q.nbytes + w1s.nbytes + w2q.nbytes + w2s.nbytes)
        n_cpu_exp = max(1, int(args.num_cpu_experts))
        cpu_pool = [(w1q, w1s, w2q, w2s)]
        for _ in range(n_cpu_exp - 1):
            cpu_pool.append((w1q.copy(), w1s.copy(), w2q.copy(), w2s.copy()))
        report["cpu_pool_experts"] = n_cpu_exp
        report["cpu_pool_total_mib"] = round((n_cpu_exp * exp_bytes) / (1024 ** 2), 2)
        cpu_sweep: Dict[str, List[Dict[str, float]]] = {}
        for nt in threads_list:
            t_rows = []
            for t in t_list:
                x = (rng.standard_normal((t, h)) * 0.2).astype(np.float16)
                for wi in range(args.warmup):
                    ew1q, ew1s, ew2q, ew2s = cpu_pool[wi % n_cpu_exp]
                    backend.swiglu_mlp(x, ew1q, ew1s, ew2q, ew2s, h, inter, group_size=gs, num_threads=nt)
                steps = max(args.iters, n_cpu_exp)
                t0 = time.perf_counter()
                for si in range(steps):
                    ew1q, ew1s, ew2q, ew2s = cpu_pool[si % n_cpu_exp]
                    backend.swiglu_mlp(x, ew1q, ew1s, ew2q, ew2s, h, inter, group_size=gs, num_threads=nt)
                ms = (time.perf_counter() - t0) / steps * 1e3
                bw = (exp_bytes / (ms * 1e-3)) / 1e9
                t_rows.append({"T": t, "ms": round(ms, 4), "eff_gbps": round(bw, 2)})
            cpu_sweep[f"{nt}T"] = t_rows
        report["cpu_avx2_sweep"] = cpu_sweep

    # 2. Live 1x vs 2x concurrent pinned H2D BW (4-copy vs 1-slab)
    if not args.cpu_only:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available; pass --cpu-only for host AVX2 sweep only")
        report["preflight"] = check_gpus_idle(allow_busy=args.allow_busy_gpu)
        n_gpus = min(2, torch.cuda.device_count())
        num_exps = args.num_experts_h2d

        host_slabs = torch.empty((num_exps, layout.slab_bytes), dtype=torch.uint8, pin_memory=True)
        host_slabs.random_(0, 255)
        dev_slabs = [
            torch.empty((num_exps, layout.slab_bytes), dtype=torch.uint8, device=f"cuda:{r}")
            for r in range(n_gpus)
        ]
        streams = [torch.cuda.Stream(device=f"cuda:{r}", priority=-1) for r in range(n_gpus)]

        # 4-tensor separate copy baseline on GPU 0
        h_parts = [
            torch.empty((num_exps, layout.w1_q_nbytes), dtype=torch.uint8, pin_memory=True),
            torch.empty((num_exps, layout.w1_s_nbytes), dtype=torch.uint8, pin_memory=True),
            torch.empty((num_exps, layout.w2_q_nbytes), dtype=torch.uint8, pin_memory=True),
            torch.empty((num_exps, layout.w2_s_nbytes), dtype=torch.uint8, pin_memory=True),
        ]
        d_parts = [p.to("cuda:0") for p in h_parts]

        def _h2d_1gpu_4copy():
            with torch.cuda.stream(streams[0]):
                for i in range(num_exps):
                    for dp, hp in zip(d_parts, h_parts):
                        dp[i].copy_(hp[i], non_blocking=True)
            streams[0].synchronize()

        def _h2d_1gpu_1slab():
            with torch.cuda.stream(streams[0]):
                for i in range(num_exps):
                    dev_slabs[0][i].copy_(host_slabs[i], non_blocking=True)
            streams[0].synchronize()

        def _h2d_2gpu_1slab():
            for r in range(n_gpus):
                with torch.cuda.device(r):
                    with torch.cuda.stream(streams[r]):
                        for i in range(r, num_exps, n_gpus):
                            dev_slabs[r][i].copy_(host_slabs[i], non_blocking=True)
            for r in range(n_gpus):
                streams[r].synchronize()

        for fn in (_h2d_1gpu_4copy, _h2d_1gpu_1slab, _h2d_2gpu_1slab):
            for _ in range(args.warmup):
                fn()

        total_bytes = num_exps * layout.payload_bytes
        slab_total_bytes = num_exps * layout.slab_bytes
        bw_res = {}
        for name, fn, nbytes in (
            ("1gpu_4copy", _h2d_1gpu_4copy, total_bytes),
            ("1gpu_1slab", _h2d_1gpu_1slab, slab_total_bytes),
            (f"{n_gpus}gpu_1slab_concurrent", _h2d_2gpu_1slab, slab_total_bytes),
        ):
            t0 = time.perf_counter()
            for _ in range(args.iters):
                fn()
            ms = (time.perf_counter() - t0) / args.iters * 1e3
            bw_res[name] = {
                "ms_total": round(ms, 4),
                "ms_per_expert": round(ms / num_exps, 4),
                "agg_gbps": round((nbytes / (ms * 1e-3)) / 1e9, 2),
            }
        report["h2d_bw"] = bw_res
        ms_per_exp_gpu = bw_res[f"{n_gpus}gpu_1slab_concurrent"]["ms_per_expert"]
        if f"{phys}T" in report.get("cpu_avx2_sweep", {}):
            cross_rows = [
                {"T": r["T"], "cpu_ms": r["ms"], "gpu_ms": ms_per_exp_gpu}
                for r in report["cpu_avx2_sweep"][f"{phys}T"]
            ]
            report["crossover_table_vs_h2d_floor"] = cross_rows
            report["calibrated_cpu_crossover_tokens"] = find_cpu_crossover_tokens(cross_rows)

    _emit_result(report, args.json_out)
    return 0


def run_self_test(*, verbose: bool = True) -> Dict[str, Any]:
    """Pure-CPU self-test verifying all gate math with zero GPU or checkpoint required.

    NOTE: Uses deterministic synthetic inputs purely for mathematical unit verification —
    NOT a Go/No-Go verdict on any real model checkpoint!
    """
    checks: Dict[str, Any] = {}

    # 1. W2A16 / W1.58A16 exact bit-budget & footprint calculators
    ft = compute_w2_footprint_table(cold_fractions=(0.65, 0.70, 0.75))
    by_key = {(r["scheme"], r["cold_fraction"]): r for r in ft}
    qw_w2_75 = by_key[("W2A16_sym_g128", 0.75)]["qwen38_mixed_gib"]
    ds_w2_sp = by_key[("W2A16_sym_g128", 0.75)]["cold_pcie_speedup_vs_w4"]
    ds_t_sp = by_key[("W1.58A16_5trit_g128", 0.75)]["cold_pcie_speedup_vs_w4"]
    assert abs(qw_w2_75 - 25.0568) < 0.01, f"Expected Qwen3.8 W2@75% ~25.06 GiB, got {qw_w2_75}"
    assert abs(ds_w2_sp - 1.9412) < 0.005, f"Expected W2 speedup ~1.94x, got {ds_w2_sp}"
    assert abs(ds_t_sp - 2.3913) < 0.005, f"Expected W1.58 speedup ~2.39x, got {ds_t_sp}"
    checks["w2_footprint_math"] = {
        "qwen38_w4_gib": round(by_key[("W4A16_sym_g128", 0.75)]["qwen38_w4_gib"], 2),
        "qwen38_w2_75pct_gib": round(qw_w2_75, 2),
        "ds41_w2_pcie_speedup": round(ds_w2_sp, 2),
        "ds41_w158_pcie_speedup": round(ds_t_sp, 2),
    }

    # 2. W2A16 & W1.58A16 (5 trits/B) exact pack/unpack round-trips (all 243 base-3 states!)
    w2_codes = [i % 4 for i in range(19)]  # odd non-multiple of 4
    w2_packed = pack_w2_codes_u8(w2_codes)
    assert len(w2_packed) == 5
    assert unpack_w2_codes_u8(w2_packed, len(w2_codes)) == w2_codes

    all_5trits: List[int] = []
    for code in range(243):
        v = code
        for _ in range(5):
            all_5trits.append((v % 3) - 1)
            v //= 3
    t_packed = pack_ternary_5trits_per_byte(all_5trits)
    assert len(t_packed) == 243 and list(t_packed) == list(range(243))
    assert unpack_ternary_5trits_per_byte(t_packed, len(all_5trits)) == all_5trits
    checks["w2_and_5trit_roundtrip"] = "PASS (243/243 base-3 bytes exact)"

    # 3. Quantization SQNR ordering + KL/PPL delta formulas
    rng = random.Random(2026)
    w_sample = [rng.gauss(0.0, 0.05) for _ in range(1024)]
    _, m_w4 = quant_dequant_weight_flat(w_sample, "W4A16_sym_g128")
    _, m_w2s = quant_dequant_weight_flat(w_sample, "W2A16_sym_g128")
    _, m_w2a = quant_dequant_weight_flat(w_sample, "W2A16_asym_g64")
    _, m_w15 = quant_dequant_weight_flat(w_sample, "W1.58A16_5trit_g128")
    assert m_w4["sqnr_db"] > m_w2s["sqnr_db"] > m_w15["sqnr_db"] > 4.0
    assert m_w2a["sqnr_db"] > 6.0
    assert compute_kl_divergence([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) < 1e-12
    assert compute_kl_divergence([1.0, 2.0, 3.0], [1.0, 1.5, 3.2]) > 0.0
    assert abs(compute_ppl_delta_pct(2.0, 2.0)) < 1e-12
    assert abs(compute_ppl_delta_pct(2.0, 2.0 + math.log(1.02)) - 2.0) < 1e-9
    checks["weight_sqnr_db"] = {
        "W4A16_g128": round(m_w4["sqnr_db"], 2),
        "W2A16_sym_g128": round(m_w2s["sqnr_db"], 2),
        "W2A16_asym_g64": round(m_w2a["sqnr_db"], 2),
        "W1.58A16_g128": round(m_w15["sqnr_db"], 2),
    }

    # 4. KV byte-reduction formulas & exact per-channel V-centering softmax invariance
    kv_tbl = {r["format"]: r for r in compute_kv_bit_budget_table(seq_len=2048, head_dim=128)}
    assert abs(kv_tbl["Q8_0_64_fp32scale"]["byte_reduction_pct"] - 46.875) < 1e-3
    assert abs(kv_tbl["Q8_0_64_fp32scale"]["effective_pcie_speedup"] - (16.0 / 8.5)) < 1e-3
    assert abs(kv_tbl["FP4_NoPE_g32_fp32scale"]["byte_reduction_pct"] - 68.75) < 1e-3
    assert abs(kv_tbl["FP4_NoPE_g32_fp32scale"]["effective_pcie_speedup"] - 3.2) < 1e-3

    # Build V with strong per-channel DC bias (mimics real LLM attention sink channels)
    s_len, d_dim, n_q = 48, 64, 8
    bias_v = [((c % 7) - 3) * 2.5 for c in range(d_dim)]
    Q = [[rng.gauss(0.0, 0.5) for _ in range(d_dim)] for _ in range(n_q)]
    K = [[rng.gauss(0.0, 0.4) for _ in range(d_dim)] for _ in range(s_len)]
    V = [[bias_v[c] + rng.gauss(0.0, 0.25) for c in range(d_dim)] for _ in range(s_len)]
    kv_res = evaluate_kv_vcenter_gate(Q, K, V, group_size_q8=64, group_size_fp4=32)
    assert kv_res["v_center_softmax_invariance_max_err"] < 1e-12
    assert kv_res["fp4_vcenter_sqnr_gain_db"] > 5.0, (
        f"Expected large V-center SQNR gain on biased V, got {kv_res['fp4_vcenter_sqnr_gain_db']}"
    )
    assert kv_res["configs"]["fp4_e2m1_g32_vcenter"]["attn_cosine"] > 0.999
    checks["kv_vcenter"] = {
        "invariance_max_err": kv_res["v_center_softmax_invariance_max_err"],
        "fp4_sqnr_gain_db": kv_res["fp4_vcenter_sqnr_gain_db"],
        "fp4_vcenter_cosine": kv_res["configs"]["fp4_e2m1_g32_vcenter"]["attn_cosine"],
    }

    # 5. LfuColdSlotCache replay across stationary, domain-shift, and interleaved regimes
    dom_a = [[0, 1, 2, 10 + (i % 8)] for i in range(64)]
    dom_b = [[0, 1, 2, 30 + (i % 8)] for i in range(64)]
    lfu_summary = {}
    for reg in ("stationary", "domain_shift", "interleaved"):
        st = build_regime_steps(dom_a, dom_b, regime=reg, tokens_per_step=2)
        rep = replay_lfu_vs_static(
            st, num_experts=64, num_hot=6, num_cache_slots=8,
            promote_min_hits=1.2, max_swaps=4, check_invariants=True,
        )
        assert rep["invariants_verified"] is True
        lfu_summary[reg] = {
            "lfu_overall_hr": rep["lfu_overall_hit_rate"],
            "eq_vram_hr": rep["equal_vram_static_hit_rate"],
            "lfu_cold_hr": rep["lfu_cold_hit_rate"],
        }
    assert lfu_summary["domain_shift"]["lfu_overall_hr"] > lfu_summary["domain_shift"]["eq_vram_hr"]
    checks["lfu_replay"] = lfu_summary

    # 6. Coupon-collector union curve & break-even tau(B) + dynamic EV-tau
    q_probs = [0.15] * 10 + [0.02] * 30
    ana = coupon_collector_analytical_union(q_probs, max_b=16)
    assert abs(ana[0] - 1.0) < 1e-12
    for b_idx in range(1, 16):
        assert ana[b_idx] >= ana[b_idx - 1]
        assert ana[b_idx] <= (b_idx + 1) + 1e-12
    syn_cold_sets: List[Set[int]] = []
    for _ in range(320):
        s_e = {e for e, p in enumerate(q_probs) if rng.random() < p}
        syn_cold_sets.append(s_e)
    emp = empirical_cold_union_curve(syn_cold_sets, max_b=8)
    assert abs(emp[0]["union_ratio_uB"] - 1.0) < 1e-9
    ev = simulate_dynamic_ev_tau(syn_cold_sets, accept_prob=0.80, max_b=8)
    assert ev["dynamic_ev_tau_speedup"] > 0.0
    checks["spec_ev_tau"] = {
        "analytical_u1": round(ana[0], 4),
        "analytical_u8": round(ana[7], 4),
        "empirical_u8": emp[7]["union_ratio_uB"],
        "tau_B4": emp[3]["breakeven_tau"],
        "dyn_speedup_a080": ev["dynamic_ev_tau_speedup"],
    }

    # 7. FP16-accumulator partial-dot overflow detector
    safe_res = check_fp16_accum_safety([[0.5] * 64], [[0.25] * 64], tile_k=16)
    assert safe_res["fp16_accum_safe"] is True and safe_res["overflow_detected"] is False
    # Adversarial cancellation: final dot == 0, but intermediate partial dot == +80,000 > 65,504!
    x_adv = [[100.0] * 16 + [-100.0] * 16]
    w_adv = [[50.0] * 32]
    adv_res = check_fp16_accum_safety(x_adv, w_adv, tile_k=16)
    assert adv_res["max_abs_final_dot"] == 0.0
    assert adv_res["max_abs_partial_dot"] == 80000.0
    assert adv_res["overflow_detected"] is True and adv_res["fp16_accum_safe"] is False
    checks["fp16_accum_detector"] = {
        "safe_partial_max": safe_res["max_abs_partial_dot"],
        "adv_partial_max": adv_res["max_abs_partial_dot"],
        "adv_overflow_caught": adv_res["overflow_detected"],
    }

    # 8. Crossover threshold selector
    t_cross = find_cpu_crossover_tokens([
        {"T": 1, "cpu_ms": 0.6, "gpu_ms": 1.4},
        {"T": 4, "cpu_ms": 0.8, "gpu_ms": 1.4},
        {"T": 16, "cpu_ms": 1.35, "gpu_ms": 1.4},
        {"T": 32, "cpu_ms": 2.4, "gpu_ms": 1.5},
    ])
    assert t_cross == 16
    assert find_cpu_crossover_tokens([{"T": 1, "cpu_ms": 2.0, "gpu_ms": 1.0}]) == 0
    checks["crossover_selector"] = t_cross

    out = {
        "gate": "self-test",
        "note": "SYNTHETIC UNIT VERIFICATION ONLY — NOT A REAL-DATA GO/NO-GO VERDICT",
        "status": "PASS",
        "checks": checks,
    }
    if verbose:
        print(json.dumps(out, indent=2))
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Volta MoE Lab Real-Data Ceiling Gate Suite (pre-kernel Go/No-Go)."
    )
    parser.add_argument(
        "--mode",
        choices=("lfu-trace", "w2-cold-tail", "kv-fp4-vcenter", "spec-ev-tau", "prefill-h884", "cold-crossover", "self-test"),
        help="Optional alias for selecting a subcommand (e.g. `--mode self-test`).",
    )
    sub = parser.add_subparsers(dest="command")

    # 1. lfu-trace
    p_lfu = sub.add_parser("lfu-trace", help="Replay real sequential top-k routing trace through LfuColdSlotCache.")
    p_lfu.add_argument("--trace", required=True, help="Path to primary routing trace (.npy/.npz/.pt/.json/.jsonl/.bin).")
    p_lfu.add_argument("--trace-b", default=None, help="Optional second domain trace for domain_shift / interleaved.")
    p_lfu.add_argument("--regime", choices=("stationary", "domain_shift", "interleaved", "all"), default="all")
    p_lfu.add_argument("--num-experts", type=int, default=384)
    p_lfu.add_argument("--num-hot", type=int, default=96)
    p_lfu.add_argument("--num-cache-slots", type=int, default=24)
    p_lfu.add_argument("--top-k", type=int, default=6)
    p_lfu.add_argument("--tokens-per-step", type=int, default=1)
    p_lfu.add_argument("--calibration-steps", type=int, default=0)
    p_lfu.add_argument("--decay", type=float, default=0.875)
    p_lfu.add_argument("--promote-min-hits", type=float, default=1.5)
    p_lfu.add_argument("--max-swaps", type=int, default=8)
    p_lfu.add_argument("--json-out", default=None)

    # 2. w2-cold-tail
    p_w2 = sub.add_parser("w2-cold-tail", help="Offline W2A16 & W1.58A16 (5 trits/B) cold-tail quantization gate.")
    p_w2.add_argument("--weights", default=None, help="Path to real expert weight shard (.safetensors/.pt/.npy/.npz).")
    p_w2.add_argument("--tensor-key", default=None, help="Optional tensor key inside .safetensors/.pt/.npz.")
    p_w2.add_argument("--cold-fracs", default="0.65,0.70,0.75")
    p_w2.add_argument("--max-elems", type=int, default=16_777_216)
    p_w2.add_argument("--no-mse-grid", action="store_true")
    p_w2.add_argument("--json-out", default=None)

    # 3. kv-fp4-vcenter
    p_kv = sub.add_parser("kv-fp4-vcenter", help="Offline Q8_0_64 & FP4-NoPE g=32 +/- V-centering KV gate.")
    p_kv.add_argument("--kv-file", default=None, help="Path to real captured KV tensors (.npz or .pt with K, V[, Q]).")
    p_kv.add_argument("--seq-len", type=int, default=2048)
    p_kv.add_argument("--head-dim", type=int, default=128)
    p_kv.add_argument("--group-size-q8", type=int, default=64)
    p_kv.add_argument("--group-size-fp4", type=int, default=32)
    p_kv.add_argument("--max-tokens", type=int, default=2048)
    p_kv.add_argument("--seed", type=int, default=42)
    p_kv.add_argument("--json-out", default=None)

    # 4. spec-ev-tau
    p_sp = sub.add_parser("spec-ev-tau", help="Coupon-collector expert-union curve & dynamic EV-tau gate.")
    p_sp.add_argument("--trace", required=True, help="Path to real sequential routing trace.")
    p_sp.add_argument("--num-experts", type=int, default=384)
    p_sp.add_argument("--num-hot", type=int, default=96)
    p_sp.add_argument("--top-k", type=int, default=6)
    p_sp.add_argument("--max-b", type=int, default=16)
    p_sp.add_argument("--draft-cost-ratio", type=float, default=0.05)
    p_sp.add_argument("--fixed-cost-frac", type=float, default=0.15)
    p_sp.add_argument("--accept-prob", type=float, default=0.75)
    p_sp.add_argument("--json-out", default=None)

    # 5. prefill-h884
    p_pf = sub.add_parser("prefill-h884", help="fused_marlin_moe vs cuBLAS FP16 + FP16-accum safety gate.")
    p_pf.add_argument("--hidden", type=int, default=5120)
    p_pf.add_argument("--intermediate", type=int, default=2304)
    p_pf.add_argument("--group-size", type=int, default=128)
    p_pf.add_argument("--t-list", default="64,256,512,1024,2048,4096")
    p_pf.add_argument("--activations", default=None, help="Optional real activations tensor for partial-dot check.")
    p_pf.add_argument("--weights", default=None, help="Optional real weights tensor for partial-dot check.")
    p_pf.add_argument("--act-key", default=None)
    p_pf.add_argument("--weight-key", default=None)
    p_pf.add_argument("--max-rows", type=int, default=256)
    p_pf.add_argument("--max-cols", type=int, default=512)
    p_pf.add_argument("--warmup", type=int, default=5)
    p_pf.add_argument("--iters", type=int, default=20)
    p_pf.add_argument("--cpu-only", action="store_true")
    p_pf.add_argument("--allow-busy-gpu", action="store_true")
    p_pf.add_argument("--json-out", default=None)

    # 6. cold-crossover
    p_cc = sub.add_parser("cold-crossover", help="Dual-GPU H2D BW (4-copy vs 1-slab) + AVX2 physical vs SMT sweep.")
    p_cc.add_argument("--hidden", type=int, default=5120)
    p_cc.add_argument("--intermediate", type=int, default=2304)
    p_cc.add_argument("--group-size", type=int, default=128)
    p_cc.add_argument("--t-list", default="1,2,4,8,16,32,64")
    p_cc.add_argument("--threads-list", default=None, help="Comma-separated thread counts (default: phys,logical).")
    p_cc.add_argument("--avx2-lib", default=None)
    p_cc.add_argument("--num-experts-h2d", type=int, default=8)
    p_cc.add_argument(
        "--num-cpu-experts",
        type=int,
        default=1,
        help="Distinct expert buffers cycled during AVX2 sweep (use >=16 on dual-Xeon to exceed L3 LLC).",
    )
    p_cc.add_argument("--warmup", type=int, default=2)
    p_cc.add_argument("--iters", type=int, default=8)
    p_cc.add_argument("--cpu-only", action="store_true")
    p_cc.add_argument("--allow-busy-gpu", action="store_true")
    p_cc.add_argument("--json-out", default=None)

    # 7. self-test
    p_st = sub.add_parser("self-test", help="Pure-CPU math verification across all 6 gates (no GPU/checkpoint).")
    p_st.add_argument("--json-out", default=None)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Support `--mode <subcmd>` interchangeably with positional `<subcmd>`.
    if "--mode" in raw_argv:
        m_idx = raw_argv.index("--mode")
        if m_idx + 1 < len(raw_argv):
            mode_val = raw_argv[m_idx + 1]
            rest = raw_argv[:m_idx] + raw_argv[m_idx + 2 :]
            raw_argv = [mode_val] + rest
    else:
        for i, tok in enumerate(raw_argv):
            if tok.startswith("--mode="):
                mode_val = tok.split("=", 1)[1]
                raw_argv = [mode_val] + raw_argv[:i] + raw_argv[i + 1 :]
                break

    parser = _build_parser()
    args = parser.parse_args(raw_argv)
    cmd = args.command or args.mode
    if not cmd:
        parser.print_help()
        return 2

    if cmd == "self-test":
        out = run_self_test(verbose=True)
        if getattr(args, "json_out", None):
            out_p = Path(args.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return 0
    if cmd == "lfu-trace":
        return _cmd_lfu_trace(args)
    if cmd == "w2-cold-tail":
        return _cmd_w2_cold_tail(args)
    if cmd == "kv-fp4-vcenter":
        return _cmd_kv_fp4_vcenter(args)
    if cmd == "spec-ev-tau":
        return _cmd_spec_ev_tau(args)
    if cmd == "prefill-h884":
        return _cmd_prefill_h884(args)
    if cmd == "cold-crossover":
        return _cmd_cold_crossover(args)
    parser.error(f"Unknown command: {cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
