"""MoE routing profile loader (supports real external traces or synthetic Zipf fallback)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class DeepSeekV41Profile:
    hidden_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    n_routed_experts: int
    num_experts_per_tok: int
    dspark_n_routed_experts: int
    dspark_target_layer_ids: List[int]
    profile_matrix: np.ndarray  # [num_profile_rows, n_routed_experts] uint32


@dataclass
class Qwen38ExpertSpec:
    num_experts: int
    num_layers: int
    total_expert_bytes: int
    per_layer_blob_bytes: List[int]


def generate_synthetic_deepseek_v41_profile(
    num_layers: int = 43,
    n_routed: int = 384,
    seed: int = 42,
) -> DeepSeekV41Profile:
    """Generate a reproducible skewed power-law MoE routing trace matching 384-expert specs."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, n_routed + 1, dtype=np.float64)
    base_probs = ranks ** -1.15
    base_probs /= base_probs.sum()

    mat = np.zeros((num_layers, n_routed), dtype=np.uint32)
    for layer in range(num_layers):
        perm = rng.permutation(n_routed)
        if layer == num_layers - 1:
            # Final layer exhibits sharp single-expert hotspot skew for stress testing.
            w = np.full(n_routed, 1.0, dtype=np.float64)
            w[0] = 24000.0
            mat[layer] = w.astype(np.uint32)
        else:
            counts = rng.multinomial(65536, base_probs[perm])
            mat[layer] = counts.astype(np.uint32)

    return DeepSeekV41Profile(
        hidden_size=5120,
        moe_intermediate_size=2304,
        num_hidden_layers=40,
        n_routed_experts=n_routed,
        num_experts_per_tok=6,
        dspark_n_routed_experts=128,
        dspark_target_layer_ids=[37, 38, 39],
        profile_matrix=mat,
    )


def default_qwen38_spec() -> Qwen38ExpertSpec:
    """Return representative Qwen3.8-Flash-Next (E=512, L=48) expert footprint spec."""
    n_exp = 512
    n_layers = 48
    blob_per_exp = 1720320  # ~39.38 GiB across 512 * 48 experts
    total_bytes = blob_per_exp * n_exp * n_layers
    return Qwen38ExpertSpec(
        num_experts=n_exp,
        num_layers=n_layers,
        total_expert_bytes=total_bytes,
        per_layer_blob_bytes=[blob_per_exp] * n_layers,
    )


def load_deepseek_v41_spec(pack_dir: Optional[Path | str] = None) -> DeepSeekV41Profile:
    """Load routing trace from `pack_dir` or `$VOLTA_DS4_PROFILE_DIR`, else generate synthetic trace."""
    resolved = pack_dir or os.environ.get("VOLTA_DS4_PROFILE_DIR")
    if resolved:
        p = Path(resolved)
        txt_path = p / "ds4.txt"
        bin_path = p / "expert-profile.bin"
        if txt_path.is_file() and bin_path.is_file():
            kv: Dict[str, str] = {}
            for line in txt_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) == 2:
                    kv[parts[0]] = parts[1]

            n_routed = int(kv["n_routed_experts"])
            raw = bin_path.read_bytes()
            assert len(raw) % (4 * n_routed) == 0, f"Unexpected expert profile byte size {len(raw)}"
            num_rows = len(raw) // (4 * n_routed)
            mat = np.frombuffer(raw, dtype="<u4").reshape(num_rows, n_routed).copy()

            return DeepSeekV41Profile(
                hidden_size=int(kv["hidden_size"]),
                moe_intermediate_size=int(kv["moe_intermediate_size"]),
                num_hidden_layers=int(kv["num_hidden_layers"]),
                n_routed_experts=n_routed,
                num_experts_per_tok=int(kv["num_experts_per_tok"]),
                dspark_n_routed_experts=int(kv.get("dspark_n_routed_experts", 128)),
                dspark_target_layer_ids=[int(x) for x in kv.get("dspark_target_layer_ids", "37,38,39").split(",")],
                profile_matrix=mat,
            )
    return generate_synthetic_deepseek_v41_profile()


def load_qwen38_spec(pack_dir: Optional[Path | str] = None) -> Qwen38ExpertSpec:
    """Load expert byte summary from `pack_dir` or `$VOLTA_QWEN38_PROFILE_DIR`, else use default spec."""
    resolved = pack_dir or os.environ.get("VOLTA_QWEN38_PROFILE_DIR")
    if resolved:
        p = Path(resolved)
        meta_path = p / "native_experts.txt"
        if meta_path.is_file():
            blobs: List[int] = []
            n_exp = 512
            total_bytes = 0
            for line in meta_path.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s:
                    continue
                if s.startswith("#"):
                    if "n_expert" in s:
                        m = re.search(r"n_expert\s+(\d+),\s*total\s+(\d+)", s)
                        if m:
                            n_exp = int(m.group(1))
                            total_bytes = int(m.group(2))
                    continue
                cols = s.split()
                if len(cols) >= 5:
                    blobs.append(int(cols[4]))
            if total_bytes == 0:
                total_bytes = sum(blobs) * n_exp
            return Qwen38ExpertSpec(
                num_experts=n_exp,
                num_layers=len(blobs),
                total_expert_bytes=total_bytes,
                per_layer_blob_bytes=blobs,
            )
    return default_qwen38_spec()


def sample_routing_from_profile(
    layer_counts: np.ndarray,
    num_tokens: int,
    top_k: int = 6,
    seed: int = 42,
):
    """Sample (topk_ids [T, top_k], topk_weights [T, top_k]) matching expert probabilities without replacement."""
    import torch

    rng = np.random.default_rng(seed)
    probs = layer_counts.astype(np.float64)
    if probs.sum() <= 0:
        probs = np.ones_like(probs)
    probs /= probs.sum()
    n_exp = len(probs)
    k = min(top_k, n_exp)

    log_p = np.log(np.clip(probs, 1e-12, None))[None, :]
    gumbels = -np.log(-np.log(np.clip(rng.random((num_tokens, n_exp)), 1e-12, 1.0 - 1e-12)))
    scores = log_p + gumbels
    ids_np = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    row_scores = np.take_along_axis(scores, ids_np, axis=1)
    order = np.argsort(-row_scores, axis=1)
    ids_np = np.take_along_axis(ids_np, order, axis=1)

    w_np = np.exp(np.take_along_axis(log_p.repeat(num_tokens, axis=0), ids_np, axis=1) * 0.25)
    w_np /= w_np.sum(axis=1, keepdims=True)
    return torch.from_numpy(ids_np.astype(np.int32)), torch.from_numpy(w_np.astype(np.float32))


def compute_hot_tier_coverage(
    profile_matrix: np.ndarray,
    hot_fractions: Tuple[float, ...] = (0.05, 0.10, 0.15, 0.25, 0.35),
    num_layers: int = 40,
    expert_mb: float = 17.44,
) -> List[dict]:
    """Compute token-route hit-rate vs HBM2 VRAM footprint when keeping top-X% experts in HBM2."""
    core = profile_matrix[:num_layers]
    n_exp = core.shape[1]
    total_routes = int(core.sum())
    rows = []
    for frac in hot_fractions:
        k_hot = max(1, int(round(n_exp * frac)))
        sorted_desc = np.sort(core, axis=1)[:, ::-1]
        hit_routes = int(sorted_desc[:, :k_hot].sum())
        hit_rate = hit_routes / max(total_routes, 1)
        hot_vram_gb = (num_layers * k_hot * expert_mb) / 1024.0
        rows.append({
            "hot_fraction": frac,
            "hot_experts_per_layer": k_hot,
            "cold_experts_per_layer": n_exp - k_hot,
            "route_hit_rate": round(hit_rate, 4),
            "hot_tier_total_gb_w4a16": round(hot_vram_gb, 2),
            "per_gpu_2x_tp2_gb": round(hot_vram_gb / 2.0, 2),
            "per_gpu_8x_gb": round(hot_vram_gb / 8.0, 2),
        })
    return rows
