#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU-runnable unit tests for dual-GPU cold offload, AVX2 GEMV, CE P2P & ceiling gates.

Runs cleanly under stdlib-only Python (`python -B -W error -m unittest -v ...`) and
automatically exercises extra NumPy, PyTorch (CPU-only), and native C++ AVX2/scalar
shared-library parity tests when those optional components are available.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_ROOT = _REPO_ROOT / "python"
_P2_PY_ROOT = _REPO_ROOT / "phase2" / "python"
_SCRIPTS_ROOT = _REPO_ROOT / "scripts"
for _p in (str(_PY_ROOT), str(_P2_PY_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch  # type: ignore[import-not-found]
except ImportError:
    torch = None  # type: ignore[assignment]

import gate_real_data_ceilings as gates
from volta_moe_lab.avx2_cold_backend import (
    Avx2ColdExpertBackend,
    RowMajorU4B8Expert,
    dequant_rowmajor_u4b8,
    detect_physical_cores,
    f16_bits_to_f32,
    f32_to_f16_bits,
    pack_rowmajor_u4b8,
    reference_w4a16_gemv,
    reference_w4a16_swiglu_mlp,
    resolve_avx2_threads,
)
from volta_moe_lab.marlin_megamoe import (
    VALID_P2P_BACKENDS,
    build_ce_async_p2p_copy_plan,
    validate_p2p_backend,
)
from volta_moe_lab.native_lib import ExpertRoutePlanC
from volta_moe_lab.option2_hybrid_offload import (
    SLAB_ALIGNMENT_BYTES,
    VALID_COLD_MODES,
    ColdExpertSlabLayout,
    ContiguousColdExpertSlabPool,
    align_up,
    compute_cold_slab_layout,
    pack_expert_into_slab,
    partition_cold_experts_ep,
    route_cold_experts_auto,
    shard_swiglu_weights_tp,
    unpack_expert_slab_views,
    validate_cold_mode,
)


def _silu(x: float) -> float:
    return 0.0 if x < -80.0 else x / (1.0 + math.exp(-x))


def _swiglu_py(x_rows, w1_rows, w2_rows, rw=None):
    inter = len(w1_rows) // 2
    hidden = len(w2_rows)
    out = []
    for t, xr in enumerate(x_rows):
        act = []
        for i in range(inter):
            g = sum(xr[k] * w1_rows[i][k] for k in range(hidden))
            u = sum(xr[k] * w1_rows[inter + i][k] for k in range(hidden))
            act.append(_silu(g) * u)
        scale = 1.0 if rw is None else rw[t]
        out.append([scale * sum(act[i] * w2_rows[h][i] for i in range(inter)) for h in range(hidden)])
    return out


def _max_abs_diff_2d(a, b) -> float:
    return max(abs(av - bv) for ar, br in zip(a, b) for av, bv in zip(ar, br))


class TestContiguousSlabLayout(unittest.TestCase):
    def test_align_up_and_validation(self) -> None:
        self.assertEqual(SLAB_ALIGNMENT_BYTES, 256)
        self.assertEqual(align_up(0, 256), 0)
        self.assertEqual(align_up(1, 256), 256)
        self.assertEqual(align_up(256, 256), 256)
        self.assertEqual(align_up(257, 256), 512)
        with self.assertRaises(ValueError):
            align_up(16, 100)  # non-power-of-two
        with self.assertRaises(ValueError):
            align_up(-1, 256)

    def test_ds41_full_and_tp2_marlin_slab_bytes_and_alignment(self) -> None:
        full = compute_cold_slab_layout(hidden=5120, intermediate=2304, group_size=128)
        tp2 = compute_cold_slab_layout(hidden=5120, intermediate=1152, group_size=128)
        for ly in (full, tp2):
            for off in ly.offsets:
                self.assertEqual(off % 256, 0)
            self.assertEqual(ly.slab_bytes % 256, 0)
            # Verify strictly non-overlapping intervals
            spans = sorted(zip(ly.offsets, ly.nbytes_tuple))
            for i in range(len(spans) - 1):
                self.assertLessEqual(spans[i][0] + spans[i][1], spans[i + 1][0])
            self.assertLessEqual(spans[-1][0] + spans[-1][1], ly.slab_bytes)

        self.assertAlmostEqual(full.payload_bytes / (1024 ** 2), 17.4023, places=3)
        self.assertAlmostEqual(tp2.payload_bytes / (1024 ** 2), 8.7012, places=3)
        self.assertEqual(full.payload_bytes, 2 * tp2.payload_bytes)

    def test_odd_unaligned_tensor_specs_pack_unpack_bytes(self) -> None:
        # Deliberately choose odd sizes so padding between every tensor is exercised!
        ly = ColdExpertSlabLayout.from_tensor_specs(
            w1_q_shape=(3, 5),   # 60 B -> next offset 256
            w1_s_shape=(7, 3),   # 42 B -> next offset 512
            w2_q_shape=(5, 13),  # 260 B -> next offset 1024
            w2_s_shape=(1, 9),   # 18 B -> slab_bytes 1280
            alignment=256,
        )
        self.assertEqual(ly.offsets, (0, 256, 512, 1024))
        self.assertEqual(ly.slab_bytes, 1280)
        self.assertGreater(ly.padding_bytes, 0)

        rng = random.Random(11)
        b1q = bytes(rng.randrange(256) for _ in range(ly.w1_q_nbytes))
        b1s = bytes(rng.randrange(256) for _ in range(ly.w1_s_nbytes))
        b2q = bytes(rng.randrange(256) for _ in range(ly.w2_q_nbytes))
        b2s = bytes(rng.randrange(256) for _ in range(ly.w2_s_nbytes))

        slab = pack_expert_into_slab(b1q, b1s, b2q, b2s, ly)
        self.assertEqual(len(slab), ly.slab_bytes)
        v1q, v1s, v2q, v2s = unpack_expert_slab_views(slab, ly)
        self.assertEqual(bytes(v1q), b1q)
        self.assertEqual(bytes(v1s), b1s)
        self.assertEqual(bytes(v2q), b2q)
        self.assertEqual(bytes(v2s), b2s)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_numpy_slab_pack_and_zero_copy_views(self) -> None:
        ly = ColdExpertSlabLayout.from_tensor_specs((4, 7), (2, 7), (5, 3), (1, 9), alignment=256)
        rng = np.random.default_rng(12)
        w1q = rng.integers(-1000, 1000, size=ly.w1_q_shape, dtype=np.int32)
        w1s = rng.standard_normal(ly.w1_s_shape).astype(np.float16)
        w2q = rng.integers(-1000, 1000, size=ly.w2_q_shape, dtype=np.int32)
        w2s = rng.standard_normal(ly.w2_s_shape).astype(np.float16)
        slab = pack_expert_into_slab(w1q, w1s, w2q, w2s, ly)
        v1q, v1s, v2q, v2s = unpack_expert_slab_views(slab, ly)
        np.testing.assert_array_equal(v1q, w1q)
        np.testing.assert_array_equal(v1s, w1s)
        np.testing.assert_array_equal(v2q, w2q)
        np.testing.assert_array_equal(v2s, w2s)
        # Confirm zero-copy aliasing
        self.assertTrue(np.shares_memory(slab, v1q))
        self.assertTrue(np.shares_memory(slab, v2s))

    @unittest.skipIf(torch is None, "torch not installed")
    def test_torch_contiguous_slab_pool_single_copy_and_strided_views(self) -> None:
        ly = compute_cold_slab_layout(hidden=128, intermediate=128, group_size=64, alignment=256)
        num_exp = 5
        host_pool = ContiguousColdExpertSlabPool(num_exp, ly, device="cpu", pin_memory=False)
        dst_pool = ContiguousColdExpertSlabPool(num_exp, ly, device="cpu", pin_memory=False)

        gen = torch.Generator(device="cpu").manual_seed(13)
        refs = []
        for e in range(num_exp):
            w1q = torch.randint(-10_000, 10_000, ly.w1_q_shape, dtype=torch.int32, generator=gen)
            w1s = torch.randn(ly.w1_s_shape, dtype=torch.float16, generator=gen)
            w2q = torch.randint(-10_000, 10_000, ly.w2_q_shape, dtype=torch.int32, generator=gen)
            w2s = torch.randn(ly.w2_s_shape, dtype=torch.float16, generator=gen)
            host_pool.pack_expert(e, w1q, w1s, w2q, w2s)
            refs.append((w1q, w1s, w2q, w2s))

        # Stacked strided views share underlying slab storage (0 duplicate RAM) & inner dims contiguous
        sw1q, sw1s, sw2q, sw2s = host_pool.as_stacked_strided_views()
        self.assertEqual(sw1q.data_ptr() - host_pool.slabs.data_ptr(), ly.w1_q_offset)
        self.assertEqual(sw1s.data_ptr() - host_pool.slabs.data_ptr(), ly.w1_s_offset)
        self.assertEqual(sw2q.data_ptr() - host_pool.slabs.data_ptr(), ly.w2_q_offset)
        self.assertEqual(sw2s.data_ptr() - host_pool.slabs.data_ptr(), ly.w2_s_offset)
        self.assertEqual(sw1q.nbytes, num_exp * ly.w1_q_nbytes)
        self.assertEqual(sw2s.nbytes, num_exp * ly.w2_s_nbytes)

        # Single contiguous copy per expert: 5 experts -> exactly 5 copy calls (not 20!)
        for slot_i, src_e in enumerate((4, 1, 3, 0, 2)):
            host_pool.copy_expert_to(dst_pool, slot_i, src_e, non_blocking=False)
            self.assertTrue(sw1q[src_e].is_contiguous())
            dv1q, dv1s, dv2q, dv2s = dst_pool.expert_views(slot_i)
            rw1q, rw1s, rw2q, rw2s = refs[src_e]
            self.assertTrue(torch.equal(dv1q, rw1q))
            self.assertTrue(torch.equal(dv1s, rw1s))
            self.assertTrue(torch.equal(dv2q, rw2q))
            self.assertTrue(torch.equal(dv2s, rw2s))
            # Check per-expert 256B relative alignment
            base_ptr = dst_pool.slabs[slot_i].data_ptr()
            for v, expected_off in zip((dv1q, dv1s, dv2q, dv2s), ly.offsets):
                self.assertEqual(v.data_ptr() - base_ptr, expected_off)
                self.assertEqual(expected_off % 256, 0)
        self.assertEqual(host_pool.copy_calls, num_exp)


class TestDualGpuColdPartitionAndParity(unittest.TestCase):
    def test_cold_mode_validation(self) -> None:
        for mode in VALID_COLD_MODES:
            self.assertEqual(validate_cold_mode(mode), mode)
        with self.assertRaises(ValueError):
            validate_cold_mode("invalid_mode")

    def test_ep2_partition_cardinality_and_token_balance(self) -> None:
        eids = [10, 11, 12, 13]
        counts = [100, 90, 20, 10]
        b0, b1 = partition_cold_experts_ep(eids, counts, num_gpus=2)
        self.assertEqual(len(b0), 2)
        self.assertEqual(len(b1), 2)
        self.assertEqual(sorted(b0 + b1), eids)
        c_map = dict(zip(eids, counts))
        # Exact optimal split: {100, 10} = 110 vs {90, 20} = 110!
        self.assertEqual(sum(c_map[e] for e in b0), 110)
        self.assertEqual(sum(c_map[e] for e in b1), 110)

        # Odd number of experts (5 -> 3 on one GPU, 2 on the other)
        b_odd = partition_cold_experts_ep([0, 1, 2, 3, 4], [5, 4, 3, 2, 1], num_gpus=2)
        self.assertEqual(sorted(len(b) for b in b_odd), [2, 3])
        self.assertEqual(sorted(b_odd[0] + b_odd[1]), [0, 1, 2, 3, 4])

        # Scales cleanly to 4 GPUs
        b4 = partition_cold_experts_ep(list(range(10)), [10 - i for i in range(10)], num_gpus=4)
        self.assertLessEqual(max(len(b) for b in b4) - min(len(b) for b in b4), 1)
        self.assertEqual(sorted(e for b in b4 for e in b), list(range(10)))

    def test_ep2_and_tp2_mathematical_parity_py(self) -> None:
        rng = random.Random(77)
        h, inter, num_exp, t_tok, top_k = 16, 12, 6, 9, 2
        x = [[rng.gauss(0.0, 0.3) for _ in range(h)] for _ in range(t_tok)]
        experts = [
            (
                [[rng.gauss(0.0, 0.2) for _ in range(h)] for _ in range(2 * inter)],
                [[rng.gauss(0.0, 0.2) for _ in range(inter)] for _ in range(h)],
            )
            for _ in range(num_exp)
        ]
        routes = [rng.sample(range(num_exp), top_k) for _ in range(t_tok)]
        weights = [[0.6, 0.4] for _ in range(t_tok)]

        # Reference single-device execution
        y_ref = [[0.0] * h for _ in range(t_tok)]
        for t in range(t_tok):
            for k in range(top_k):
                e = routes[t][k]
                w1, w2 = experts[e]
                ye = _swiglu_py([x[t]], w1, w2, [weights[t][k]])[0]
                for c in range(h):
                    y_ref[t][c] += ye[c]

        # EP=2 partition execution + combine
        counts_map = {}
        for row in routes:
            for e in row:
                counts_map[e] = counts_map.get(e, 0) + 1
        uniq = sorted(counts_map)
        ep_buckets = partition_cold_experts_ep(uniq, [counts_map[e] for e in uniq], num_gpus=2)
        y_ep2 = [[0.0] * h for _ in range(t_tok)]
        for bucket in ep_buckets:
            bset = set(bucket)
            for t in range(t_tok):
                for k in range(top_k):
                    e = routes[t][k]
                    if e in bset:
                        w1, w2 = experts[e]
                        ye = _swiglu_py([x[t]], w1, w2, [weights[t][k]])[0]
                        for c in range(h):
                            y_ep2[t][c] += ye[c]
        self.assertLess(_max_abs_diff_2d(y_ref, y_ep2), 1e-12)

        # TP=2 intermediate-dim shard + sum all-reduce parity
        y_tp2 = [[0.0] * h for _ in range(t_tok)]
        for t in range(t_tok):
            for k in range(top_k):
                w1, w2 = experts[routes[t][k]]
                shards = shard_swiglu_weights_tp(w1, w2, num_gpus=2)
                for w1_r, w2_r in shards:
                    yr = _swiglu_py([x[t]], w1_r, w2_r, [weights[t][k]])[0]
                    for c in range(h):
                        y_tp2[t][c] += yr[c]
        self.assertLess(_max_abs_diff_2d(y_ref, y_tp2), 1e-12)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_ep2_and_tp2_torch_cpu_parity(self) -> None:
        import torch.nn.functional as F

        gen = torch.Generator(device="cpu").manual_seed(88)
        h, inter, t_tok = 64, 48, 17
        x = torch.randn((t_tok, h), dtype=torch.float32, generator=gen) * 0.25
        w1 = torch.randn((2 * inter, h), dtype=torch.float32, generator=gen) * 0.1
        w2 = torch.randn((h, inter), dtype=torch.float32, generator=gen) * 0.1

        gu_ref = x @ w1.t()
        y_ref = (F.silu(gu_ref[:, :inter]) * gu_ref[:, inter:]) @ w2.t()

        # Verify TP=2 and TP=4 exact sum-reduce parity
        for tp in (2, 4):
            shards = shard_swiglu_weights_tp(w1, w2, num_gpus=tp)
            y_sum = torch.zeros_like(y_ref)
            i_loc = inter // tp
            for w1_r, w2_r in shards:
                gu_r = x @ w1_r.t()
                y_sum += (F.silu(gu_r[:, :i_loc]) * gu_r[:, i_loc:]) @ w2_r.t()
            self.assertLess((y_sum - y_ref).abs().max().item(), 1e-5)

    def test_auto_crossover_routing(self) -> None:
        eids = [100, 101, 102, 103, 104]
        counts = [1, 8, 16, 17, 64]
        cpu_e, gpu_e = route_cold_experts_auto(
            eids, counts, cpu_crossover_tokens=16, avx2_available=True, num_gpus=2
        )
        self.assertEqual(cpu_e, [100, 101, 102])
        self.assertEqual(gpu_e, [103, 104])

        # When native .so is unavailable, all route to GPU ep2_split!
        cpu_no, gpu_all = route_cold_experts_auto(
            eids, counts, cpu_crossover_tokens=16, avx2_available=False, num_gpus=2
        )
        self.assertEqual(cpu_no, [])
        self.assertEqual(gpu_all, eids)

        # Threshold <= 0 disables CPU offload
        cpu_z, gpu_z = route_cold_experts_auto(
            eids, counts, cpu_crossover_tokens=0, avx2_available=True, num_gpus=2
        )
        self.assertEqual(cpu_z, [])
        self.assertEqual(gpu_z, eids)


class TestAvx2ColdBackend(unittest.TestCase):
    def test_physical_core_detection_and_env_override(self) -> None:
        phys = detect_physical_cores()
        logical = os.cpu_count() or 1
        self.assertGreaterEqual(phys, 1)
        self.assertLessEqual(phys, logical)

        old = os.environ.get("VOLTA_AVX2_THREADS")
        try:
            os.environ["VOLTA_AVX2_THREADS"] = "6"
            self.assertEqual(resolve_avx2_threads(None), 6)
            self.assertEqual(resolve_avx2_threads(3), 3)
            os.environ.pop("VOLTA_AVX2_THREADS", None)
            self.assertEqual(resolve_avx2_threads(None), phys)
        finally:
            if old is None:
                os.environ.pop("VOLTA_AVX2_THREADS", None)
            else:
                os.environ["VOLTA_AVX2_THREADS"] = old

    def test_f16_bit_roundtrip_edge_cases(self) -> None:
        for v in (0.0, -0.0, 1.0, -1.0, 0.5, -3.25, 65504.0, -65504.0, 1e-4):
            bits = f32_to_f16_bits(v)
            back = f16_bits_to_f32(bits)
            self.assertAlmostEqual(back, v, delta=max(1e-3 * abs(v), 1e-6))
        self.assertTrue(math.isinf(f16_bits_to_f32(f32_to_f16_bits(1e9))))
        self.assertTrue(math.isnan(f16_bits_to_f32(f32_to_f16_bits(float("nan")))))

    def test_reference_u4b8_gemv_and_swiglu_odd_shapes_and_negatives(self) -> None:
        rng = random.Random(2026)
        backend = Avx2ColdExpertBackend.try_load(lib_path=_REPO_ROOT / "build" / "nonexistent_for_ref.so")
        self.assertFalse(backend.is_native_available)

        # Cover T=1, 4, 17, odd shapes, non-multiple-of-8 K, non-multiple-of-group_size K, negative weights, zeros
        for t_rows, hidden, inter, gs in (
            (1, 16, 8, 8),
            (4, 24, 11, 16),
            (17, 19, 7, 8),
            (3, 40, 13, 32),
        ):
            w1 = [[rng.uniform(-1.2, -0.05) if (i + k) % 3 == 0 else rng.uniform(-0.8, 0.8) for k in range(hidden)] for i in range(2 * inter)]
            # Make one row strictly all-zero to test zero-scale guard
            w1[0] = [0.0] * hidden
            w2 = [[rng.uniform(-0.9, 0.9) for i in range(inter)] for _ in range(hidden)]
            w1q, w1s = pack_rowmajor_u4b8(w1, group_size=gs)
            w2q, w2s = pack_rowmajor_u4b8(w2, group_size=gs)

            w1_dq = dequant_rowmajor_u4b8(w1q, w1s, hidden, group_size=gs)
            w2_dq = dequant_rowmajor_u4b8(w2q, w2s, inter, group_size=gs)
            # Zero row must dequantize identically to 0.0
            self.assertTrue(all(v == 0.0 for v in w1_dq[0]))
            # Negative weights preserved in [-8*s, +7*s]
            self.assertLess(min(v for row in w1_dq for v in row), -0.5)

            x = [[rng.uniform(-0.7, 0.7) for _ in range(hidden)] for _ in range(t_rows)]
            rw = [rng.uniform(0.1, 0.9) for _ in range(t_rows)]

            y_gemv = backend.gemv(x, w1q, w1s, k_cols=hidden, group_size=gs)
            y_gemv_exp = [[sum(x[t][k] * w1_dq[n][k] for k in range(hidden)) for n in range(2 * inter)] for t in range(t_rows)]
            self.assertLess(_max_abs_diff_2d(y_gemv, y_gemv_exp), 1e-6)

            exp = RowMajorU4B8Expert(w1q, w1s, w2q, w2s, hidden, inter, gs)
            self.assertGreater(exp.nbytes, 0)
            y_mlp = backend.swiglu_mlp_expert(x, exp, routing_weights=rw)
            y_mlp_exp = _swiglu_py(x, w1_dq, w2_dq, rw=rw)
            self.assertLess(_max_abs_diff_2d(y_mlp, y_mlp_exp), 1e-6)

        # Empty T=0 returns empty cleanly
        self.assertEqual(backend.gemv([], [[0]], [[0x3C00]], k_cols=8, group_size=8), [])

    def test_native_avx2_library_parity_if_built(self) -> None:
        backend = Avx2ColdExpertBackend.try_load()
        if not backend.is_native_available:
            self.skipTest(f"Native AVX2 library not built at {backend.lib_path}")

        rng = random.Random(314)
        for t_rows, hidden, inter, gs in (
            (1, 128, 64, 128),
            (4, 160, 37, 64),
            (17, 139, 19, 32),
            (5, 72, 13, 12),   # non-multiple-of-8 group_size exercises unaligned head & tail!
        ):
            w1 = [[rng.uniform(-0.8, 0.8) for _ in range(hidden)] for _ in range(2 * inter)]
            w1[0] = [0.0] * hidden
            w2 = [[rng.uniform(-0.8, 0.8) for _ in range(inter)] for _ in range(hidden)]
            w1q, w1s = pack_rowmajor_u4b8(w1, group_size=gs)
            w2q, w2s = pack_rowmajor_u4b8(w2, group_size=gs)
            x = [[rng.uniform(-0.6, 0.6) for _ in range(hidden)] for _ in range(t_rows)]
            rw = [rng.uniform(0.1, 1.0) for _ in range(t_rows)]

            y_ref_g = reference_w4a16_gemv(x, w1q, w1s, k_cols=hidden, group_size=gs)
            y_nat_g = backend.gemv(x, w1q, w1s, k_cols=hidden, group_size=gs)
            self.assertLess(_max_abs_diff_2d(y_ref_g, y_nat_g), 1e-4)

            y_ref_m = reference_w4a16_swiglu_mlp(x, w1q, w1s, w2q, w2s, hidden, inter, rw, gs)
            y_nat_m = backend.swiglu_mlp(x, w1q, w1s, w2q, w2s, hidden, inter, rw, gs)
            self.assertLess(_max_abs_diff_2d(y_ref_m, y_nat_m), 2e-4)

            if np is not None:
                xf16 = np.asarray(x, dtype=np.float16)
                w1q_n, w1s_n = pack_rowmajor_u4b8(np.asarray(w1, dtype=np.float32), group_size=gs)
                w2q_n, w2s_n = pack_rowmajor_u4b8(np.asarray(w2, dtype=np.float32), group_size=gs)
                rw_n = np.asarray(rw, dtype=np.float32)
                yr_n = reference_w4a16_swiglu_mlp(xf16, w1q_n, w1s_n, w2q_n, w2s_n, hidden, inter, rw_n, gs)
                yn_n = backend.swiglu_mlp(xf16, w1q_n, w1s_n, w2q_n, w2s_n, hidden, inter, rw_n, gs)
                self.assertEqual(yn_n.dtype, np.float16)
                err_f16 = float(np.max(np.abs(yr_n.astype(np.float32) - yn_n.astype(np.float32))))
                self.assertLess(err_f16, 2e-2)

            if torch is not None:
                xt16 = torch.tensor(x, dtype=torch.float16)
                w1q_t, w1s_t = pack_rowmajor_u4b8(torch.tensor(w1, dtype=torch.float32), group_size=gs)
                w2q_t, w2s_t = pack_rowmajor_u4b8(torch.tensor(w2, dtype=torch.float32), group_size=gs)
                rw_t = torch.tensor(rw, dtype=torch.float32)
                yr_t = reference_w4a16_swiglu_mlp(xt16, w1q_t, w1s_t, w2q_t, w2s_t, hidden, inter, rw_t, gs)
                yn_t = backend.swiglu_mlp(xt16, w1q_t, w1s_t, w2q_t, w2s_t, hidden, inter, rw_t, gs)
                self.assertEqual(yn_t.dtype, torch.float16)
                err_t16 = (yr_t.float() - yn_t.float()).abs().max().item()
                self.assertLess(err_t16, 2e-2)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_torch_u4b8_pack_dequant_and_reference_parity(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(99)
        for t_rows, h, inter, gs in ((1, 128, 64, 128), (4, 96, 48, 32), (17, 37, 19, 16)):
            w1 = torch.randn((2 * inter, h), dtype=torch.float32, generator=gen) * 0.25
            w2 = torch.randn((h, inter), dtype=torch.float32, generator=gen) * 0.25
            w1q, w1s = pack_rowmajor_u4b8(w1, group_size=gs)
            w2q, w2s = pack_rowmajor_u4b8(w2, group_size=gs)
            x32 = torch.randn((t_rows, h), dtype=torch.float32, generator=gen) * 0.3
            x16 = x32.half()
            rw = torch.rand((t_rows,), dtype=torch.float32, generator=gen)
            y32 = reference_w4a16_swiglu_mlp(x32, w1q, w1s, w2q, w2s, h, inter, rw, gs)
            y16 = reference_w4a16_swiglu_mlp(x16, w1q, w1s, w2q, w2s, h, inter, rw, gs)
            self.assertEqual(y32.shape, (t_rows, h))
            self.assertEqual(y16.dtype, torch.float16)
            self.assertLess((y32 - y16.float()).abs().max().item(), 2e-2)


class TestMarlinP2pBackendToggle(unittest.TestCase):
    def test_validate_p2p_backend(self) -> None:
        self.assertEqual(VALID_P2P_BACKENDS, ("sm_kernel", "ce_async"))
        self.assertEqual(validate_p2p_backend("sm_kernel"), "sm_kernel")
        self.assertEqual(validate_p2p_backend("ce_async"), "ce_async")
        with self.assertRaises(ValueError):
            validate_p2p_backend("nccl_magic")

    def test_build_ce_async_p2p_copy_plan(self) -> None:
        plan = ExpertRoutePlanC()
        plan.world_size = 2
        plan.num_experts = 16
        plan.foreign_used[0] = 1
        plan.foreign_expert_id[0][0] = 11  # owner rank 1, local eid 3
        plan.foreign_src_rank[0][0] = 1

        plan.foreign_used[1] = 2
        plan.foreign_expert_id[1][0] = 0   # owner rank 0, local eid 0
        plan.foreign_src_rank[1][0] = 0
        plan.foreign_expert_id[1][1] = 5   # owner rank 0, local eid 5 (test -1 fallback)
        plan.foreign_src_rank[1][1] = -1

        ops = build_ce_async_p2p_copy_plan(plan, world_size=2, experts_per_rank=8)
        self.assertEqual(ops, [(1, 3, 0, 0), (0, 0, 1, 0), (0, 5, 1, 1)])

        # Out-of-range expert ID raises ValueError
        plan.foreign_expert_id[0][0] = 99
        with self.assertRaises(ValueError):
            build_ce_async_p2p_copy_plan(plan, world_size=2, experts_per_rank=8)


class TestRealDataCeilingGates(unittest.TestCase):
    def test_gate_self_test_api_and_cli(self) -> None:
        res = gates.run_self_test(verbose=False)
        self.assertEqual(res["status"], "PASS")
        self.assertAlmostEqual(res["checks"]["w2_footprint_math"]["qwen38_w2_75pct_gib"], 25.06, places=2)
        self.assertAlmostEqual(res["checks"]["w2_footprint_math"]["ds41_w2_pcie_speedup"], 1.94, places=2)
        self.assertAlmostEqual(res["checks"]["w2_footprint_math"]["ds41_w158_pcie_speedup"], 2.39, places=2)

        script = str(_SCRIPTS_ROOT / "gate_real_data_ceilings.py")
        for extra in (["self-test"], ["--mode", "self-test"]):
            proc = subprocess.run(
                [sys.executable, "-B", script, *extra],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["status"], "PASS")

    def test_lfu_trace_and_spec_ev_tau_file_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ta = Path(td) / "dom_a.json"
            tb = Path(td) / "dom_b.jsonl"
            out_lfu = Path(td) / "lfu.json"
            ta.write_text(json.dumps([[0, 1, 10 + (i % 3)] for i in range(40)]), encoding="utf-8")
            tb.write_text(
                "\n".join(json.dumps({"topk_ids": [0, 1, 20 + (i % 3)]}) for i in range(40)),
                encoding="utf-8",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                rc = gates.main([
                    "lfu-trace",
                    "--trace", str(ta),
                    "--trace-b", str(tb),
                    "--num-experts", "32",
                    "--num-hot", "4",
                    "--num-cache-slots", "4",
                    "--tokens-per-step", "2",
                    "--json-out", str(out_lfu),
                ])
            self.assertEqual(rc, 0)
            rep = json.loads(out_lfu.read_text(encoding="utf-8"))
            self.assertEqual(set(rep["regimes"].keys()), {"stationary", "domain_shift", "interleaved"})

            # Test binary int32 trace loader & spec-ev-tau subcommand
            tbin = Path(td) / "trace.bin"
            flat = [e for i in range(48) for e in (0, 1, 8 + (i % 5))]
            tbin.write_bytes(struct.pack(f"<{len(flat)}i", *flat))
            out_sp = Path(td) / "spec.json"
            with contextlib.redirect_stdout(io.StringIO()):
                rc2 = gates.main([
                    "spec-ev-tau",
                    "--trace", str(tbin),
                    "--top-k", "3",
                    "--num-experts", "32",
                    "--num-hot", "4",
                    "--max-b", "8",
                    "--json-out", str(out_sp),
                ])
            self.assertEqual(rc2, 0)
            sp = json.loads(out_sp.read_text(encoding="utf-8"))
            self.assertEqual(len(sp["curve"]), 8)
            self.assertAlmostEqual(sp["curve"][0]["union_ratio_uB"], 1.0, places=4)

    def test_w2_and_kv_budget_cli_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_w2 = Path(td) / "w2.json"
            out_kv = Path(td) / "kv.json"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(gates.main(["w2-cold-tail", "--json-out", str(out_w2)]), 0)
                self.assertEqual(gates.main(["kv-fp4-vcenter", "--json-out", str(out_kv)]), 0)
            w2_rep = json.loads(out_w2.read_text(encoding="utf-8"))
            kv_rep = json.loads(out_kv.read_text(encoding="utf-8"))
            self.assertGreater(len(w2_rep["footprint_table"]), 0)
            self.assertGreater(len(kv_rep["bit_budgets"]), 0)

    def test_solve_breakeven_tau_boundary_cases(self) -> None:
        self.assertEqual(gates.solve_breakeven_tau(0.5, draft_len=4, draft_cost_ratio=0.0, fixed_cost_frac=0.0), 0.0)
        self.assertIsNone(gates.solve_breakeven_tau(10.0, draft_len=2, draft_cost_ratio=0.1, fixed_cost_frac=0.1))
        tau = gates.solve_breakeven_tau(2.0, draft_len=4, draft_cost_ratio=0.05, fixed_cost_frac=0.15)
        self.assertIsNotNone(tau)
        assert tau is not None
        self.assertGreater(tau, 0.0)
        self.assertLess(tau, 1.0)
        cost = 4 * 0.05 + 0.15 + 0.85 * 2.0
        self.assertAlmostEqual(gates.expected_accepted_tokens(tau, 4), cost, places=6)

    @unittest.skipIf(np is None, "numpy not installed")
    def test_numpy_gate_paths(self) -> None:
        rng = np.random.default_rng(55)
        w = rng.standard_normal((256, 128)).astype(np.float32) * 0.04
        _, m4 = gates.quant_dequant_weight_flat(w, "W4A16_sym_g128")
        _, m2 = gates.quant_dequant_weight_flat(w, "W2A16_sym_g128")
        _, m15 = gates.quant_dequant_weight_flat(w, "W1.58A16_5trit_g128")
        self.assertGreater(m4["sqnr_db"], m2["sqnr_db"])
        self.assertGreater(m2["sqnr_db"], m15["sqnr_db"])

        q = rng.standard_normal((8, 64)) * 0.4
        k = rng.standard_normal((64, 64)) * 0.3
        bias = np.linspace(-6.0, 6.0, 64)[None, :]
        v = bias + rng.standard_normal((64, 64)) * 0.2
        res = gates.evaluate_kv_vcenter_gate(q, k, v)
        self.assertLess(res["v_center_softmax_invariance_max_err"], 1e-12)
        self.assertGreater(res["fp4_vcenter_sqnr_gain_db"], 8.0)

        x_adv = np.concatenate([np.full((2, 16), 100.0), np.full((2, 16), -100.0)], axis=1).astype(np.float32)
        w_adv = np.full((3, 32), 50.0, dtype=np.float32)
        chk = gates.check_fp16_accum_safety(x_adv, w_adv, tile_k=16)
        self.assertTrue(chk["overflow_detected"])
        self.assertFalse(chk["fp16_accum_safe"])


if __name__ == "__main__":
    unittest.main()
