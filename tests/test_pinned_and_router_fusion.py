#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for exact-size pinned slab allocation, lossless router fusion,
and bounded %globaltimer + host-abort P2P spin-wait primitives.

Runs cleanly under both `unittest` (`python -B -W error -m unittest -v ...`) and `pytest`,
exercising stdlib/static C++ header checks always and NumPy / PyTorch CPU tests whenever
those packages are installed.
"""

from __future__ import annotations

import gc
import inspect
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch  # type: ignore[import-not-found]
except ImportError:
    torch = None  # type: ignore[assignment]

from volta_moe_lab import pinned_alloc
from volta_moe_lab.option2_hybrid_offload import (
    ColdExpertSlabLayout,
    ContiguousColdExpertSlabPool,
    HybridV100OffloadEngine,
    compute_cold_slab_layout,
)
from volta_moe_lab.pinned_alloc import (
    DEFAULT_PIN_ALIGNMENT_BYTES,
    allocate_aligned_u8_numpy,
    allocate_exact_pinned_tensor,
    concat_exact_pinned,
    estimate_exact_pin_savings,
    next_power_of_two,
    register_aligned_u8_numpy,
    validate_alignment,
)
from volta_moe_lab.router_fusion import (
    MAX_FP32_NORMAL_EXPONENT,
    compute_exact_fp16_exponent,
    fuse_router_and_shared_gate,
    fused_router_gemm,
    try_scale_to_exact_fp16,
)


class _FakeCudart:
    """Deterministic in-memory mock of `cudaHostRegister` / `cudaHostUnregister`."""

    def __init__(self, register_rc: int = 0, unregister_exc: Exception | None = None) -> None:
        self.register_rc = register_rc
        self.unregister_exc = unregister_exc
        self.register_calls: List[Tuple[int, int, int]] = []
        self.unregister_calls: List[int] = []
        self.active_ptrs: set[int] = set()
        self.double_unregisters: List[int] = []

    def cudaHostRegister(self, ptr: int, nbytes: int, flags: int) -> int:  # noqa: N802
        p = int(ptr)
        n = int(nbytes)
        f = int(flags)
        self.register_calls.append((p, n, f))
        if self.register_rc == 0:
            self.active_ptrs.add(p)
        return self.register_rc

    def cudaHostUnregister(self, ptr: int) -> int:  # noqa: N802
        p = int(ptr)
        self.unregister_calls.append(p)
        if p not in self.active_ptrs:
            self.double_unregisters.append(p)
        else:
            self.active_ptrs.remove(p)
        if self.unregister_exc is not None:
            raise self.unregister_exc
        return 0


class TestExactPinAccountingAndHelpers(unittest.TestCase):
    def test_validate_alignment_and_pow2(self) -> None:
        self.assertEqual(DEFAULT_PIN_ALIGNMENT_BYTES, 256)
        self.assertEqual(validate_alignment(1), 1)
        self.assertEqual(validate_alignment(256), 256)
        self.assertEqual(validate_alignment(4096), 4096)
        for bad in (0, -256, 3, 192, 300):
            with self.assertRaises(ValueError):
                validate_alignment(bad)

        self.assertEqual(next_power_of_two(0), 0)
        self.assertEqual(next_power_of_two(1), 1)
        self.assertEqual(next_power_of_two(2), 2)
        self.assertEqual(next_power_of_two(3), 4)
        self.assertEqual(next_power_of_two(256), 256)
        self.assertEqual(next_power_of_two(257), 512)
        with self.assertRaises(ValueError):
            next_power_of_two(-1)

    def test_non_power_of_two_locked_ram_savings(self) -> None:
        gib = 1024**3
        acc9 = estimate_exact_pin_savings(9 * gib)
        self.assertEqual(acc9.requested_bytes, 9 * gib)
        self.assertEqual(acc9.registered_bytes, 9 * gib)
        self.assertEqual(acc9.overalloc_bytes, 9 * gib + 255)
        self.assertEqual(acc9.pow2_rounded_bytes, 16 * gib)
        self.assertEqual(acc9.saved_locked_bytes, 7 * gib)
        self.assertAlmostEqual(acc9.saved_fraction, 7.0 / 16.0, places=12)

        acc17 = estimate_exact_pin_savings(17 * gib)
        self.assertEqual(acc17.pow2_rounded_bytes, 32 * gib)
        self.assertEqual(acc17.saved_locked_bytes, 15 * gib)
        self.assertGreater(acc17.saved_fraction, 0.46)

        acc8 = estimate_exact_pin_savings(8 * gib)
        self.assertEqual(acc8.pow2_rounded_bytes, 8 * gib)
        self.assertEqual(acc8.saved_locked_bytes, 0)
        self.assertEqual(acc8.saved_fraction, 0.0)

        acc0 = estimate_exact_pin_savings(0)
        self.assertEqual(acc0.overalloc_bytes, 0)
        self.assertEqual(acc0.registered_bytes, 0)
        self.assertEqual(acc0.saved_locked_bytes, 0)

        with self.assertRaises(ValueError):
            estimate_exact_pin_savings(-10)

    def test_candidate_cudart_names_per_platform(self) -> None:
        self.assertEqual(pinned_alloc._POSIX_CUDART_CANDIDATES[0], "libcudart.so.12")
        self.assertTrue(
            any(n.startswith("cudart64_") and n.endswith(".dll") for n in pinned_alloc._WINDOWS_CUDART_CANDIDATES)
        )


@unittest.skipIf(np is None, "numpy not installed")
class TestExactPinnedNumpy(unittest.TestCase):
    def test_aligned_u8_numpy_multiple_sizes_and_alignments(self) -> None:
        for align in (64, 256, 512, 4096):
            for nbytes in (1, 17, 255, 256, 257, 4097, 65539):
                arr, owner, raw, ptr, overalloc = allocate_aligned_u8_numpy(
                    nbytes, alignment=align, zero=True
                )
                self.assertEqual(ptr % align, 0)
                self.assertEqual(int(arr.ctypes.data), ptr)
                self.assertEqual(arr.nbytes, nbytes)
                self.assertEqual(overalloc, nbytes + align - 1)
                self.assertTrue(arr.flags.c_contiguous)
                self.assertTrue(arr.flags.writeable)
                self.assertIs(arr.base, owner)
                self.assertEqual(int(arr.sum()), 0)
                arr[0] = 0xAB
                self.assertEqual(int(arr[0]), 0xAB)
                arr[-1] = 0xCD
                self.assertEqual(int(arr[-1]), 0xCD)
                if nbytes > 1:
                    self.assertEqual(int(arr[0]), 0xAB)
                del arr, owner, raw

    def test_register_and_one_shot_finalize_no_double_free(self) -> None:
        fake = _FakeCudart()
        nbytes = 9 * 1024 + 13  # non-power-of-two size
        arr, fin, info = register_aligned_u8_numpy(nbytes, alignment=256, cudart=fake)
        self.assertIsNotNone(fin)
        assert fin is not None
        self.assertTrue(fin.alive)
        self.assertEqual(info.method, "cuda_host_register")
        self.assertEqual(info.registered_bytes, nbytes)
        self.assertEqual(info.pow2_rounded_bytes, 16 * 1024)
        self.assertEqual(info.saved_locked_bytes, 16 * 1024 - nbytes)
        self.assertEqual(info.data_ptr % 256, 0)
        self.assertEqual(fake.register_calls, [(info.data_ptr, nbytes, 0)])
        self.assertEqual(fake.unregister_calls, [])

        # Calling finalizer explicitly unregisters once while backing memory stays readable.
        arr[0] = 77
        fin()
        self.assertFalse(fin.alive)
        self.assertEqual(fake.unregister_calls, [info.data_ptr])
        self.assertEqual(int(arr[0]), 77)
        # Second explicit call is a no-op.
        fin()
        self.assertEqual(fake.unregister_calls, [info.data_ptr])

        # Dropping array does NOT trigger a duplicate unregister.
        del arr
        gc.collect()
        self.assertEqual(fake.unregister_calls, [info.data_ptr])
        self.assertEqual(fake.double_unregisters, [])
        self.assertEqual(fake.active_ptrs, set())

    def test_register_failure_never_unregisters(self) -> None:
        fake = _FakeCudart(register_rc=2)
        with self.assertRaises(RuntimeError):
            register_aligned_u8_numpy(4096, cudart=fake)
        gc.collect()
        self.assertEqual(len(fake.register_calls), 1)
        self.assertEqual(fake.unregister_calls, [])


@unittest.skipIf(torch is None or np is None, "torch and numpy required")
class TestExactPinnedTorchAndSlabPool(unittest.TestCase):
    def test_zero_copy_alignment_non_rounding_and_view_lifetime(self) -> None:
        fake = _FakeCudart()
        # 9 * 4096 = 36864 bytes -> pow2 would be 65536 (saves 28672 = 43.75%)
        t, info = allocate_exact_pinned_tensor(
            (9, 4096),
            dtype=torch.uint8,
            alignment=256,
            cudart=fake,
            return_info=True,
        )
        self.assertEqual(info.method, "cuda_host_register")
        self.assertTrue(info.is_pinned)
        self.assertTrue(info.is_exact_pinned)
        self.assertEqual(info.requested_bytes, 36864)
        self.assertEqual(info.registered_bytes, 36864)
        self.assertEqual(info.overalloc_bytes, 36864 + 255)
        self.assertEqual(info.pow2_rounded_bytes, 65536)
        self.assertEqual(info.saved_locked_bytes, 28672)
        self.assertEqual(t.data_ptr(), info.data_ptr)
        self.assertEqual(t.data_ptr() % 256, 0)
        self.assertEqual(fake.register_calls, [(info.data_ptr, 36864, 0)])
        self.assertEqual(fake.unregister_calls, [])

        # Take a derived typed strided view, write through it, then drop original tensor.
        t.fill_(0)
        view_i32 = t[:, :256].view(torch.int32)
        view_i32[3, 5] = 0x13572468
        self.assertEqual(int(t[3, 20 : 24].view(torch.int32).item()), 0x13572468)

        del t
        gc.collect()
        self.assertEqual(fake.unregister_calls, [], "must stay registered while view is alive")
        self.assertEqual(int(view_i32[3, 5].item()), 0x13572468)

        del view_i32
        gc.collect()
        self.assertEqual(fake.unregister_calls, [info.data_ptr])
        self.assertEqual(fake.double_unregisters, [])
        self.assertEqual(fake.active_ptrs, set())

    def test_multiple_dtypes_including_bfloat16_and_empty(self) -> None:
        fake = _FakeCudart()
        ptrs = []
        for dt in (torch.uint8, torch.int32, torch.float16, torch.bfloat16, torch.float32):
            t, info = allocate_exact_pinned_tensor(
                (5, 37), dtype=dt, alignment=256, zero=True, cudart=fake, return_info=True
            )
            self.assertEqual(t.dtype, dt)
            self.assertEqual(tuple(t.shape), (5, 37))
            self.assertTrue(t.is_contiguous())
            self.assertEqual(t.data_ptr() % 256, 0)
            self.assertEqual(info.registered_bytes, 5 * 37 * t.element_size())
            self.assertEqual(float(t.to(torch.float32).abs().max().item()), 0.0)
            ptrs.append(info.data_ptr)
            del t
        gc.collect()
        self.assertEqual(len(fake.register_calls), 5)
        self.assertEqual(sorted(fake.unregister_calls), sorted(ptrs))
        self.assertEqual(fake.double_unregisters, [])

        # Empty tensor skips cudaHostRegister completely.
        t_empty, info_empty = allocate_exact_pinned_tensor(
            (0, 256), dtype=torch.float16, cudart=fake, return_info=True
        )
        self.assertEqual(info_empty.method, "empty")
        self.assertEqual(info_empty.registered_bytes, 0)
        self.assertEqual(len(fake.register_calls), 5)
        del t_empty

    def test_unregister_exception_suppressed_in_finalizer(self) -> None:
        fake = _FakeCudart(unregister_exc=OSError("cudart unloading"))
        t = allocate_exact_pinned_tensor((1024,), dtype=torch.uint8, cudart=fake)
        del t
        gc.collect()
        self.assertEqual(len(fake.unregister_calls), 1)
        self.assertEqual(fake.double_unregisters, [])

    def test_fallback_to_torch_pin_memory_and_pageable(self) -> None:
        fake_fail = _FakeCudart(register_rc=2)  # cudaErrorMemoryAllocation / ulimit -l
        real_empty = torch.empty
        pin_calls: List[Tuple[Tuple[int, ...], bool]] = []

        def _mock_empty(*args, **kwargs):
            if kwargs.get("pin_memory", False):
                shape = tuple(args[0])
                pin_calls.append((shape, True))
                kwargs_no_pin = dict(kwargs)
                kwargs_no_pin.pop("pin_memory")
                return real_empty(*args, **kwargs_no_pin)
            return real_empty(*args, **kwargs)

        with mock.patch.object(torch, "empty", side_effect=_mock_empty):
            t, info = allocate_exact_pinned_tensor(
                (3, 1024),
                dtype=torch.uint8,
                cudart=fake_fail,
                fallback_to_torch_pin=True,
                return_info=True,
            )
        self.assertEqual(info.method, "torch_pin_memory")
        self.assertTrue(info.is_pinned)
        self.assertFalse(info.is_exact_pinned)
        self.assertEqual(info.register_error, 2)
        self.assertEqual(info.fallback_reason, "cudaHostRegister_error_2")
        self.assertEqual(pin_calls, [((3, 1024), True)])
        self.assertEqual(fake_fail.unregister_calls, [])
        del t

        # When torch pin_memory=True also fails (e.g. CPU-only build), fall back to aligned pageable.
        def _fail_pin_empty(*args, **kwargs):
            if kwargs.get("pin_memory", False):
                raise RuntimeError("CUDA unavailable")
            return real_empty(*args, **kwargs)

        with mock.patch.object(torch, "empty", side_effect=_fail_pin_empty):
            t2, info2 = allocate_exact_pinned_tensor(
                (3, 1024),
                dtype=torch.uint8,
                cudart=fake_fail,
                fallback_to_torch_pin=True,
                allow_pageable_fallback=True,
                return_info=True,
            )
            self.assertEqual(info2.method, "pageable_aligned")
            self.assertFalse(info2.is_pinned)
            self.assertFalse(info2.is_exact_pinned)
            self.assertEqual(t2.data_ptr() % 256, 0)
            self.assertEqual(info2.register_error, 2)

            # Opt-out exact_pin=False raises when allow_pageable_fallback=False.
            with self.assertRaises(RuntimeError):
                allocate_exact_pinned_tensor(
                    (3, 1024),
                    dtype=torch.uint8,
                    cudart=fake_fail,
                    exact_pin=False,
                    allow_pageable_fallback=False,
                )

            # Disabling all fallbacks raises RuntimeError on register failure.
            with self.assertRaises(RuntimeError):
                allocate_exact_pinned_tensor(
                    (3, 1024),
                    dtype=torch.uint8,
                    cudart=fake_fail,
                    fallback_to_torch_pin=False,
                    allow_pageable_fallback=False,
                )

    def test_cudart_unavailable_and_opt_out(self) -> None:
        real_empty = torch.empty
        seen_pin = []

        def _mock_empty(*args, **kwargs):
            if kwargs.get("pin_memory", False):
                seen_pin.append(True)
                kw = dict(kwargs)
                kw.pop("pin_memory")
                return real_empty(*args, **kw)
            return real_empty(*args, **kwargs)

        with (
            mock.patch.object(pinned_alloc, "load_cudart", return_value=None),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch, "empty", side_effect=_mock_empty),
        ):
            _, info = allocate_exact_pinned_tensor((512,), return_info=True)
        self.assertEqual(info.method, "torch_pin_memory")
        self.assertEqual(info.fallback_reason, "cudart_unavailable")
        self.assertEqual(len(seen_pin), 1)

        fake = _FakeCudart()
        with mock.patch.object(torch, "empty", side_effect=_mock_empty):
            _, info_opt = allocate_exact_pinned_tensor(
                (512,), exact_pin=False, cudart=fake, return_info=True
            )
        self.assertEqual(info_opt.method, "torch_pin_memory")
        self.assertEqual(info_opt.fallback_reason, "exact_pin_disabled")
        self.assertEqual(fake.register_calls, [])

    def test_concat_exact_pinned(self) -> None:
        fake = _FakeCudart()
        parts = [torch.arange(i * 12, (i + 1) * 12, dtype=torch.int32).reshape(3, 4) for i in range(3)]
        dst, info = concat_exact_pinned(parts, dim=0, alignment=256, cudart=fake, return_info=True)
        self.assertEqual(info.method, "cuda_host_register")
        self.assertEqual(info.registered_bytes, 9 * 4 * 4)
        self.assertEqual(dst.data_ptr() % 256, 0)
        self.assertTrue(torch.equal(dst, torch.cat(parts, dim=0)))
        ptr = info.data_ptr
        del dst
        gc.collect()
        self.assertEqual(fake.unregister_calls, [ptr])
        self.assertEqual(fake.double_unregisters, [])

    def test_contiguous_slab_pool_exact_pin_wiring_and_cpu_fallback(self) -> None:
        ly = compute_cold_slab_layout(hidden=128, intermediate=128, group_size=64, alignment=256)
        fake = _FakeCudart()
        num_exp = 5
        expected_bytes = num_exp * ly.slab_bytes
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(pinned_alloc, "load_cudart", return_value=fake),
        ):
            pool = ContiguousColdExpertSlabPool(num_exp, ly, device="cpu", pin_memory=True)

        self.assertTrue(pool.exact_pin)
        self.assertIsNotNone(pool.pin_info)
        assert pool.pin_info is not None
        self.assertEqual(pool.pin_info.method, "cuda_host_register")
        self.assertEqual(pool.pin_info.registered_bytes, expected_bytes)
        self.assertEqual(pool.slabs.data_ptr() % 256, 0)
        for e in range(num_exp):
            for v in pool.expert_views(e):
                self.assertEqual(v.data_ptr() % 256, 0)
        del v

        # Stacked strided views keep the exact-pinned registration alive past pool deletion.
        views = pool.as_stacked_strided_views()
        ptr = pool.pin_info.data_ptr
        del pool
        gc.collect()
        self.assertEqual(fake.unregister_calls, [])
        del views
        gc.collect()
        self.assertEqual(fake.unregister_calls, [ptr])
        self.assertEqual(fake.double_unregisters, [])

        # CPU-only path (no CUDA) falls back cleanly to 256B-aligned pageable with zero warnings.
        real_empty = torch.empty

        def _no_cuda_empty(*args, **kwargs):
            if kwargs.get("pin_memory", False):
                raise RuntimeError("No CUDA device")
            return real_empty(*args, **kwargs)

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch.object(torch, "empty", side_effect=_no_cuda_empty),
        ):
            cpu_pool = ContiguousColdExpertSlabPool(3, ly, device="cpu", pin_memory=True)
        assert cpu_pool.pin_info is not None
        self.assertEqual(cpu_pool.pin_info.method, "pageable_aligned")
        self.assertFalse(cpu_pool.pin_info.is_pinned)
        self.assertEqual(cpu_pool.slabs.data_ptr() % 256, 0)

    def test_hybrid_engine_exact_pin_signature_and_transient_buffers(self) -> None:
        sig = inspect.signature(HybridV100OffloadEngine.__init__)
        self.assertIn("exact_pin", sig.parameters)
        self.assertIs(sig.parameters["exact_pin"].default, True)

        src = (_PY_ROOT / "volta_moe_lab" / "option2_hybrid_offload.py").read_text(encoding="utf-8")
        self.assertIn("concat_exact_pinned(", src)
        self.assertIn("exact_pin=self.exact_pin", src)
        # Transient per-forward tiny activation buffers stay on cached pin_memory=True.
        self.assertIn(
            "x_cpu_pinned = torch.empty((t_cpu, self.hidden), dtype=x_cold.dtype, pin_memory=True)",
            src,
        )
        self.assertIn(
            "w_cpu_pinned = torch.empty((t_cpu,), dtype=torch.float32, pin_memory=True)",
            src,
        )


class TestRouterFusionExponentMath(unittest.TestCase):
    def test_exact_exponent_formula_and_edges(self) -> None:
        self.assertEqual(compute_exact_fp16_exponent(0.0), 0)
        self.assertEqual(compute_exact_fp16_exponent(1.0), 15)
        self.assertEqual(compute_exact_fp16_exponent(32768.0), 0)
        self.assertEqual(compute_exact_fp16_exponent(65536.0), -1)
        self.assertEqual(compute_exact_fp16_exponent(0.5), 16)
        self.assertEqual(compute_exact_fp16_exponent(1.5), 14)
        self.assertEqual(compute_exact_fp16_exponent(1.9921875), 14)
        self.assertEqual(compute_exact_fp16_exponent(math.ldexp(1.0, -133)), 148)

        for exp in range(-120, 120, 7):
            for mant in (1.0, 1.0 + 2.0**-7, 1.25, 1.5, 2.0 - 2.0**-7, 2.0 - 2.0**-23):
                val = math.ldexp(mant, exp)
                e = compute_exact_fp16_exponent(val)
                ref = int(math.floor(math.log2(32768.0 / val)))
                self.assertEqual(e, ref, f"mismatch for val={val!r}")
                scaled = math.ldexp(val, e)
                self.assertGreater(scaled, 16384.0)
                self.assertLessEqual(scaled, 32768.0)

        for bad in (-1.0, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                compute_exact_fp16_exponent(bad)


@unittest.skipIf(torch is None, "torch not installed")
class TestRouterFusionTorch(unittest.TestCase):
    def test_bf16_exact_pass_and_bit_exact_proof(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(42)
        for scale_mag in (1e-20, 1e-4, 0.03, 1.0, 250.0, 1e6):
            w_r = (torch.randn((64, 128), dtype=torch.float32, generator=gen) * scale_mag).to(
                torch.bfloat16
            )
            w_s = (torch.randn((1, 128), dtype=torch.float32, generator=gen) * scale_mag).to(
                torch.bfloat16
            )
            # Clamp tiny tail elements into normal BF16-to-FP16 dynamic range (~2^29 span)
            # so this test deterministically exercises the exact-pass regime.
            max_abs = float(torch.cat([w_r, w_s], dim=0).abs().max().item())
            floor_cut = max_abs * (2.0**-24)
            w_r = torch.where(w_r.abs() < floor_cut, torch.zeros_like(w_r), w_r)
            w_s = torch.where(w_s.abs() < floor_cut, torch.zeros_like(w_s), w_s)

            fused = fuse_router_and_shared_gate(w_r, w_s)
            self.assertTrue(fused.is_exact, f"expected exact for scale_mag={scale_mag}")
            self.assertIsNone(fused.fallback_reason)
            self.assertIsNotNone(fused.weight_fp16)
            assert fused.weight_fp16 is not None
            self.assertEqual(fused.weight_fp16.dtype, torch.float16)
            self.assertTrue(fused.weight_fp16.is_contiguous())
            self.assertEqual(tuple(fused.weight_fp16.shape), (65, 128))
            self.assertEqual(fused.fused_rows, 65)
            self.assertTrue(fused.has_shared_gate)
            self.assertEqual(fused.inv_scale, math.ldexp(1.0, -fused.exponent))
            self.assertAlmostEqual(fused.scale * fused.inv_scale, 1.0, places=15)

            w_cat = torch.cat([w_r, w_s], dim=0)
            w_scaled = w_cat * torch.tensor(fused.scale, dtype=torch.bfloat16)
            self.assertTrue(torch.equal(w_scaled.to(torch.float16).to(w_cat.dtype), w_scaled))
            self.assertTrue(torch.equal(fused.weight_fp16, w_scaled.to(torch.float16)))
            self.assertTrue(
                torch.equal(fused.weight_fp16.to(torch.float32) * fused.inv_scale, w_cat.to(torch.float32))
            )

    def test_router_only_without_shared_gate(self) -> None:
        w_r = torch.tensor([[0.25, -0.5, 0.125, 1.0], [-0.75, 0.0, 0.5, -0.25]], dtype=torch.bfloat16)
        fused = fuse_router_and_shared_gate(w_r)
        self.assertTrue(fused.is_exact)
        self.assertFalse(fused.has_shared_gate)
        self.assertEqual(fused.fused_rows, 2)
        self.assertEqual(fused.exponent, 15)
        self.assertEqual(fused.inv_scale, 2.0**-15)
        x = torch.tensor([[2.0, -4.0, 8.0, 1.0]], dtype=torch.float16)
        r_out, s_out = fused_router_gemm(x, fused)
        self.assertIsNone(s_out)
        ref = torch.mm(x.to(torch.float32), w_r.to(torch.float32).t())
        self.assertTrue(torch.equal(r_out, ref))

    def test_fp32_exact_vs_non_exact_mantissa(self) -> None:
        w_bf16 = torch.tensor([[0.5, -0.25, 0.75, 0.125]], dtype=torch.bfloat16)
        fused_ok = fuse_router_and_shared_gate(w_bf16.to(torch.float32))
        self.assertTrue(fused_ok.is_exact)

        # Full 23-bit FP32 mantissa cannot fit losslessly in 10-bit FP16 mantissa.
        w_f32_full = torch.tensor([[1.0, 1.0 + 2.0**-20, -0.5, 0.25]], dtype=torch.float32)
        fused_bad = fuse_router_and_shared_gate(w_f32_full)
        self.assertFalse(fused_bad.is_exact)
        self.assertIsNone(fused_bad.weight_fp16)
        self.assertEqual(fused_bad.fallback_reason, "fp16_not_bit_exact")

    def test_wide_dynamic_range_fail_closed_rejections(self) -> None:
        # 1) Subnormal mantissa truncation in FP16:
        #    max_abs = 1.0 => e = 15. (1 + 2^-7) * 2^-35 * 2^15 = (1 + 2^-7) * 2^-20,
        #    which needs 2^-27 step while FP16 smallest subnormal step is 2^-24.
        tiny_sub = torch.tensor(1.0 + 2.0**-7, dtype=torch.bfloat16) * torch.tensor(
            2.0**-35, dtype=torch.bfloat16
        )
        w_sub = torch.tensor([[1.0, float(tiny_sub), 0.0, -0.5]], dtype=torch.bfloat16)
        f_sub = fuse_router_and_shared_gate(w_sub)
        self.assertFalse(f_sub.is_exact)
        self.assertIsNone(f_sub.weight_fp16)
        self.assertEqual(f_sub.fallback_reason, "fp16_not_bit_exact")

        # 2) Extreme dynamic range causing silent underflow during `w * 2^e` in BF16:
        #    max_abs = 2^120 => e = -105; 2^-30 * 2^-105 = 2^-135 -> 0.0 in BF16!
        w_uf = torch.tensor([[2.0**120, 2.0**-30, 0.0, 0.0]], dtype=torch.bfloat16)
        f_uf = fuse_router_and_shared_gate(w_uf)
        self.assertFalse(f_uf.is_exact)
        self.assertEqual(f_uf.fallback_reason, "scale_roundtrip_not_bit_exact")

        # 3) Each tensor exact alone, but joint [router; shared_gate] spans too wide a range.
        w_r = torch.tensor([[2.0**-20, -2.0**-20, 2.0**-21, 0.0]], dtype=torch.bfloat16)
        w_s = torch.tensor([[2.0**20, 0.0, 0.0, 0.0]], dtype=torch.bfloat16)
        self.assertTrue(fuse_router_and_shared_gate(w_r).is_exact)
        self.assertTrue(fuse_router_and_shared_gate(w_s).is_exact)
        f_joint = fuse_router_and_shared_gate(w_r, w_s)
        self.assertFalse(f_joint.is_exact)
        self.assertIsNone(f_joint.weight_fp16)

        # 4) Exponent outside normal FP32 range (|e| > 126).
        w_tiny_all = torch.tensor([[2.0**-120, 0.0]], dtype=torch.bfloat16)
        self.assertGreater(compute_exact_fp16_exponent(2.0**-120), MAX_FP32_NORMAL_EXPONENT)
        f_exp = fuse_router_and_shared_gate(w_tiny_all)
        self.assertFalse(f_exp.is_exact)
        self.assertEqual(f_exp.fallback_reason, "exponent_out_of_fp32_normal_range")

        # 5) Non-finite values (NaN, +Inf, -Inf) fail closed.
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            w_nf = torch.tensor([[1.0, bad_val]], dtype=torch.bfloat16)
            f_nf = fuse_router_and_shared_gate(w_nf)
            self.assertFalse(f_nf.is_exact)
            self.assertEqual(f_nf.fallback_reason, "non_finite")

        # 6) strict=True raises ValueError on rejection.
        with self.assertRaises(ValueError):
            fuse_router_and_shared_gate(w_sub, strict=True)

    def test_zero_and_empty_tensor_edge_cases(self) -> None:
        w_r0 = torch.zeros((4, 16), dtype=torch.bfloat16)
        w_s0 = torch.zeros((1, 16), dtype=torch.bfloat16)
        w_r0[0, 0] = -0.0
        fused = fuse_router_and_shared_gate(w_r0, w_s0)
        self.assertTrue(fused.is_exact)
        self.assertEqual(fused.exponent, 0)
        self.assertEqual(fused.scale, 1.0)
        self.assertEqual(fused.inv_scale, 1.0)
        assert fused.weight_fp16 is not None
        self.assertEqual(tuple(fused.weight_fp16.shape), (5, 16))
        self.assertTrue(torch.equal(fused.weight_fp16, torch.zeros((5, 16), dtype=torch.float16)))

        x = torch.randn((3, 16), dtype=torch.float16)
        r_out, s_out = fused_router_gemm(x, fused)
        assert s_out is not None
        self.assertTrue(torch.equal(r_out, torch.zeros((3, 4), dtype=torch.float32)))
        self.assertTrue(torch.equal(s_out, torch.zeros((3, 1), dtype=torch.float32)))

        # Empty matrix edge case
        w_empty = torch.empty((0, 8), dtype=torch.bfloat16)
        f_empty = fuse_router_and_shared_gate(w_empty)
        self.assertTrue(f_empty.is_exact)
        assert f_empty.weight_fp16 is not None
        self.assertEqual(tuple(f_empty.weight_fp16.shape), (0, 8))

    def test_fused_gemm_exact_match_vs_separate_fp32_matmuls(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(77)
        # Dyadic small-integer weights + activations => zero rounding error, literal torch.equal!
        w_r_int = torch.randint(-8, 9, (16, 64), generator=gen).to(torch.bfloat16) * torch.tensor(
            2.0**-6, dtype=torch.bfloat16
        )
        w_s_int = torch.randint(-8, 9, (1, 64), generator=gen).to(torch.bfloat16) * torch.tensor(
            2.0**-6, dtype=torch.bfloat16
        )
        x_int = torch.randint(-8, 9, (2, 5, 64), generator=gen).to(torch.float16) * 0.5
        fused = fuse_router_and_shared_gate(w_r_int, w_s_int)
        self.assertTrue(fused.is_exact)
        # Verify scaled dot product exceeds FP16 max (65504) so FP32 accumulation is truly tested.
        x_big = torch.full((1, 64), 16.0, dtype=torch.float16)
        w_ones = torch.full((4, 64), 1.0, dtype=torch.bfloat16)
        w_s_one = torch.full((1, 64), 1.0, dtype=torch.bfloat16)
        f_big = fuse_router_and_shared_gate(w_ones, w_s_one)
        self.assertEqual(f_big.exponent, 15)  # scaled entries = 32768.0, dot = 32768*16*64 = 3.35e7 >> 65504!
        rb, sb = fused_router_gemm(x_big, f_big)
        assert sb is not None
        self.assertTrue(torch.equal(rb, torch.full((1, 4), 1024.0, dtype=torch.float32)))
        self.assertTrue(torch.equal(sb, torch.full((1, 1), 1024.0, dtype=torch.float32)))

        r_out, s_out = fused_router_gemm(x_int, fused)
        assert s_out is not None
        ref_r = torch.matmul(x_int.to(torch.float32), w_r_int.to(torch.float32).t())
        ref_s = torch.matmul(x_int.to(torch.float32), w_s_int.to(torch.float32).t())
        self.assertEqual(tuple(r_out.shape), (2, 5, 16))
        self.assertEqual(tuple(s_out.shape), (2, 5, 1))
        self.assertTrue(torch.equal(r_out, ref_r))
        self.assertTrue(torch.equal(s_out, ref_s))

        # Realistic random BF16 router + shared gate vs separate FP32 matmuls.
        w_r = (torch.randn((384, 256), generator=gen) * 0.03).to(torch.bfloat16)
        w_s = (torch.randn((1, 256), generator=gen) * 0.03).to(torch.bfloat16)
        max_abs = float(torch.cat([w_r, w_s], dim=0).abs().max().item())
        w_r = torch.where(w_r.abs() < max_abs * (2.0**-24), torch.zeros_like(w_r), w_r)
        w_s = torch.where(w_s.abs() < max_abs * (2.0**-24), torch.zeros_like(w_s), w_s)
        x = (torch.randn((12, 256), generator=gen) * 0.5).to(torch.float16)

        f_rand = fuse_router_and_shared_gate(w_r, w_s)
        self.assertTrue(f_rand.is_exact)
        rr, ss = fused_router_gemm(x, f_rand)
        assert ss is not None
        ref_rr = torch.mm(x.to(torch.float32), w_r.to(torch.float32).t())
        ref_ss = torch.mm(x.to(torch.float32), w_s.to(torch.float32).t())
        # Power-of-two scaling changes zero mantissa bits; only BLAS row-tiling reduction order
        # can ever introduce <= 1e-6 FP32 rounding between N=385 and N=1.
        self.assertLessEqual(float((rr - ref_rr).abs().max().item()), 1e-6)
        self.assertLessEqual(float((ss - ref_ss).abs().max().item()), 1e-6)
        # Against a single concatenated FP32 matmul (same N=385 tiling), match is bit-for-bit!
        ref_cat = torch.mm(x.to(torch.float32), torch.cat([w_r, w_s], dim=0).to(torch.float32).t())
        self.assertTrue(torch.equal(rr, ref_cat[:, :384]))
        self.assertTrue(torch.equal(ss, ref_cat[:, 384:]))

        # Fallback path parity when is_exact=False
        w_r_bad = torch.randn((8, 32), dtype=torch.float32, generator=gen)
        w_s_bad = torch.randn((1, 32), dtype=torch.float32, generator=gen)
        x_bad = torch.randn((4, 32), dtype=torch.float32, generator=gen)
        f_bad = fuse_router_and_shared_gate(w_r_bad, w_s_bad)
        self.assertFalse(f_bad.is_exact)
        rb_bad, sb_bad = fused_router_gemm(x_bad, f_bad)
        assert sb_bad is not None
        self.assertTrue(torch.equal(rb_bad, torch.mm(x_bad, w_r_bad.t())))
        self.assertTrue(torch.equal(sb_bad, torch.mm(x_bad, w_s_bad.t())))

    def test_validation_errors(self) -> None:
        with self.assertRaises(TypeError):
            try_scale_to_exact_fp16(torch.zeros((2, 2), dtype=torch.int32))
        with self.assertRaises(TypeError):
            try_scale_to_exact_fp16(torch.zeros((2, 2), dtype=torch.float64))
        with self.assertRaises(ValueError):
            fuse_router_and_shared_gate(torch.zeros((8,), dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            fuse_router_and_shared_gate(
                torch.zeros((4, 8), dtype=torch.bfloat16),
                torch.zeros((2, 8), dtype=torch.bfloat16),
            )
        with self.assertRaises(ValueError):
            fuse_router_and_shared_gate(
                torch.zeros((4, 8), dtype=torch.bfloat16),
                torch.zeros((1, 16), dtype=torch.bfloat16),
            )
        with self.assertRaises(ValueError):
            fuse_router_and_shared_gate(
                torch.zeros((4, 8), dtype=torch.bfloat16),
                torch.zeros((1, 8), dtype=torch.float32),
            )
        fused = fuse_router_and_shared_gate(torch.zeros((4, 8), dtype=torch.bfloat16))
        with self.assertRaises(ValueError):
            fused_router_gemm(torch.zeros((2, 7), dtype=torch.float16), fused)


class TestSpinWaitHeaderInvariantsAndSyntax(unittest.TestCase):
    _HEADER = _REPO_ROOT / "csrc" / "common" / "volta_sys_primitives.cuh"
    _CALLER_FILES = (
        ("csrc/common/volta_silicon_probe.cu", 1),
        ("csrc/idea2_mini_megamoe/dual_stream_overlap.cuh", 1),
        ("csrc/idea2_mini_megamoe/on_gpu_llep_planner.cuh", 1),
        ("csrc/idea2_mini_megamoe/persistent_split_sm_megamoe.cu", 1),
        ("csrc/idea3_shared_foreign_slots/shared_foreign_slot_pool.cuh", 1),
        ("csrc/idea4_topology_relay/topology_relay_p2p.cuh", 1),
        ("csrc/idea5_decode_p2p_ar/p2p_custom_allreduce_sm70.cu", 3),
    )

    def test_header_primitives_attribution_and_pr1_invariants(self) -> None:
        text = self._HEADER.read_text(encoding="utf-8")
        # Zero CRLF in header
        self.assertNotIn(b"\r\n", self._HEADER.read_bytes())
        # SPDX + Apache-2.0 attribution
        self.assertIn("SPDX-License-Identifier: Apache-2.0", text)
        self.assertIn("Ruleryak/seventy (Apache-2.0)", text)
        # Balanced braces and parentheses
        self.assertEqual(text.count("{"), text.count("}"))
        self.assertEqual(text.count("("), text.count(")"))

        # PR #1 per-TU -rdc=false timeout counter invariants preserved verbatim
        self.assertIn("static __device__ unsigned int g_vml_tu_timeout_count = 0u;", text)
        self.assertIn("__device__ __forceinline__ void volta_record_timeout()", text)
        self.assertIn("volta_tu_get_timeout_count(uint32_t* out)", text)
        self.assertIn("volta_tu_reset_timeout_count()", text)

        # %globaltimer >> 10 helper with properly escaped PTX register `%%globaltimer`
        self.assertIn("#define VML_SPIN_POLL_STRIDE 1024ULL", text)
        self.assertIn("VML_DEFAULT_SPIN_TIMEOUT_US", text)
        self.assertIn('asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));', text)
        self.assertIn("return ns >> 10;", text)
        self.assertIn("volta_spin_deadline_expired_us(", text)
        self.assertIn("(volta_globaltimer_us() - start_us) >= timeout_us", text)

        # Signature retains 3 required params + default timeout_us + default nullptr abort_flag
        sig_match = re.search(
            r"__device__\s+__forceinline__\s+bool\s+volta_spin_wait_ge_u32\s*\(([^)]+)\)",
            text,
            flags=re.MULTILINE,
        )
        self.assertIsNotNone(sig_match)
        assert sig_match is not None
        params = " ".join(sig_match.group(1).split())
        self.assertIn("const uint32_t* ptr", params)
        self.assertIn("uint32_t target", params)
        self.assertIn("uint64_t max_iters", params)
        self.assertIn("uint64_t timeout_us = VML_DEFAULT_SPIN_TIMEOUT_US", params)
        self.assertIn("const volatile uint32_t* abort_flag = nullptr", params)

        # Polled once every VML_SPIN_POLL_STRIDE (1024) iterations
        self.assertIn("(it & (VML_SPIN_POLL_STRIDE - 1ULL)) == 0ULL", text)
        self.assertIn("abort_flag != nullptr", text)

    def test_all_seven_callers_preserve_abi_and_uniform_exits(self) -> None:
        total_calls = 0
        for rel_path, expected_count in self._CALLER_FILES:
            src = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
            calls = re.findall(r"volta_spin_wait_ge_u32\s*\(([^()]+)\)", src)
            self.assertEqual(len(calls), expected_count, f"unexpected call count in {rel_path}")
            total_calls += len(calls)
            for arg_str in calls:
                # Existing callers pass 3 positional arguments (zero ABI churn).
                self.assertEqual(arg_str.count(","), 2, f"unexpected arity in {rel_path}: {arg_str}")
        self.assertEqual(total_calls, 9)

        # Verify PR #1 uniform __syncthreads() exits in multi-thread block callers.
        for rel_path, shared_var in (
            ("csrc/idea2_mini_megamoe/persistent_split_sm_megamoe.cu", "s_slot_ready"),
            ("csrc/idea3_shared_foreign_slots/shared_foreign_slot_pool.cuh", "s_timed_out"),
            ("csrc/idea4_topology_relay/topology_relay_p2p.cuh", "s_slot_ready"),
            ("csrc/idea5_decode_p2p_ar/p2p_custom_allreduce_sm70.cu", "s_timed_out_1"),
            ("csrc/idea5_decode_p2p_ar/p2p_custom_allreduce_sm70.cu", "s_timed_out_2"),
        ):
            src = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
            self.assertIn(shared_var, src)
            self.assertIn("__syncthreads();", src)
            self.assertIn("volta_record_timeout();", src)

    @unittest.skipIf(shutil.which("g++") is None, "g++ not installed")
    def test_header_cxx17_syntax_and_spin_logic_with_stubs(self) -> None:
        # Compile `volta_sys_primitives.cuh` with stubbed CUDA runtime headers under g++ -std=c++17
        # -Wall -Wextra -Werror and execute the CPU-stubbed spin-wait branches (fast path,
        # max_iters=0, abort_flag immediate exit, abort_flag polled only on stride 1024).
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "cuda_fp16.h").write_text("#pragma once\n", encoding="utf-8")
            (tdir / "cuda_runtime.h").write_text(
                "\n".join(
                    [
                        "#pragma once",
                        "#include <stdint.h>",
                        "#include <stddef.h>",
                        "typedef int cudaError_t;",
                        "constexpr cudaError_t cudaSuccess = 0;",
                        "struct int4 { int x, y, z, w; };",
                        "struct dim3_stub { unsigned int x; };",
                        "static dim3_stub threadIdx{0};",
                        "static dim3_stub blockDim{1};",
                        "#define __CUDACC__ 1",
                        "#define __device__",
                        "#define __forceinline__ inline",
                        "static inline void __threadfence_system() {}",
                        "static inline unsigned int atomicAdd(unsigned int* p, unsigned int v) {",
                        "  unsigned int old = *p; *p += v; return old;",
                        "}",
                        "static inline unsigned int atomicAdd_system(unsigned int* p, unsigned int v) {",
                        "  return atomicAdd(p, v);",
                        "}",
                        "template <typename T>",
                        "static inline cudaError_t cudaMemcpyFromSymbol(void* dst, const T& sym, size_t n) {",
                        "  __builtin_memcpy(dst, &sym, n); return cudaSuccess;",
                        "}",
                        "template <typename T>",
                        "static inline cudaError_t cudaMemcpyToSymbol(T& sym, const void* src, size_t n) {",
                        "  __builtin_memcpy(&sym, src, n); return cudaSuccess;",
                        "}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            harness = tdir / "check_spin.cpp"
            harness.write_text(
                "\n".join(
                    [
                        '#include <cassert>',
                        '#include "volta_sys_primitives.cuh"',
                        "int main() {",
                        "  uint32_t flag = 5u;",
                        "  volatile uint32_t abort_zero = 0u;",
                        "  volatile uint32_t abort_one = 1u;",
                        "  // 1) 3-arg legacy call: already satisfied fast path",
                        "  assert(volta_spin_wait_ge_u32(&flag, 5u, 100ULL));",
                        "  // 2) 3-arg legacy call: unsatisfied expires at max_iters",
                        "  assert(!volta_spin_wait_ge_u32(&flag, 6u, 8ULL));",
                        "  // 3) max_iters == 0",
                        "  assert(volta_spin_wait_ge_u32(&flag, 5u, 0ULL));",
                        "  assert(!volta_spin_wait_ge_u32(&flag, 6u, 0ULL));",
                        "  // 4) 4-arg call with timeout_us = 0 (deadline disabled)",
                        "  assert(!volta_spin_wait_ge_u32(&flag, 6u, 16ULL, 0ULL));",
                        "  // 5) 5-arg call with host-mapped abort flag set",
                        "  assert(!volta_spin_wait_ge_u32(&flag, 6u, 10000000ULL, 0ULL, &abort_one));",
                        "  // 6) abort flag set, but target already reached -> fast path returns true",
                        "  assert(volta_spin_wait_ge_u32(&flag, 5u, 10000000ULL, 0ULL, &abort_one));",
                        "  // 7) non-volatile const uint32_t* implicitly converts to const volatile uint32_t*",
                        "  const uint32_t plain_abort = 1u;",
                        "  assert(!volta_spin_wait_ge_u32(&flag, 6u, 10000000ULL, 0ULL, &plain_abort));",
                        "  // 8) abort_zero runs full max_iters",
                        "  assert(!volta_spin_wait_ge_u32(&flag, 6u, 2050ULL, 0ULL, &abort_zero));",
                        "  // 9) per-TU timeout counter round-trip",
                        "  assert(volta_tu_reset_timeout_count() == cudaSuccess);",
                        "  volta_record_timeout();",
                        "  uint32_t cnt = 0u;",
                        "  assert(volta_tu_get_timeout_count(&cnt) == cudaSuccess && cnt == 1u);",
                        "  return 0;",
                        "}",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            exe = tdir / ("check_spin.exe" if sys.platform == "win32" else "check_spin")
            comp = subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{tdir}",
                    f"-I{self._HEADER.parent}",
                    str(harness),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"g++ syntax/compile check failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10, check=False)
            self.assertEqual(run.returncode, 0, f"harness failed: {run.stderr}")


if __name__ == "__main__":
    unittest.main()
