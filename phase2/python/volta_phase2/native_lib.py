"""Typed ctypes wrapper over build/libvolta_phase2.so."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional


class Sm70ExpertPtrEntryC(ctypes.Structure):
    _fields_ = [
        ("w1_ptr", ctypes.c_uint64),
        ("w1_scale_ptr", ctypes.c_uint64),
        ("w2_ptr", ctypes.c_uint64),
        ("w2_scale_ptr", ctypes.c_uint64),
        ("w1_zp_ptr", ctypes.c_uint64),
        ("w2_zp_ptr", ctypes.c_uint64),
        ("is_hbm", ctypes.c_uint32),
        ("slot_id", ctypes.c_int32),
        ("generation", ctypes.c_uint64),
    ]


class Sm70PtrPatchOpC(ctypes.Structure):
    _fields_ = [
        ("expert_id", ctypes.c_int32),
        ("slot_id", ctypes.c_int32),
        ("new_is_hbm", ctypes.c_uint32),
        ("pad0", ctypes.c_uint32),
        ("w1_ptr", ctypes.c_uint64),
        ("w1_scale_ptr", ctypes.c_uint64),
        ("w2_ptr", ctypes.c_uint64),
        ("w2_scale_ptr", ctypes.c_uint64),
        ("w1_zp_ptr", ctypes.c_uint64),
        ("w2_zp_ptr", ctypes.c_uint64),
        ("generation", ctypes.c_uint64),
        ("pad1", ctypes.c_uint64),
    ]


class VmmArenaProbeInfoC(ctypes.Structure):
    _fields_ = [
        ("num_ranks", ctypes.c_int32),
        ("pad0", ctypes.c_int32),
        ("base_va", ctypes.c_uint64),
        ("stride_bytes", ctypes.c_uint64),
        ("map_bytes_per_rank", ctypes.c_uint64),
        ("granularity", ctypes.c_uint64),
        ("p2p_verified", ctypes.c_int32),
        ("vmm_supported", ctypes.c_int32),
    ]


assert ctypes.sizeof(Sm70ExpertPtrEntryC) == 64, ctypes.sizeof(Sm70ExpertPtrEntryC)
assert ctypes.sizeof(Sm70PtrPatchOpC) == 80, ctypes.sizeof(Sm70PtrPatchOpC)
assert ctypes.sizeof(VmmArenaProbeInfoC) == 48, ctypes.sizeof(VmmArenaProbeInfoC)


def default_phase2_lib_path() -> Path:
    env_path = os.environ.get("VOLTA_PHASE2_LIB")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[2] / "build" / "libvolta_phase2.so"


def _stream_handle(stream: object = None) -> int:
    if stream is None:
        try:
            import torch

            if torch.cuda.is_available():
                return int(torch.cuda.current_stream().cuda_stream)
        except Exception:
            pass
        return 0
    return int(getattr(stream, "cuda_stream", stream))


def _check_rc(rc: int, fn_name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{fn_name} failed with return code {rc}")


class VoltaPhase2Native:
    """Thin typed C-ABI binding for libvolta_phase2.so."""

    def __init__(self, lib_path: Optional[Path] = None) -> None:
        self.lib_path = Path(lib_path) if lib_path else default_phase2_lib_path()
        if not self.lib_path.exists():
            raise FileNotFoundError(
                f"Native library not found at {self.lib_path}. Build it via ./scripts/build_phase2.sh."
            )
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._bind_signatures()

    @classmethod
    def try_load(cls, lib_path: Optional[Path] = None) -> Optional["VoltaPhase2Native"]:
        path = Path(lib_path) if lib_path else default_phase2_lib_path()
        if not path.exists():
            return None
        return cls(path)

    def _bind_signatures(self) -> None:
        c = ctypes
        self._lib.vml2_get_abi_version.argtypes = []
        self._lib.vml2_get_abi_version.restype = c.c_int32

        self._lib.vml2_patch_expert_ptr_table.argtypes = [
            c.c_void_p, c.c_void_p, c.c_int32, c.c_int32,
            c.c_void_p, c.c_int32, c.c_int32, c.c_size_t,
        ]
        self._lib.vml2_patch_expert_ptr_table.restype = c.c_int32

        self._lib.vml2_verify_expert_ptr_table.argtypes = [
            c.c_void_p, c.c_void_p, c.c_int32, c.c_int32, c.c_void_p, c.c_size_t,
        ]
        self._lib.vml2_verify_expert_ptr_table.restype = c.c_int32

        self._lib.vml2_vmm_probe.argtypes = [
            c.c_int32, c.c_uint64, c.c_uint64, c.c_uint64, c.POINTER(VmmArenaProbeInfoC),
        ]
        self._lib.vml2_vmm_probe.restype = c.c_int32

        self._lib.vml2_vmm_fixed_va_remap_test.argtypes = [
            c.c_int32, c.c_uint64, c.c_uint64, c.c_uint64,
            c.POINTER(c.c_uint64), c.POINTER(c.c_uint64),
            c.POINTER(c.c_int32), c.POINTER(c.c_int32), c.POINTER(c.c_int32),
        ]
        self._lib.vml2_vmm_fixed_va_remap_test.restype = c.c_int32

        self._lib.vml2_gkv1_pivot_delta_encode.argtypes = [
            c.c_void_p, c.c_void_p, c.c_int32, c.c_int32, c.c_int32, c.c_void_p, c.c_size_t,
        ]
        self._lib.vml2_gkv1_pivot_delta_encode.restype = c.c_int32

        self._lib.vml2_gkv1_pivot_delta_decode.argtypes = [
            c.c_void_p, c.c_void_p, c.c_int32, c.c_int32, c.c_int32, c.c_void_p, c.c_size_t,
        ]
        self._lib.vml2_gkv1_pivot_delta_decode.restype = c.c_int32

        self._lib.vml2_gkv1_ws_create.argtypes = [c.c_int32, c.c_int32, c.POINTER(c.c_void_p)]
        self._lib.vml2_gkv1_ws_create.restype = c.c_int32

        self._lib.vml2_gkv1_ws_destroy.argtypes = [c.c_void_p]
        self._lib.vml2_gkv1_ws_destroy.restype = c.c_int32

        self._lib.vml2_gkv1_encode_gpu.argtypes = [
            c.c_void_p, c.c_void_p, c.c_int32, c.c_void_p, c.c_int32,
            c.POINTER(c.c_int32), c.POINTER(c.c_uint32), c.c_size_t,
        ]
        self._lib.vml2_gkv1_encode_gpu.restype = c.c_int32

        self._lib.vml2_gkv1_decode_gpu.argtypes = [
            c.c_void_p, c.c_void_p, c.c_int32, c.c_void_p, c.c_int32,
            c.POINTER(c.c_int32), c.POINTER(c.c_uint32), c.c_size_t,
        ]
        self._lib.vml2_gkv1_decode_gpu.restype = c.c_int32

        self._lib.vml2_gkv1_crc32.argtypes = [c.c_void_p, c.c_int32, c.c_void_p, c.c_size_t]
        self._lib.vml2_gkv1_crc32.restype = c.c_int32

        self._lib.vml2_gkv1_batch_ws_create.argtypes = [
            c.c_int32, c.c_int32, c.c_int32, c.POINTER(c.c_void_p),
        ]
        self._lib.vml2_gkv1_batch_ws_create.restype = c.c_int32

        self._lib.vml2_gkv1_batch_ws_destroy.argtypes = [c.c_void_p]
        self._lib.vml2_gkv1_batch_ws_destroy.restype = c.c_int32

        self._lib.vml2_gkv1_batch_encode_kv_gpu.argtypes = [
            c.c_void_p, c.c_void_p,
            c.c_int32, c.c_int32, c.c_int32, c.c_int32,
            c.c_void_p, c.c_void_p, c.c_int32,
            c.c_void_p, c.c_void_p, c.c_void_p,
            c.POINTER(c.c_int32), c.c_size_t,
        ]
        self._lib.vml2_gkv1_batch_encode_kv_gpu.restype = c.c_int32

        self._lib.vml2_gkv1_batch_decode_kv_gpu.argtypes = [
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_int32, c.c_int32, c.c_int32, c.c_int32,
            c.c_void_p, c.POINTER(c.c_int32), c.c_size_t,
        ]
        self._lib.vml2_gkv1_batch_decode_kv_gpu.restype = c.c_int32

        self._lib.vml2_last_arriver_gate_topk.argtypes = [
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p,
            c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.c_size_t,
        ]
        self._lib.vml2_last_arriver_gate_topk.restype = c.c_int32

        self._lib.vml2_w4a16_streaming_gemv.argtypes = [
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.c_size_t,
        ]
        self._lib.vml2_w4a16_streaming_gemv.restype = c.c_int32

    def abi_version(self) -> int:
        return int(self._lib.vml2_get_abi_version())

    def patch_expert_ptr_table(
        self,
        table_ptr: int,
        mask_ptr: int,
        num_experts: int,
        mask_words: int,
        ops: list[Sm70PtrPatchOpC],
        stream: object = None,
    ) -> None:
        if not ops:
            return
        arr = (Sm70PtrPatchOpC * len(ops))(*ops)
        rc = self._lib.vml2_patch_expert_ptr_table(
            ctypes.c_void_p(table_ptr),
            ctypes.c_void_p(mask_ptr),
            int(num_experts),
            int(mask_words),
            ctypes.cast(arr, ctypes.c_void_p),
            0,
            len(ops),
            _stream_handle(stream),
        )
        _check_rc(rc, "vml2_patch_expert_ptr_table")

    def patch_expert_ptr_table_device(
        self,
        table_ptr: int,
        mask_ptr: int,
        num_experts: int,
        mask_words: int,
        ops_dev_ptr: int,
        num_ops: int,
        stream: object = None,
    ) -> None:
        if num_ops <= 0:
            return
        rc = self._lib.vml2_patch_expert_ptr_table(
            ctypes.c_void_p(table_ptr),
            ctypes.c_void_p(mask_ptr),
            int(num_experts),
            int(mask_words),
            ctypes.c_void_p(ops_dev_ptr),
            1,
            int(num_ops),
            _stream_handle(stream),
        )
        _check_rc(rc, "vml2_patch_expert_ptr_table")

    def verify_expert_ptr_table(
        self,
        table_ptr: int,
        mask_ptr: int,
        num_experts: int,
        mask_words: int,
        error_count_ptr: int,
        stream: object = None,
    ) -> None:
        rc = self._lib.vml2_verify_expert_ptr_table(
            ctypes.c_void_p(table_ptr),
            ctypes.c_void_p(mask_ptr),
            int(num_experts),
            int(mask_words),
            ctypes.c_void_p(error_count_ptr),
            _stream_handle(stream),
        )
        _check_rc(rc, "vml2_verify_expert_ptr_table")

    def vmm_probe(
        self, max_ranks: int, base_va: int, stride_bytes: int, test_bytes: int
    ) -> tuple[int, VmmArenaProbeInfoC]:
        info = VmmArenaProbeInfoC()
        rc = self._lib.vml2_vmm_probe(
            int(max_ranks), int(base_va), int(stride_bytes), int(test_bytes), ctypes.byref(info)
        )
        return int(rc), info

    def vmm_fixed_va_remap_test(
        self, rank_count: int, base_va: int, stride_bytes: int, map_bytes: int
    ) -> tuple[int, list[int], list[int], bool, bool, bool]:
        before = (ctypes.c_uint64 * rank_count)()
        after = (ctypes.c_uint64 * rank_count)()
        exact_hint = ctypes.c_int32(0)
        graph_ok = ctypes.c_int32(0)
        peer_ok = ctypes.c_int32(0)
        rc = self._lib.vml2_vmm_fixed_va_remap_test(
            int(rank_count), int(base_va), int(stride_bytes), int(map_bytes),
            before, after, ctypes.byref(exact_hint), ctypes.byref(graph_ok), ctypes.byref(peer_ok),
        )
        return (
            int(rc),
            [int(before[i]) for i in range(rank_count)],
            [int(after[i]) for i in range(rank_count)],
            bool(exact_hint.value),
            bool(graph_ok.value),
            bool(peer_ok.value),
        )

    def gkv1_pivot_delta_encode(
        self, in_ptr: int, pivots_ptr: int, num_rows: int, num_cols: int, num_pivots: int,
        planes_out_ptr: int, stream: object = None
    ) -> None:
        rc = self._lib.vml2_gkv1_pivot_delta_encode(
            ctypes.c_void_p(in_ptr), ctypes.c_void_p(pivots_ptr),
            int(num_rows), int(num_cols), int(num_pivots),
            ctypes.c_void_p(planes_out_ptr), _stream_handle(stream),
        )
        _check_rc(rc, "vml2_gkv1_pivot_delta_encode")

    def gkv1_pivot_delta_decode(
        self, planes_in_ptr: int, pivots_ptr: int, num_rows: int, num_cols: int, num_pivots: int,
        out_ptr: int, stream: object = None
    ) -> None:
        rc = self._lib.vml2_gkv1_pivot_delta_decode(
            ctypes.c_void_p(planes_in_ptr), ctypes.c_void_p(pivots_ptr),
            int(num_rows), int(num_cols), int(num_pivots),
            ctypes.c_void_p(out_ptr), _stream_handle(stream),
        )
        _check_rc(rc, "vml2_gkv1_pivot_delta_decode")

    def gkv1_ws_create(self, max_raw_bytes: int, num_lanes: int = 32) -> int:
        ws = ctypes.c_void_p(0)
        rc = self._lib.vml2_gkv1_ws_create(int(max_raw_bytes), int(num_lanes), ctypes.byref(ws))
        _check_rc(rc, "vml2_gkv1_ws_create")
        return int(ws.value or 0)

    def gkv1_ws_destroy(self, ws_handle: int) -> None:
        if ws_handle:
            rc = self._lib.vml2_gkv1_ws_destroy(ctypes.c_void_p(ws_handle))
            _check_rc(rc, "vml2_gkv1_ws_destroy")

    def gkv1_encode_gpu(
        self, ws_handle: int, in_ptr: int, num_bytes: int, pkt_out_ptr: int, pkt_capacity: int,
        stream: object = None,
    ) -> tuple[int, int]:
        pkt_len = ctypes.c_int32(0)
        crc = ctypes.c_uint32(0)
        rc = self._lib.vml2_gkv1_encode_gpu(
            ctypes.c_void_p(ws_handle), ctypes.c_void_p(in_ptr), int(num_bytes),
            ctypes.c_void_p(pkt_out_ptr), int(pkt_capacity),
            ctypes.byref(pkt_len), ctypes.byref(crc), _stream_handle(stream),
        )
        _check_rc(rc, "vml2_gkv1_encode_gpu")
        return int(pkt_len.value), int(crc.value)

    def gkv1_decode_gpu(
        self, ws_handle: int, pkt_in_ptr: int, pkt_len: int, raw_out_ptr: int, raw_capacity: int,
        stream: object = None,
    ) -> tuple[int, int]:
        raw_len = ctypes.c_int32(0)
        crc = ctypes.c_uint32(0)
        rc = self._lib.vml2_gkv1_decode_gpu(
            ctypes.c_void_p(ws_handle), ctypes.c_void_p(pkt_in_ptr), int(pkt_len),
            ctypes.c_void_p(raw_out_ptr), int(raw_capacity),
            ctypes.byref(raw_len), ctypes.byref(crc), _stream_handle(stream),
        )
        _check_rc(rc, "vml2_gkv1_decode_gpu")
        return int(raw_len.value), int(crc.value)

    def gkv1_batch_ws_create(
        self, max_pages: int, max_raw_bytes_per_page: int, num_lanes: int = 128
    ) -> int:
        ws = ctypes.c_void_p(0)
        rc = self._lib.vml2_gkv1_batch_ws_create(
            int(max_pages), int(max_raw_bytes_per_page), int(num_lanes), ctypes.byref(ws)
        )
        _check_rc(rc, "vml2_gkv1_batch_ws_create")
        return int(ws.value or 0)

    def gkv1_batch_ws_destroy(self, ws_handle: int) -> None:
        if ws_handle:
            rc = self._lib.vml2_gkv1_batch_ws_destroy(ctypes.c_void_p(ws_handle))
            _check_rc(rc, "vml2_gkv1_batch_ws_destroy")

    def gkv1_batch_encode_kv_gpu(
        self,
        ws_handle: int,
        kv_u16_ptr: int,
        num_pages: int,
        num_rows: int,
        num_cols: int,
        num_pivots: int,
        pivots_out_ptr: int,
        packed_out_ptr: int,
        packed_capacity: int,
        pkt_offs_out_ptr: int,
        pkt_lens_out_ptr: int,
        crcs_out_ptr: int,
        sync_total_bytes: bool = True,
        stream: object = None,
    ) -> int:
        total_b = ctypes.c_int32(0)
        out_ptr = ctypes.byref(total_b) if sync_total_bytes else None
        rc = self._lib.vml2_gkv1_batch_encode_kv_gpu(
            ctypes.c_void_p(ws_handle),
            ctypes.c_void_p(kv_u16_ptr),
            int(num_pages),
            int(num_rows),
            int(num_cols),
            int(num_pivots),
            ctypes.c_void_p(pivots_out_ptr),
            ctypes.c_void_p(packed_out_ptr),
            int(packed_capacity),
            ctypes.c_void_p(pkt_offs_out_ptr),
            ctypes.c_void_p(pkt_lens_out_ptr),
            ctypes.c_void_p(crcs_out_ptr),
            out_ptr,
            _stream_handle(stream),
        )
        _check_rc(rc, "vml2_gkv1_batch_encode_kv_gpu")
        return int(total_b.value)

    def gkv1_batch_decode_kv_gpu(
        self,
        ws_handle: int,
        packed_in_ptr: int,
        pkt_offs_in_ptr: int,
        pkt_lens_in_ptr: int,
        pivots_in_ptr: int,
        expected_crcs_in_ptr: int,
        num_pages: int,
        num_rows: int,
        num_cols: int,
        num_pivots: int,
        kv_out_ptr: int,
        sync_crc_errors: bool = True,
        stream: object = None,
    ) -> int:
        crc_errs = ctypes.c_int32(0)
        err_ptr = ctypes.byref(crc_errs) if sync_crc_errors else None
        rc = self._lib.vml2_gkv1_batch_decode_kv_gpu(
            ctypes.c_void_p(ws_handle),
            ctypes.c_void_p(packed_in_ptr),
            ctypes.c_void_p(pkt_offs_in_ptr),
            ctypes.c_void_p(pkt_lens_in_ptr),
            ctypes.c_void_p(pivots_in_ptr),
            ctypes.c_void_p(expected_crcs_in_ptr),
            int(num_pages),
            int(num_rows),
            int(num_cols),
            int(num_pivots),
            ctypes.c_void_p(kv_out_ptr),
            err_ptr,
            _stream_handle(stream),
        )
        _check_rc(rc, "vml2_gkv1_batch_decode_kv_gpu")
        return int(crc_errs.value)

    def last_arriver_gate_topk(
        self, hidden_ptr: int, gate_w_ptr: int, gate_bias_ptr: int, logits_ptr: int,
        barriers_ptr: int, topk_ids_ptr: int, topk_w_ptr: int,
        batch_size: int, hidden_dim: int, num_experts: int, top_k: int, stream: object = None
    ) -> None:
        rc = self._lib.vml2_last_arriver_gate_topk(
            ctypes.c_void_p(hidden_ptr), ctypes.c_void_p(gate_w_ptr), ctypes.c_void_p(gate_bias_ptr),
            ctypes.c_void_p(logits_ptr), ctypes.c_void_p(barriers_ptr),
            ctypes.c_void_p(topk_ids_ptr), ctypes.c_void_p(topk_w_ptr),
            int(batch_size), int(hidden_dim), int(num_experts), int(top_k),
            _stream_handle(stream),
        )
        _check_rc(rc, "vml2_last_arriver_gate_topk")

    def w4a16_streaming_gemv(
        self, a_ptr: int, wq_ptr: int, scales_ptr: int, out_ptr: int,
        out_features: int, in_features: int, group_size: int, use_nc_cache: bool,
        stream: object = None,
    ) -> None:
        rc = self._lib.vml2_w4a16_streaming_gemv(
            ctypes.c_void_p(a_ptr), ctypes.c_void_p(wq_ptr),
            ctypes.c_void_p(scales_ptr), ctypes.c_void_p(out_ptr),
            int(out_features), int(in_features), int(group_size),
            1 if use_nc_cache else 0, _stream_handle(stream),
        )
        _check_rc(rc, "vml2_w4a16_streaming_gemv")
