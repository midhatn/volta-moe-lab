"""Typed ctypes bindings for build/libvolta_moe.so (zero PyTorch C++ ABI coupling)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

VML_MAX_RANKS = 8
VML_MAX_EXPERTS = 512
VML_MAX_FOREIGN_SLOTS = 8


class ExpertRoutePlanC(ctypes.Structure):
    _fields_ = [
        ("world_size", ctypes.c_int32),
        ("num_experts", ctypes.c_int32),
        ("num_foreign_slots", ctypes.c_int32),
        ("capacity_per_rank", ctypes.c_int32),
        ("min_spill_tokens", ctypes.c_int32),
        ("pad", ctypes.c_int32 * 3),
        ("expert_total_load", ctypes.c_int32 * VML_MAX_EXPERTS),
        ("home_tokens", ctypes.c_int32 * VML_MAX_EXPERTS),
        ("rank_total_load", ctypes.c_int32 * VML_MAX_RANKS),
        ("foreign_used", ctypes.c_int32 * VML_MAX_RANKS),
        ("foreign_expert_id", (ctypes.c_int32 * VML_MAX_FOREIGN_SLOTS) * VML_MAX_RANKS),
        ("foreign_src_rank", (ctypes.c_int32 * VML_MAX_FOREIGN_SLOTS) * VML_MAX_RANKS),
        ("foreign_token_offset", (ctypes.c_int32 * VML_MAX_FOREIGN_SLOTS) * VML_MAX_RANKS),
        ("foreign_token_count", (ctypes.c_int32 * VML_MAX_FOREIGN_SLOTS) * VML_MAX_RANKS),
        ("foreign_relay_parent", (ctypes.c_int32 * VML_MAX_FOREIGN_SLOTS) * VML_MAX_RANKS),
    ]


class TopologyConfigC(ctypes.Structure):
    _fields_ = [
        ("world_size", ctypes.c_int32),
        ("max_relay_hops", ctypes.c_int32),
        ("neighbor_mask", ctypes.c_uint8 * VML_MAX_RANKS),
    ]


def _default_lib_path() -> Path:
    env_path = os.environ.get("VOLTA_MOE_LIB")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[2] / "build" / "libvolta_moe.so"


def _check_cuda_rc(rc: int, fn_name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{fn_name} failed with CUDA error code {rc}")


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


class VoltaMoeNative:
    """Thin typed wrapper over C-ABI exports in libvolta_moe.so."""

    def __init__(self, lib_path: Optional[Path] = None) -> None:
        self.lib_path = Path(lib_path) if lib_path else _default_lib_path()
        if not self.lib_path.exists():
            raise FileNotFoundError(
                f"Native library not found at {self.lib_path}. Build it via ./scripts/build_all.sh."
            )
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._bind_signatures()

    def _bind_signatures(self) -> None:
        c = ctypes
        self._lib.vml_get_abi_version.argtypes = []
        self._lib.vml_get_abi_version.restype = c.c_int32

        self._lib.vml_get_timeout_count.argtypes = [c.POINTER(c.c_uint32)]
        self._lib.vml_get_timeout_count.restype = c.c_int32

        self._lib.vml_reset_timeout_count.argtypes = []
        self._lib.vml_reset_timeout_count.restype = c.c_int32

        self._lib.vml_w4a16_grouped_gemm_fp16.argtypes = [
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.c_size_t,
        ]
        self._lib.vml_w4a16_grouped_gemm_fp16.restype = c.c_int32

        self._lib.vml_swiglu_fp16.argtypes = [
            c.c_void_p, c.c_void_p, c.c_int64, c.c_int32, c.c_size_t,
        ]
        self._lib.vml_swiglu_fp16.restype = c.c_int32

        self._lib.vml_exchange_counts_p2p.argtypes = [
            c.c_int32, c.c_int32, c.c_int32,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_uint32, c.c_size_t,
        ]
        self._lib.vml_exchange_counts_p2p.restype = c.c_int32

        self._lib.vml_llep_plan.argtypes = [
            c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.c_float,
            c.c_void_p, c.c_void_p, c.c_uint32,
            c.POINTER(TopologyConfigC), c.c_void_p, c.c_size_t,
        ]
        self._lib.vml_llep_plan.restype = c.c_int32

        self._lib.vml_push_foreign_weights_p2p.argtypes = [
            c.c_int32, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_int32, c.c_size_t, c.c_size_t, c.c_uint32, c.c_int32, c.c_size_t,
        ]
        self._lib.vml_push_foreign_weights_p2p.restype = c.c_int32

        self._lib.vml_wait_foreign_slot.argtypes = [
            c.c_void_p, c.c_void_p, c.c_int32, c.c_uint32, c.c_size_t,
        ]
        self._lib.vml_wait_foreign_slot.restype = c.c_int32

        self._lib.vml_push_marlin_expert_p2p.argtypes = [
            c.c_int32, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_int32,
            c.c_size_t, c.c_size_t, c.c_size_t, c.c_size_t,
            c.c_uint32, c.c_int32, c.c_size_t,
        ]
        self._lib.vml_push_marlin_expert_p2p.restype = c.c_int32

        self._lib.vml_persistent_split_sm_megamoe.argtypes = [
            c.c_int32, c.c_int32, c.c_int32, c.c_uint32, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_int32, c.c_int32, c.c_int32, c.c_int32, c.c_size_t,
        ]
        self._lib.vml_persistent_split_sm_megamoe.restype = c.c_int32

        self._lib.vml_prepare_shared_slot_bank.argtypes = [
            c.c_void_p, c.c_void_p, c.c_int32, c.c_uint32, c.c_size_t,
        ]
        self._lib.vml_prepare_shared_slot_bank.restype = c.c_int32

        self._lib.vml_relay_broadcast_stage1.argtypes = [
            c.c_int32, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_int32, c.c_size_t, c.c_size_t, c.c_uint32, c.c_int32, c.c_size_t,
        ]
        self._lib.vml_relay_broadcast_stage1.restype = c.c_int32

        self._lib.vml_relay_broadcast_stage2.argtypes = [
            c.c_int32, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_size_t, c.c_size_t, c.c_uint32, c.c_int32, c.c_size_t,
        ]
        self._lib.vml_relay_broadcast_stage2.restype = c.c_int32

        for fn_name in ("vml_p2p_allreduce_1shot_fp16", "vml_p2p_allreduce_2shot_fp16"):
            fn = getattr(self._lib, fn_name)
            fn.argtypes = [
                c.c_int32, c.c_int32, c.c_void_p, c.c_void_p,
                c.c_void_p, c.c_void_p, c.c_void_p,
                c.c_size_t, c.c_uint32, c.c_int32, c.c_size_t,
            ]
            fn.restype = c.c_int32

        self._lib.vml_partition_hot_cold.argtypes = [
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.c_void_p, c.c_void_p, c.c_int32, c.c_size_t,
        ]
        self._lib.vml_partition_hot_cold.restype = c.c_int32

    @property
    def abi_version(self) -> int:
        return int(self._lib.vml_get_abi_version())

    def get_timeout_count(self) -> int:
        cnt = ctypes.c_uint32(0)
        rc = self._lib.vml_get_timeout_count(ctypes.byref(cnt))
        _check_cuda_rc(rc, "vml_get_timeout_count")
        return int(cnt.value)

    def reset_timeout_count(self) -> None:
        rc = self._lib.vml_reset_timeout_count()
        _check_cuda_rc(rc, "vml_reset_timeout_count")

    def w4a16_grouped_gemm_fp16(
        self, A, W_q, scales, zeros, C,
        expert_ids, token_offsets, token_counts,
        num_active_slots: int, N: int, K: int, group_size: int = 128,
        grid_blocks: int = 160, stream=None,
    ) -> None:
        rc = self._lib.vml_w4a16_grouped_gemm_fp16(
            A.data_ptr(), W_q.data_ptr(), scales.data_ptr(), zeros.data_ptr(), C.data_ptr(),
            expert_ids.data_ptr(), token_offsets.data_ptr(), token_counts.data_ptr(),
            num_active_slots, N, K, group_size, grid_blocks, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_w4a16_grouped_gemm_fp16")

    def swiglu_fp16(self, gate_up, out, total_tokens: int, intermediate: int, stream=None) -> None:
        rc = self._lib.vml_swiglu_fp16(
            gate_up.data_ptr(), out.data_ptr(), total_tokens, intermediate, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_swiglu_fp16")

    def exchange_counts_p2p(
        self, my_rank: int, world_size: int, num_experts: int,
        local_counts, peer_count_tables, peer_count_flags, epoch: int, stream=None,
    ) -> None:
        rc = self._lib.vml_exchange_counts_p2p(
            my_rank, world_size, num_experts,
            local_counts.data_ptr(), peer_count_tables.data_ptr(), peer_count_flags.data_ptr(),
            epoch, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_exchange_counts_p2p")

    def llep_plan(
        self, world_size: int, num_experts: int, num_foreign_slots: int,
        min_spill_tokens: int, capacity_factor: float,
        local_count_table, local_count_flags, epoch: int,
        topo: TopologyConfigC, plan_out, stream=None,
    ) -> None:
        rc = self._lib.vml_llep_plan(
            world_size, num_experts, num_foreign_slots, min_spill_tokens, capacity_factor,
            local_count_table.data_ptr(), local_count_flags.data_ptr(), epoch,
            ctypes.byref(topo), plan_out.data_ptr(), _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_llep_plan")

    def push_foreign_weights_p2p(
        self, my_rank: int, plan_buf, local_wq, local_scales, local_zeros,
        peer_foreign_wq, peer_foreign_scales, peer_foreign_zeros, peer_slot_ready_flags,
        experts_per_rank: int, wq_bytes_per_expert: int, sc_bytes_per_expert: int,
        epoch: int, grid_blocks: int = 16, stream=None,
    ) -> None:
        rc = self._lib.vml_push_foreign_weights_p2p(
            my_rank, plan_buf.data_ptr(),
            local_wq.data_ptr(), local_scales.data_ptr(), local_zeros.data_ptr(),
            peer_foreign_wq.data_ptr(), peer_foreign_scales.data_ptr(), peer_foreign_zeros.data_ptr(),
            peer_slot_ready_flags.data_ptr(),
            experts_per_rank, wq_bytes_per_expert, sc_bytes_per_expert,
            epoch, grid_blocks, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_push_foreign_weights_p2p")

    def wait_foreign_slot(self, local_slot_ready_flags, plan_buf, my_rank: int, epoch: int, stream=None) -> None:
        rc = self._lib.vml_wait_foreign_slot(
            local_slot_ready_flags.data_ptr(), plan_buf.data_ptr(), my_rank, epoch, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_wait_foreign_slot")

    def push_marlin_expert_p2p(
        self, my_rank: int, plan_buf,
        local_w1_q, local_w1_s, local_w2_q, local_w2_s,
        peer_foreign_w1_q, peer_foreign_w1_s, peer_foreign_w2_q, peer_foreign_w2_s,
        peer_slot_ready_flags, experts_per_rank: int,
        w1_q_bytes: int, w1_s_bytes: int, w2_q_bytes: int, w2_s_bytes: int,
        epoch: int, grid_blocks: int = 32, stream=None,
    ) -> None:
        rc = self._lib.vml_push_marlin_expert_p2p(
            my_rank, plan_buf.data_ptr(),
            local_w1_q.data_ptr(), local_w1_s.data_ptr(), local_w2_q.data_ptr(), local_w2_s.data_ptr(),
            peer_foreign_w1_q.data_ptr(), peer_foreign_w1_s.data_ptr(),
            peer_foreign_w2_q.data_ptr(), peer_foreign_w2_s.data_ptr(),
            peer_slot_ready_flags.data_ptr(), experts_per_rank,
            w1_q_bytes, w1_s_bytes, w2_q_bytes, w2_s_bytes,
            epoch, grid_blocks, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_push_marlin_expert_p2p")

    def persistent_split_sm_megamoe(
        self, my_rank: int, total_sms: int, num_comm_sms: int, epoch: int,
        plan_buf, A_native, native_offsets, native_counts,
        local_wq, local_scales, local_zeros, C_native,
        A_foreign, local_foreign_wq, local_foreign_scales, local_foreign_zeros, C_foreign,
        peer_foreign_wq, peer_foreign_scales, peer_foreign_zeros,
        local_slot_ready_flags, peer_slot_ready_flags, tile_work_counters,
        experts_per_rank: int, N: int, K: int, group_size: int = 128, stream=None,
    ) -> None:
        rc = self._lib.vml_persistent_split_sm_megamoe(
            my_rank, total_sms, num_comm_sms, epoch, plan_buf.data_ptr(),
            A_native.data_ptr(), native_offsets.data_ptr(), native_counts.data_ptr(),
            local_wq.data_ptr(), local_scales.data_ptr(), local_zeros.data_ptr(), C_native.data_ptr(),
            A_foreign.data_ptr(), local_foreign_wq.data_ptr(), local_foreign_scales.data_ptr(),
            local_foreign_zeros.data_ptr(), C_foreign.data_ptr(),
            peer_foreign_wq.data_ptr(), peer_foreign_scales.data_ptr(), peer_foreign_zeros.data_ptr(),
            local_slot_ready_flags.data_ptr(), peer_slot_ready_flags.data_ptr(), tile_work_counters.data_ptr(),
            experts_per_rank, N, K, group_size, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_persistent_split_sm_megamoe")

    def prepare_shared_slot_bank(
        self, bank_ready_flags, tile_work_counters, num_slots: int, prev_epoch_guard: int, stream=None,
    ) -> None:
        rc = self._lib.vml_prepare_shared_slot_bank(
            bank_ready_flags.data_ptr(), tile_work_counters.data_ptr(),
            num_slots, prev_epoch_guard, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_prepare_shared_slot_bank")

    def relay_broadcast_stage1(
        self, my_rank: int, plan_buf, local_wq, local_scales, local_zeros,
        peer_foreign_wq, peer_foreign_scales, peer_foreign_zeros, peer_slot_ready_flags,
        experts_per_rank: int, wq_bytes_per_expert: int, sc_bytes_per_expert: int,
        epoch: int, grid_blocks: int = 16, stream=None,
    ) -> None:
        rc = self._lib.vml_relay_broadcast_stage1(
            my_rank, plan_buf.data_ptr(),
            local_wq.data_ptr(), local_scales.data_ptr(), local_zeros.data_ptr(),
            peer_foreign_wq.data_ptr(), peer_foreign_scales.data_ptr(), peer_foreign_zeros.data_ptr(),
            peer_slot_ready_flags.data_ptr(),
            experts_per_rank, wq_bytes_per_expert, sc_bytes_per_expert,
            epoch, grid_blocks, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_relay_broadcast_stage1")

    def relay_broadcast_stage2(
        self, my_rank: int, plan_buf, local_foreign_wq, local_foreign_scales, local_foreign_zeros,
        local_slot_ready_flags, peer_foreign_wq, peer_foreign_scales, peer_foreign_zeros,
        peer_slot_ready_flags, wq_bytes_per_expert: int, sc_bytes_per_expert: int,
        epoch: int, grid_blocks: int = 16, stream=None,
    ) -> None:
        rc = self._lib.vml_relay_broadcast_stage2(
            my_rank, plan_buf.data_ptr(),
            local_foreign_wq.data_ptr(), local_foreign_scales.data_ptr(), local_foreign_zeros.data_ptr(),
            local_slot_ready_flags.data_ptr(),
            peer_foreign_wq.data_ptr(), peer_foreign_scales.data_ptr(), peer_foreign_zeros.data_ptr(),
            peer_slot_ready_flags.data_ptr(),
            wq_bytes_per_expert, sc_bytes_per_expert, epoch, grid_blocks, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_relay_broadcast_stage2")

    def p2p_allreduce_1shot_fp16(
        self, my_rank: int, world_size: int, local_in, local_out,
        symm_buffers, peer_barrier_flags, local_barrier_flags,
        num_elems: int, epoch: int, grid_blocks: int = 32, stream=None,
    ) -> None:
        rc = self._lib.vml_p2p_allreduce_1shot_fp16(
            my_rank, world_size, local_in.data_ptr(), local_out.data_ptr(),
            symm_buffers.data_ptr(), peer_barrier_flags.data_ptr(), local_barrier_flags.data_ptr(),
            num_elems, epoch, grid_blocks, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_p2p_allreduce_1shot_fp16")

    def p2p_allreduce_2shot_fp16(
        self, my_rank: int, world_size: int, local_in, local_out,
        symm_buffers, peer_barrier_flags, local_barrier_flags,
        num_elems: int, epoch_base: int, grid_blocks: int = 32, stream=None,
    ) -> None:
        rc = self._lib.vml_p2p_allreduce_2shot_fp16(
            my_rank, world_size, local_in.data_ptr(), local_out.data_ptr(),
            symm_buffers.data_ptr(), peer_barrier_flags.data_ptr(), local_barrier_flags.data_ptr(),
            num_elems, epoch_base, grid_blocks, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_p2p_allreduce_2shot_fp16")

    def partition_hot_cold(
        self, topk_ids, hot_expert_bitmap, hot_pair_indices, cold_pair_indices,
        hot_count, cold_count, total_pairs: int, stream=None,
    ) -> None:
        rc = self._lib.vml_partition_hot_cold(
            topk_ids.data_ptr(), hot_expert_bitmap.data_ptr(),
            hot_pair_indices.data_ptr(), cold_pair_indices.data_ptr(),
            hot_count.data_ptr(), cold_count.data_ptr(), total_pairs, _stream_handle(stream),
        )
        _check_cuda_rc(rc, "vml_partition_hot_cold")


def load_native_lib(lib_path: Optional[Path] = None) -> VoltaMoeNative:
    return VoltaMoeNative(lib_path=lib_path)
