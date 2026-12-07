# SPDX-License-Identifier: Apache-2.0
"""Option 2B: EvenMoE 43-Layer Balancer Benchmark & 2-Tier Hybrid Pinned-RAM-to-ForeignSlot Offload Engine.

Supports:
  - Single 256-byte-aligned contiguous pinned host slab per cold expert
    (1 async `.copy_()` per expert over PCIe instead of 4 separate copies).
  - Dual-GPU & heterogeneous cold-expert execution modes:
      * `gpu0_legacy` : Legacy GPU-0 single-link double-buffered offload (default).
      * `ep2_split`   : Balanced partition of unique cold experts across available GPUs
                        with concurrent non-blocking H2D on independent PCIe links + P2P combine.
      * `tp2_split`   : Shards each cold expert's intermediate dim `I` across 2 GPUs
                        (`8.70 MiB/GPU` for `H=5120, I=2304`), concurrent H2D + NCCL AllReduce.
      * `cpu_avx2`    : Runs W4A16 SwiGLU directly on host DDR4 via physical-core non-SMT
                        AVX2/FMA3/F16C kernel, transferring only `[T, H]` FP16 activations.
      * `auto`        : Routes cold experts with `tokens <= cpu_crossover_tokens` to `cpu_avx2`
                        when the native AVX2 library is built, and larger `T` to `ep2_split`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - allows stdlib-only CPU helper/unit tests
    np = None  # type: ignore[assignment]

from .avx2_cold_backend import (
    Avx2ColdExpertBackend,
    RowMajorU4B8Expert,
    pack_rowmajor_u4b8,
)
from .config import load_topology_config
from .idea2_mini_megamoe import plan_llep_reference
from .idea5_decode_hybrid import EasyBalanceScheduler
from .marlin_megamoe import (
    MarlinExpertBank,
    MarlinSharedForeignSlotPool,
    _run_marlin_expert_subset,
    marlin_expert_shapes,
    quantize_experts_to_marlin_u4b8,
)
from .native_lib import VoltaMoeNative
from .pinned_alloc import (
    PinnedAllocationInfo,
    allocate_exact_pinned_tensor,
    concat_exact_pinned,
)

SLAB_ALIGNMENT_BYTES = 256
VALID_COLD_MODES: Tuple[str, ...] = (
    "gpu0_legacy",
    "ep2_split",
    "tp2_split",
    "cpu_avx2",
    "auto",
)


def _is_torch_tensor(obj: object) -> bool:
    cls = type(obj)
    return cls.__module__.split(".", 1)[0] == "torch" and hasattr(obj, "data_ptr")


def _is_numpy_array(obj: object) -> bool:
    return np is not None and isinstance(obj, np.ndarray)


def validate_cold_mode(cold_mode: str) -> str:
    """Validate and return a normalized cold-expert execution mode string."""
    if cold_mode not in VALID_COLD_MODES:
        raise ValueError(
            f"Unsupported cold_mode={cold_mode!r}; expected one of {VALID_COLD_MODES}"
        )
    return cold_mode


def align_up(value: int, alignment: int = SLAB_ALIGNMENT_BYTES) -> int:
    """Round non-negative byte offset `value` up to a multiple of `alignment`."""
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    if value < 0:
        raise ValueError(f"value must be non-negative, got {value}")
    return (value + alignment - 1) & ~(alignment - 1)


def _shape_numel(shape: Sequence[int]) -> int:
    return int(math.prod(int(d) for d in shape))


@dataclass(frozen=True)
class ColdExpertSlabLayout:
    """256-byte-aligned contiguous byte layout for 4-tensor `(w1_q, w1_s, w2_q, w2_s)` experts."""

    w1_q_shape: Tuple[int, ...]
    w1_q_itemsize: int
    w1_q_offset: int
    w1_q_nbytes: int

    w1_s_shape: Tuple[int, ...]
    w1_s_itemsize: int
    w1_s_offset: int
    w1_s_nbytes: int

    w2_q_shape: Tuple[int, ...]
    w2_q_itemsize: int
    w2_q_offset: int
    w2_q_nbytes: int

    w2_s_shape: Tuple[int, ...]
    w2_s_itemsize: int
    w2_s_offset: int
    w2_s_nbytes: int

    alignment: int
    payload_bytes: int
    slab_bytes: int

    @property
    def offsets(self) -> Tuple[int, int, int, int]:
        return (self.w1_q_offset, self.w1_s_offset, self.w2_q_offset, self.w2_s_offset)

    @property
    def nbytes_tuple(self) -> Tuple[int, int, int, int]:
        return (self.w1_q_nbytes, self.w1_s_nbytes, self.w2_q_nbytes, self.w2_s_nbytes)

    @property
    def padding_bytes(self) -> int:
        return self.slab_bytes - self.payload_bytes

    @classmethod
    def from_tensor_specs(
        cls,
        w1_q_shape: Sequence[int],
        w1_s_shape: Sequence[int],
        w2_q_shape: Sequence[int],
        w2_s_shape: Sequence[int],
        *,
        q_itemsize: int = 4,
        s_itemsize: int = 2,
        alignment: int = SLAB_ALIGNMENT_BYTES,
    ) -> "ColdExpertSlabLayout":
        s1q = tuple(int(d) for d in w1_q_shape)
        s1s = tuple(int(d) for d in w1_s_shape)
        s2q = tuple(int(d) for d in w2_q_shape)
        s2s = tuple(int(d) for d in w2_s_shape)

        n1q = _shape_numel(s1q) * int(q_itemsize)
        n1s = _shape_numel(s1s) * int(s_itemsize)
        n2q = _shape_numel(s2q) * int(q_itemsize)
        n2s = _shape_numel(s2s) * int(s_itemsize)

        off1q = 0
        off1s = align_up(off1q + n1q, alignment)
        off2q = align_up(off1s + n1s, alignment)
        off2s = align_up(off2q + n2q, alignment)
        slab_bytes = align_up(off2s + n2s, alignment)
        payload = n1q + n1s + n2q + n2s

        return cls(
            w1_q_shape=s1q, w1_q_itemsize=int(q_itemsize), w1_q_offset=off1q, w1_q_nbytes=n1q,
            w1_s_shape=s1s, w1_s_itemsize=int(s_itemsize), w1_s_offset=off1s, w1_s_nbytes=n1s,
            w2_q_shape=s2q, w2_q_itemsize=int(q_itemsize), w2_q_offset=off2q, w2_q_nbytes=n2q,
            w2_s_shape=s2s, w2_s_itemsize=int(s_itemsize), w2_s_offset=off2s, w2_s_nbytes=n2s,
            alignment=int(alignment),
            payload_bytes=payload,
            slab_bytes=slab_bytes,
        )

    @classmethod
    def for_marlin(
        cls,
        hidden: int,
        intermediate: int,
        group_size: int = 128,
        alignment: int = SLAB_ALIGNMENT_BYTES,
    ) -> "ColdExpertSlabLayout":
        if hidden % 16 != 0 or intermediate % 16 != 0:
            raise ValueError(
                f"Marlin layout requires hidden ({hidden}) and intermediate ({intermediate}) divisible by 16"
            )
        if hidden % group_size != 0 or intermediate % group_size != 0:
            raise ValueError(
                f"Marlin layout requires hidden ({hidden}) and intermediate ({intermediate}) "
                f"divisible by group_size ({group_size})"
            )
        shapes = marlin_expert_shapes(hidden, intermediate, group_size)
        return cls.from_tensor_specs(
            shapes["w1_q"], shapes["w1_s"], shapes["w2_q"], shapes["w2_s"],
            q_itemsize=4, s_itemsize=2, alignment=alignment,
        )


def compute_cold_slab_layout(
    hidden: int,
    intermediate: int,
    group_size: int = 128,
    alignment: int = SLAB_ALIGNMENT_BYTES,
) -> ColdExpertSlabLayout:
    """Compute 256-byte-aligned Marlin cold-expert slab layout."""
    return ColdExpertSlabLayout.for_marlin(
        hidden=hidden,
        intermediate=intermediate,
        group_size=group_size,
        alignment=alignment,
    )


def pack_expert_into_slab(
    w1_q,
    w1_s,
    w2_q,
    w2_s,
    layout: ColdExpertSlabLayout,
    dst_slab=None,
):
    """Pack `(w1_q, w1_s, w2_q, w2_s)` into one contiguous aligned 1D `uint8` slab.

    Supports `torch.Tensor`, `numpy.ndarray`, and raw `bytes`/`bytearray`/`memoryview`.
    """
    if _is_torch_tensor(w1_q):
        import torch

        if dst_slab is None:
            dst_slab = torch.zeros((layout.slab_bytes,), dtype=torch.uint8, device=w1_q.device)
        if dst_slab.dtype != torch.uint8 or int(dst_slab.numel()) < layout.slab_bytes:
            raise ValueError(
                f"dst_slab must be uint8 with >= {layout.slab_bytes} bytes, "
                f"got {dst_slab.dtype} numel={dst_slab.numel()}"
            )
        for tensor, off, nb, expected_shape in (
            (w1_q, layout.w1_q_offset, layout.w1_q_nbytes, layout.w1_q_shape),
            (w1_s, layout.w1_s_offset, layout.w1_s_nbytes, layout.w1_s_shape),
            (w2_q, layout.w2_q_offset, layout.w2_q_nbytes, layout.w2_q_shape),
            (w2_s, layout.w2_s_offset, layout.w2_s_nbytes, layout.w2_s_shape),
        ):
            if tuple(int(d) for d in tensor.shape) != expected_shape:
                raise ValueError(f"Expected tensor shape {expected_shape}, got {tuple(tensor.shape)}")
            flat_u8 = tensor.contiguous().view(torch.uint8).reshape(-1)
            if int(flat_u8.numel()) != nb:
                raise ValueError(f"Expected {nb} bytes, got {int(flat_u8.numel())}")
            dst_slab[off : off + nb].copy_(flat_u8)
        return dst_slab

    if _is_numpy_array(w1_q):
        if dst_slab is None:
            dst_slab = np.zeros((layout.slab_bytes,), dtype=np.uint8)
        if dst_slab.dtype != np.uint8 or int(dst_slab.size) < layout.slab_bytes:
            raise ValueError(f"dst_slab must be uint8 with >= {layout.slab_bytes} bytes")
        for arr, off, nb, expected_shape in (
            (w1_q, layout.w1_q_offset, layout.w1_q_nbytes, layout.w1_q_shape),
            (w1_s, layout.w1_s_offset, layout.w1_s_nbytes, layout.w1_s_shape),
            (w2_q, layout.w2_q_offset, layout.w2_q_nbytes, layout.w2_q_shape),
            (w2_s, layout.w2_s_offset, layout.w2_s_nbytes, layout.w2_s_shape),
        ):
            if tuple(int(d) for d in arr.shape) != expected_shape:
                raise ValueError(f"Expected array shape {expected_shape}, got {arr.shape}")
            raw = np.ascontiguousarray(arr).view(np.uint8).reshape(-1)
            if int(raw.size) != nb:
                raise ValueError(f"Expected {nb} bytes, got {int(raw.size)}")
            dst_slab[off : off + nb] = raw
        return dst_slab

    # Stdlib bytes/bytearray/memoryview path
    if dst_slab is None:
        dst_slab = bytearray(layout.slab_bytes)
    if len(dst_slab) < layout.slab_bytes:
        raise ValueError(f"dst_slab too small: {len(dst_slab)} < {layout.slab_bytes}")
    for buf, off, nb in (
        (w1_q, layout.w1_q_offset, layout.w1_q_nbytes),
        (w1_s, layout.w1_s_offset, layout.w1_s_nbytes),
        (w2_q, layout.w2_q_offset, layout.w2_q_nbytes),
        (w2_s, layout.w2_s_offset, layout.w2_s_nbytes),
    ):
        mv = memoryview(buf).cast("B")
        if len(mv) != nb:
            raise ValueError(f"Expected {nb} bytes, got {len(mv)}")
        dst_slab[off : off + nb] = mv
    return dst_slab


def unpack_expert_slab_views(slab_1d, layout: ColdExpertSlabLayout):
    """Return zero-copy typed views `(w1_q, w1_s, w2_q, w2_s)` from a packed 1D `uint8` slab."""
    if _is_torch_tensor(slab_1d):
        import torch

        q_dtype = torch.int32 if layout.w1_q_itemsize == 4 else torch.uint8
        s_dtype = torch.float16 if layout.w1_s_itemsize == 2 else torch.float32
        w1_q = slab_1d[layout.w1_q_offset : layout.w1_q_offset + layout.w1_q_nbytes].view(q_dtype).view(layout.w1_q_shape)
        w1_s = slab_1d[layout.w1_s_offset : layout.w1_s_offset + layout.w1_s_nbytes].view(s_dtype).view(layout.w1_s_shape)
        w2_q = slab_1d[layout.w2_q_offset : layout.w2_q_offset + layout.w2_q_nbytes].view(q_dtype).view(layout.w2_q_shape)
        w2_s = slab_1d[layout.w2_s_offset : layout.w2_s_offset + layout.w2_s_nbytes].view(s_dtype).view(layout.w2_s_shape)
        return w1_q, w1_s, w2_q, w2_s

    if _is_numpy_array(slab_1d):
        q_dtype = np.int32 if layout.w1_q_itemsize == 4 else np.uint8
        s_dtype = np.float16 if layout.w1_s_itemsize == 2 else np.float32
        w1_q = slab_1d[layout.w1_q_offset : layout.w1_q_offset + layout.w1_q_nbytes].view(q_dtype).reshape(layout.w1_q_shape)
        w1_s = slab_1d[layout.w1_s_offset : layout.w1_s_offset + layout.w1_s_nbytes].view(s_dtype).reshape(layout.w1_s_shape)
        w2_q = slab_1d[layout.w2_q_offset : layout.w2_q_offset + layout.w2_q_nbytes].view(q_dtype).reshape(layout.w2_q_shape)
        w2_s = slab_1d[layout.w2_s_offset : layout.w2_s_offset + layout.w2_s_nbytes].view(s_dtype).reshape(layout.w2_s_shape)
        return w1_q, w1_s, w2_q, w2_s

    mv = memoryview(slab_1d).cast("B")
    return (
        mv[layout.w1_q_offset : layout.w1_q_offset + layout.w1_q_nbytes],
        mv[layout.w1_s_offset : layout.w1_s_offset + layout.w1_s_nbytes],
        mv[layout.w2_q_offset : layout.w2_q_offset + layout.w2_q_nbytes],
        mv[layout.w2_s_offset : layout.w2_s_offset + layout.w2_s_nbytes],
    )


class ContiguousColdExpertSlabPool:
    """Single contiguous `[num_experts, slab_bytes]` uint8 pool for 1-DMA-per-expert copies."""

    def __init__(
        self,
        num_experts: int,
        layout: ColdExpertSlabLayout,
        *,
        device: str = "cpu",
        pin_memory: bool = False,
        exact_pin: bool = True,
    ) -> None:
        import torch

        self.num_experts = int(num_experts)
        self.layout = layout
        self.device = torch.device(device)
        self.exact_pin = bool(exact_pin)
        self.pin_info: Optional[PinnedAllocationInfo] = None
        if pin_memory and self.device.type == "cpu":
            self.slabs, self.pin_info = allocate_exact_pinned_tensor(
                (self.num_experts, layout.slab_bytes),
                dtype=torch.uint8,
                alignment=layout.alignment,
                exact_pin=self.exact_pin,
                fallback_to_torch_pin=True,
                allow_pageable_fallback=self.exact_pin,
                return_info=True,
            )
        else:
            self.slabs = torch.empty(
                (self.num_experts, layout.slab_bytes),
                dtype=torch.uint8,
                device=self.device,
            )
        self.copy_calls = 0

    @property
    def total_bytes(self) -> int:
        return int(self.slabs.numel())

    def pack_expert(self, expert_idx: int, w1_q, w1_s, w2_q, w2_s) -> None:
        pack_expert_into_slab(w1_q, w1_s, w2_q, w2_s, self.layout, dst_slab=self.slabs[expert_idx])

    def expert_views(self, expert_idx: int):
        return unpack_expert_slab_views(self.slabs[expert_idx], self.layout)

    def copy_expert_to(
        self,
        dst: "ContiguousColdExpertSlabPool",
        dst_slot: int,
        src_expert: int,
        *,
        non_blocking: bool = True,
    ) -> None:
        """Issue exactly 1 contiguous `.copy_()` per expert (replacing 4 separate tensor copies)."""
        if dst.layout != self.layout:
            raise ValueError("Source and destination slab layouts do not match")
        dst.slabs[dst_slot].copy_(self.slabs[src_expert], non_blocking=non_blocking)
        self.copy_calls += 1

    def as_stacked_strided_views(self):
        """Return zero-copy `[E, *shape]` strided views backed by `self.slabs` (no duplicate RAM)."""
        import torch

        ly = self.layout
        q_dtype = torch.int32 if ly.w1_q_itemsize == 4 else torch.uint8
        s_dtype = torch.float16 if ly.w1_s_itemsize == 2 else torch.float32
        e = self.num_experts

        def _view_field(off: int, nb: int, dtype, shape: Tuple[int, ...]):
            if e == 0:
                return torch.empty((0, *shape), dtype=dtype, device=self.device)
            return self.slabs[:, off : off + nb].view(dtype).unflatten(1, shape)

        return (
            _view_field(ly.w1_q_offset, ly.w1_q_nbytes, q_dtype, ly.w1_q_shape),
            _view_field(ly.w1_s_offset, ly.w1_s_nbytes, s_dtype, ly.w1_s_shape),
            _view_field(ly.w2_q_offset, ly.w2_q_nbytes, q_dtype, ly.w2_q_shape),
            _view_field(ly.w2_s_offset, ly.w2_s_nbytes, s_dtype, ly.w2_s_shape),
        )


def partition_cold_experts_ep(
    unique_eids: Sequence[int],
    counts: Sequence[int],
    num_gpus: int = 2,
    balance_by: str = "experts_then_tokens",
) -> List[List[int]]:
    """Partition unique cold experts across `num_gpus` GPUs for concurrent PCIe H2D.

    Default `balance_by="experts_then_tokens"` enforces cardinality balance
    (`max_len - min_len <= 1`, delivering the `2.0x` wire ceiling across 2 PCIe links)
    while simultaneously balancing token counts via LPT (longest-processing-time first).
    """
    if num_gpus <= 0:
        raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")
    if len(unique_eids) != len(counts):
        raise ValueError(
            f"unique_eids length ({len(unique_eids)}) != counts length ({len(counts)})"
        )
    if balance_by not in ("experts_then_tokens", "tokens_then_experts"):
        raise ValueError(f"Unsupported balance_by={balance_by!r}")

    buckets: List[List[int]] = [[] for _ in range(num_gpus)]
    exp_loads = [0] * num_gpus
    tok_loads = [0] * num_gpus

    pairs = sorted(
        ((int(e), int(c)) for e, c in zip(unique_eids, counts)),
        key=lambda ec: (-ec[1], ec[0]),
    )
    for eid, cnt in pairs:
        if balance_by == "experts_then_tokens":
            target = min(range(num_gpus), key=lambda r: (exp_loads[r], tok_loads[r], r))
        else:
            target = min(range(num_gpus), key=lambda r: (tok_loads[r], exp_loads[r], r))
        buckets[target].append(eid)
        exp_loads[target] += 1
        tok_loads[target] += cnt

    for b in buckets:
        b.sort()
    return buckets


def shard_swiglu_weights_tp(w1, w2, num_gpus: int = 2) -> List[Tuple[Any, Any]]:
    """Shard SwiGLU `(w1 [2*I, H], w2 [H, I])` along intermediate dim `I` for TP=`num_gpus`.

    Preserves exact mathematical equality:
        sum_r (silu(x @ gate_r^T) * (x @ up_r^T)) @ w2_r^T == (silu(x @ gate^T) * (x @ up^T)) @ w2^T
    """
    if num_gpus <= 0:
        raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")

    if _is_torch_tensor(w1):
        import torch

        two_i, hidden = int(w1.shape[0]), int(w1.shape[1])
        if two_i % 2 != 0:
            raise ValueError(f"w1 rows ({two_i}) must be even (2 * I)")
        inter = two_i // 2
        if tuple(int(d) for d in w2.shape) != (hidden, inter):
            raise ValueError(f"w2 shape {tuple(w2.shape)} != ({hidden}, {inter})")
        if inter % num_gpus != 0:
            raise ValueError(f"intermediate ({inter}) must be divisible by num_gpus ({num_gpus})")
        i_local = inter // num_gpus
        shards = []
        for r in range(num_gpus):
            lo, hi = r * i_local, (r + 1) * i_local
            w1_r = torch.cat([w1[lo:hi, :], w1[inter + lo : inter + hi, :]], dim=0).contiguous()
            w2_r = w2[:, lo:hi].contiguous()
            shards.append((w1_r, w2_r))
        return shards

    if _is_numpy_array(w1):
        two_i, hidden = int(w1.shape[0]), int(w1.shape[1])
        if two_i % 2 != 0:
            raise ValueError(f"w1 rows ({two_i}) must be even (2 * I)")
        inter = two_i // 2
        if tuple(int(d) for d in w2.shape) != (hidden, inter):
            raise ValueError(f"w2 shape {w2.shape} != ({hidden}, {inter})")
        if inter % num_gpus != 0:
            raise ValueError(f"intermediate ({inter}) must be divisible by num_gpus ({num_gpus})")
        i_local = inter // num_gpus
        shards = []
        for r in range(num_gpus):
            lo, hi = r * i_local, (r + 1) * i_local
            w1_r = np.ascontiguousarray(np.concatenate([w1[lo:hi, :], w1[inter + lo : inter + hi, :]], axis=0))
            w2_r = np.ascontiguousarray(w2[:, lo:hi])
            shards.append((w1_r, w2_r))
        return shards

    # Pure-Python nested list path
    w1_rows = [list(r) for r in w1]
    w2_rows = [list(r) for r in w2]
    two_i = len(w1_rows)
    if two_i % 2 != 0:
        raise ValueError(f"w1 rows ({two_i}) must be even (2 * I)")
    inter = two_i // 2
    if inter % num_gpus != 0:
        raise ValueError(f"intermediate ({inter}) must be divisible by num_gpus ({num_gpus})")
    i_local = inter // num_gpus
    shards = []
    for r in range(num_gpus):
        lo, hi = r * i_local, (r + 1) * i_local
        w1_r = w1_rows[lo:hi] + w1_rows[inter + lo : inter + hi]
        w2_r = [row[lo:hi] for row in w2_rows]
        shards.append((w1_r, w2_r))
    return shards


def route_cold_experts_auto(
    unique_eids: Sequence[int],
    counts: Sequence[int],
    *,
    cpu_crossover_tokens: int = 16,
    avx2_available: bool = True,
    num_gpus: int = 2,
) -> Tuple[List[int], List[int]]:
    """Split unique cold experts into `(cpu_eids, gpu_eids)` for `cold_mode='auto'`.

    Experts with `tokens_for_expert <= cpu_crossover_tokens` execute directly on host DDR4
    via AVX2 when `avx2_available` is True (avoiding 17.4 MiB PCIe transfer for tiny T);
    heavier experts execute via GPU (`ep2_split` when `num_gpus >= 2`, else `gpu0_legacy`).
    """
    if len(unique_eids) != len(counts):
        raise ValueError(
            f"unique_eids length ({len(unique_eids)}) != counts length ({len(counts)})"
        )
    if num_gpus <= 0:
        raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")

    cpu_eids: List[int] = []
    gpu_eids: List[int] = []
    use_cpu = bool(avx2_available) and int(cpu_crossover_tokens) > 0
    threshold = int(cpu_crossover_tokens)
    for eid, cnt in zip(unique_eids, counts):
        if use_cpu and int(cnt) <= threshold:
            cpu_eids.append(int(eid))
        else:
            gpu_eids.append(int(eid))
    return cpu_eids, gpu_eids


@dataclass
class LayerBalanceSummary:
    world_size: int
    num_layers: int
    raw_mean_imb: float
    raw_max_imb: float
    evenmoe_eplb_mean_imb: float
    llep_mean_imb: float
    easybalance_mean_imb: float


class EvenMoEBenchmarkBridge:
    """Evaluates EvenMoE EPLB vs GPU LLEP vs EasyBalance across a 43-layer 384-expert MoE trace."""

    def __init__(self, redundant_slots_per_rank: int = 2) -> None:
        self.redundant_slots_per_rank = redundant_slots_per_rank

    def evaluate_profile(self, profile_matrix: Any, world_size: int = 8) -> LayerBalanceSummary:
        if np is None:
            raise ImportError("numpy is required for EvenMoEBenchmarkBridge.evaluate_profile")
        import torch
        from evenmoe import MoELoadBalancer  # type: ignore
        from evenmoe.adapters.sglang import to_placement_request  # type: ignore

        num_layers, num_experts = profile_matrix.shape
        exp_per_rank = num_experts // world_size
        phys_experts = num_experts + world_size * self.redundant_slots_per_rank
        local_phys = phys_experts // world_size

        # Raw static EP imbalance per layer
        raw_imbs = []
        for l in range(num_layers):
            row = profile_matrix[l]
            s = float(row.sum())
            if s <= 0:
                continue
            r_loads = [float(row[r * exp_per_rank : (r + 1) * exp_per_rank].sum()) for r in range(world_size)]
            raw_imbs.append(max(r_loads) / (s / world_size))

        # 1. EvenMoE EPLB placement (spreads logical hot experts across phys_experts slots)
        counts_t = torch.from_numpy(profile_matrix.astype(np.int64))
        req = to_placement_request(
            counts_t,
            num_physical_experts=phys_experts,
            num_local_physical_experts=local_phys,
            num_groups=world_size,
            num_nodes=1,
            algorithm="auto",
        )
        plan = MoELoadBalancer().plan_placement(req)
        p2l = plan.physical_to_logical_map.cpu().numpy()  # [num_layers, phys_experts]

        eplb_imbs = []
        for l in range(num_layers):
            row = profile_matrix[l]
            s = float(row.sum())
            if s <= 0:
                continue
            rep_counts = np.bincount(p2l[l], minlength=num_experts).astype(np.float64)
            rank_loads = []
            for r in range(world_size):
                slot_eids = p2l[l, r * local_phys : (r + 1) * local_phys]
                rank_loads.append(float(sum(row[e] / max(1.0, rep_counts[e]) for e in slot_eids)))
            eplb_imbs.append(max(rank_loads) / (s / world_size))

        # 2. GPU LLEP (on-the-fly dynamic slot assignment on scaled micro-batch)
        topo = load_topology_config("2x_v100_nv6" if world_size == 2 else "8x_v100_sxm2")
        llep_imbs = []
        for l in range(num_layers):
            row = profile_matrix[l]
            s = float(row.sum())
            if s <= 0:
                continue
            scale = (8192.0 * world_size) / s
            scaled = [max(0, int(round(float(x) * scale))) for x in row]
            per_r = [scaled] + [[0] * num_experts for _ in range(world_size - 1)]
            lp = plan_llep_reference(per_r, topo)
            tot = max(sum(lp.rank_total_load), 1)
            llep_imbs.append(max(lp.rank_total_load) / (tot / world_size))

        # 3. EasyBalance (cross-layer microbatch pairing across adjacent layers)
        eb = EasyBalanceScheduler(world_size=world_size)
        pending = []
        for l in range(num_layers):
            row = profile_matrix[l]
            if row.sum() <= 0:
                continue
            r_loads = [int(row[r * exp_per_rank : (r + 1) * exp_per_rank].sum()) for r in range(world_size)]
            pending.append((0, l, r_loads))
        eb_steps = eb.schedule(pending, max_joint_items=2)
        eb_imbs = [st.imbalance_ratio for st in eb_steps]

        return LayerBalanceSummary(
            world_size=world_size,
            num_layers=len(raw_imbs),
            raw_mean_imb=round(float(np.mean(raw_imbs)), 3),
            raw_max_imb=round(float(np.max(raw_imbs)), 3),
            evenmoe_eplb_mean_imb=round(float(np.mean(eplb_imbs)), 3),
            llep_mean_imb=round(float(np.mean(llep_imbs)), 3),
            easybalance_mean_imb=round(float(np.mean(eb_imbs)), 3),
        )


class HybridV100OffloadEngine:
    """2-Tier Hybrid MoE Engine for 100B+ models on 2x 16 GB V100s (32 GB aggregate HBM2):

    - Tier 1 (Pinned in V100 HBM2, TP=2 across GPU 0 & GPU 1):
      Hot experts + shared expert sharded along intermediate dim (I_local = I // 2) and summed via NCCL.
      Zero routing skew and 2.18 TB/s combined HBM2 bandwidth.
    - Tier 2 (Pinned Host RAM -> MarlinSharedForeignSlotPool[bank] async H2D prefetch, or host AVX2):
      Cold Marlin uint4b8 experts stored in single 256-byte-aligned contiguous pinned host slabs
      (1 `.copy_(..., non_blocking=True)` per expert) and executed via `cold_mode`:
      `gpu0_legacy` | `ep2_split` | `tp2_split` | `cpu_avx2` | `auto`.
    """

    def __init__(
        self,
        native: VoltaMoeNative,
        hidden: int,
        intermediate: int,
        num_hot_experts: int,
        num_cold_experts: int,
        num_slots_per_bank: int = 8,
        group_size: int = 128,
        seed: int = 7,
        keep_vram_ref: bool = False,
        *,
        cold_mode: str = "gpu0_legacy",
        cpu_crossover_tokens: int = 16,
        use_contiguous_slab: bool = True,
        slab_alignment: int = SLAB_ALIGNMENT_BYTES,
        exact_pin: bool = True,
        avx2_backend: Optional[Avx2ColdExpertBackend] = None,
        num_cold_gpus: Optional[int] = None,
        build_tp2_cold_slabs: Optional[bool] = None,
        build_avx2_cold_weights: Optional[bool] = None,
        allow_avx2_reference_in_auto: bool = False,
    ) -> None:
        import torch
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new

        assert intermediate % (2 * group_size) == 0, (
            f"I={intermediate} must be divisible by 2*group_size={2*group_size} for TP=2"
        )
        self.cold_mode = validate_cold_mode(cold_mode)
        self.cpu_crossover_tokens = int(cpu_crossover_tokens)
        self.use_contiguous_slab = bool(use_contiguous_slab)
        self.slab_alignment = int(slab_alignment)
        self.exact_pin = bool(exact_pin)
        self.allow_avx2_reference_in_auto = bool(allow_avx2_reference_in_auto)
        self.avx2_backend = avx2_backend if avx2_backend is not None else Avx2ColdExpertBackend.try_load()

        avail_gpus = max(1, int(torch.cuda.device_count()))
        self.num_cold_gpus = min(avail_gpus, 2 if num_cold_gpus is None else max(1, int(num_cold_gpus)))

        self.native = native
        self.hidden = hidden
        self.intermediate = intermediate
        self.tp_intermediate = intermediate // 2
        self.num_hot = num_hot_experts
        self.num_cold = num_cold_experts
        self.num_experts = num_hot_experts + num_cold_experts
        self.group_size = group_size
        self.num_slots = num_slots_per_bank

        want_tp2 = (self.cold_mode == "tp2_split") if build_tp2_cold_slabs is None else bool(build_tp2_cold_slabs)
        want_avx2 = (
            self.cold_mode in ("cpu_avx2", "auto")
            if build_avx2_cold_weights is None
            else bool(build_avx2_cold_weights)
        )

        self.cold_slab_layout = compute_cold_slab_layout(
            hidden, intermediate, group_size=group_size, alignment=self.slab_alignment
        )
        self.cold_tp_slab_layout = compute_cold_slab_layout(
            hidden, self.tp_intermediate, group_size=group_size, alignment=self.slab_alignment
        )

        torch.manual_seed(seed)
        # Tier 1 Hot experts: quantize in chunks to avoid temporary VRAM spikes, sharded TP=2 along intermediate dim
        hot_w1_parts: List[List[object]] = [[], []]
        hot_w1s_parts: List[List[object]] = [[], []]
        hot_w2_parts: List[List[object]] = [[], []]
        hot_w2s_parts: List[List[object]] = [[], []]
        for start in range(0, num_hot_experts, 16):
            cnt = min(16, num_hot_experts - start)
            w1_h = torch.randn((cnt, 2 * intermediate, hidden), dtype=torch.float16, device="cuda:0") * 0.03
            w2_h = torch.randn((cnt, hidden, intermediate), dtype=torch.float16, device="cuda:0") * 0.03
            for r in range(2):
                g_sl = w1_h[:, r * self.tp_intermediate : (r + 1) * self.tp_intermediate, :]
                u_sl = w1_h[:, intermediate + r * self.tp_intermediate : intermediate + (r + 1) * self.tp_intermediate, :]
                w1_r = torch.cat([g_sl, u_sl], dim=1).to(f"cuda:{r}").contiguous()
                w2_r = w2_h[:, :, r * self.tp_intermediate : (r + 1) * self.tp_intermediate].to(f"cuda:{r}").contiguous()
                hb = quantize_experts_to_marlin_u4b8(w1_r, w2_r, group_size=group_size)
                hot_w1_parts[r].append(hb.w1_q); hot_w1s_parts[r].append(hb.w1_s)
                hot_w2_parts[r].append(hb.w2_q); hot_w2s_parts[r].append(hb.w2_s)
            del w1_h, w2_h
        self.hot_tp_banks: List[MarlinExpertBank] = [
            MarlinExpertBank(
                w1_q=torch.cat(hot_w1_parts[r], dim=0).contiguous(),
                w1_s=torch.cat(hot_w1s_parts[r], dim=0).contiguous(),
                w2_q=torch.cat(hot_w2_parts[r], dim=0).contiguous(),
                w2_s=torch.cat(hot_w2s_parts[r], dim=0).contiguous(),
                hidden=hidden,
                intermediate=self.tp_intermediate,
                group_size=group_size,
            )
            for r in range(2)
        ]

        # Tier 2 Cold experts quantized in small GPU chunks directly into pinned CPU RAM
        self.cold_host_slab_pool: Optional[ContiguousColdExpertSlabPool] = None
        if self.use_contiguous_slab:
            self.cold_host_slab_pool = ContiguousColdExpertSlabPool(
                num_cold_experts,
                self.cold_slab_layout,
                device="cpu",
                pin_memory=True,
                exact_pin=self.exact_pin,
            )
        self.cold_tp_host_slab_pools: Optional[List[ContiguousColdExpertSlabPool]] = (
            [
                ContiguousColdExpertSlabPool(
                    num_cold_experts,
                    self.cold_tp_slab_layout,
                    device="cpu",
                    pin_memory=True,
                    exact_pin=self.exact_pin,
                )
                for _ in range(2)
            ]
            if want_tp2
            else None
        )
        self.cold_avx2_experts: Optional[List[RowMajorU4B8Expert]] = [] if want_avx2 else None

        cw1q_l, cw1s_l, cw2q_l, cw2s_l = [], [], [], []
        for start in range(0, num_cold_experts, 16):
            cnt = min(16, num_cold_experts - start)
            w1_c = torch.randn((cnt, 2 * intermediate, hidden), dtype=torch.float16, device="cuda:0") * 0.03
            w2_c = torch.randn((cnt, hidden, intermediate), dtype=torch.float16, device="cuda:0") * 0.03
            cb = quantize_experts_to_marlin_u4b8(w1_c, w2_c, group_size=group_size)
            cb_w1q_cpu = cb.w1_q.cpu()
            cb_w1s_cpu = cb.w1_s.cpu()
            cb_w2q_cpu = cb.w2_q.cpu()
            cb_w2s_cpu = cb.w2_s.cpu()
            if self.cold_host_slab_pool is not None:
                for local_i in range(cnt):
                    self.cold_host_slab_pool.pack_expert(
                        start + local_i,
                        cb_w1q_cpu[local_i], cb_w1s_cpu[local_i],
                        cb_w2q_cpu[local_i], cb_w2s_cpu[local_i],
                    )
            else:
                cw1q_l.append(cb_w1q_cpu); cw1s_l.append(cb_w1s_cpu)
                cw2q_l.append(cb_w2q_cpu); cw2s_l.append(cb_w2s_cpu)

            if self.cold_tp_host_slab_pools is not None:
                for r in range(2):
                    g_sl = w1_c[:, r * self.tp_intermediate : (r + 1) * self.tp_intermediate, :]
                    u_sl = w1_c[:, intermediate + r * self.tp_intermediate : intermediate + (r + 1) * self.tp_intermediate, :]
                    w1_cr = torch.cat([g_sl, u_sl], dim=1).contiguous()
                    w2_cr = w2_c[:, :, r * self.tp_intermediate : (r + 1) * self.tp_intermediate].contiguous()
                    cb_r = quantize_experts_to_marlin_u4b8(w1_cr, w2_cr, group_size=group_size)
                    r1q, r1s, r2q, r2s = cb_r.w1_q.cpu(), cb_r.w1_s.cpu(), cb_r.w2_q.cpu(), cb_r.w2_s.cpu()
                    for local_i in range(cnt):
                        self.cold_tp_host_slab_pools[r].pack_expert(
                            start + local_i, r1q[local_i], r1s[local_i], r2q[local_i], r2s[local_i]
                        )
                    del w1_cr, w2_cr, cb_r

            if self.cold_avx2_experts is not None:
                w1_cpu = w1_c.cpu()
                w2_cpu = w2_c.cpu()
                for local_i in range(cnt):
                    aw1q, aw1s = pack_rowmajor_u4b8(w1_cpu[local_i], group_size=group_size)
                    aw2q, aw2s = pack_rowmajor_u4b8(w2_cpu[local_i], group_size=group_size)
                    self.cold_avx2_experts.append(
                        RowMajorU4B8Expert(
                            w1_q=aw1q, w1_s=aw1s, w2_q=aw2q, w2_s=aw2s,
                            hidden=hidden, intermediate=intermediate, group_size=group_size,
                        )
                    )
                del w1_cpu, w2_cpu

            del w1_c, w2_c, cb
        torch.cuda.empty_cache()

        self.cold_host_pin_info: Dict[str, Any] = {}
        if self.cold_tp_host_slab_pools is not None:
            self.cold_host_pin_info["cold_tp_slabs"] = [
                p.pin_info for p in self.cold_tp_host_slab_pools
            ]
        if self.cold_host_slab_pool is not None:
            self.cold_host_pin_info["cold_slab"] = self.cold_host_slab_pool.pin_info
            # Zero-copy strided views backed by the single pinned host slab (no duplicate RAM).
            (
                self.cold_host_w1_q,
                self.cold_host_w1_s,
                self.cold_host_w2_q,
                self.cold_host_w2_s,
            ) = self.cold_host_slab_pool.as_stacked_strided_views()
        elif self.exact_pin:
            self.cold_host_w1_q, info_1q = concat_exact_pinned(
                cw1q_l, dim=0, alignment=self.slab_alignment, exact_pin=True, return_info=True
            )
            self.cold_host_w1_s, info_1s = concat_exact_pinned(
                cw1s_l, dim=0, alignment=self.slab_alignment, exact_pin=True, return_info=True
            )
            self.cold_host_w2_q, info_2q = concat_exact_pinned(
                cw2q_l, dim=0, alignment=self.slab_alignment, exact_pin=True, return_info=True
            )
            self.cold_host_w2_s, info_2s = concat_exact_pinned(
                cw2s_l, dim=0, alignment=self.slab_alignment, exact_pin=True, return_info=True
            )
            self.cold_host_pin_info["cold_tensors"] = {
                "w1_q": info_1q,
                "w1_s": info_1s,
                "w2_q": info_2q,
                "w2_s": info_2s,
            }
        else:
            self.cold_host_w1_q = torch.cat(cw1q_l, dim=0).pin_memory()
            self.cold_host_w1_s = torch.cat(cw1s_l, dim=0).pin_memory()
            self.cold_host_w2_q = torch.cat(cw2q_l, dim=0).pin_memory()
            self.cold_host_w2_s = torch.cat(cw2s_l, dim=0).pin_memory()

        if keep_vram_ref:
            self.cold_bank_ref = MarlinExpertBank(
                w1_q=self.cold_host_w1_q.contiguous().to("cuda:0"),
                w1_s=self.cold_host_w1_s.contiguous().to("cuda:0"),
                w2_q=self.cold_host_w2_q.contiguous().to("cuda:0"),
                w2_s=self.cold_host_w2_s.contiguous().to("cuda:0"),
                hidden=hidden, intermediate=intermediate, group_size=group_size,
            )
        else:
            self.cold_bank_ref = None

        # Double-buffered foreign slots on GPU 0 (additional GPUs allocated lazily for ep2_split/auto).
        self.cold_pools: List[Optional[MarlinSharedForeignSlotPool]] = [None] * max(2, self.num_cold_gpus)
        self.cold_device_slab_banks: List[Optional[List[ContiguousColdExpertSlabPool]]] = [
            None
        ] * max(2, self.num_cold_gpus)
        self._ensure_gpu_cold_pool(0)
        self.cold_pool = self.cold_pools[0]
        assert self.cold_pool is not None

        if self.cold_mode in ("ep2_split", "auto"):
            for r in range(1, self.num_cold_gpus):
                self._ensure_gpu_cold_pool(r)

        self.cold_tp_pools: Optional[List[MarlinSharedForeignSlotPool]] = None
        self.cold_tp_device_slab_banks: Optional[List[List[ContiguousColdExpertSlabPool]]] = None
        if want_tp2:
            self._ensure_tp2_cold_pools()

        num_streams = max(2, self.num_cold_gpus)
        self.workspaces = [
            marlin_make_workspace_new(torch.device(f"cuda:{r}"), 4)
            for r in range(num_streams)
        ]
        self.comp_streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(num_streams)]
        self.h2d_streams = [torch.cuda.Stream(device=f"cuda:{r}", priority=-1) for r in range(num_streams)]
        self.h2d_stream = self.h2d_streams[0]
        self.d2h_stream = torch.cuda.Stream(device="cuda:0", priority=-1)
        self._keepalive_hot = None
        self.last_cold_stats: Dict[str, Any] = {}

    def _ensure_gpu_cold_pool(self, rank: int) -> MarlinSharedForeignSlotPool:
        pool = self.cold_pools[rank]
        if pool is None:
            pool = MarlinSharedForeignSlotPool(
                device_id=rank,
                num_slots=self.num_slots,
                hidden=self.hidden,
                intermediate=self.intermediate,
                group_size=self.group_size,
                num_banks=2,
                native=None,
            )
            self.cold_pools[rank] = pool
        if self.use_contiguous_slab and self.cold_device_slab_banks[rank] is None:
            self.cold_device_slab_banks[rank] = [
                ContiguousColdExpertSlabPool(
                    self.num_slots, self.cold_slab_layout, device=f"cuda:{rank}", pin_memory=False
                )
                for _ in range(2)
            ]
        return pool

    def _ensure_tp2_cold_pools(self) -> None:
        if self.cold_tp_pools is not None:
            return
        self.cold_tp_pools = [
            MarlinSharedForeignSlotPool(
                device_id=r,
                num_slots=self.num_slots,
                hidden=self.hidden,
                intermediate=self.tp_intermediate,
                group_size=self.group_size,
                num_banks=2,
                native=None,
            )
            for r in range(2)
        ]
        self.cold_tp_device_slab_banks = [
            [
                ContiguousColdExpertSlabPool(
                    self.num_slots, self.cold_tp_slab_layout, device=f"cuda:{r}", pin_memory=False
                )
                for _ in range(2)
            ]
            for r in range(2)
        ]

    def _can_run_cpu_avx2(self, *, for_auto: bool = False) -> bool:
        if self.cold_avx2_experts is None:
            return False
        if for_auto and not self.allow_avx2_reference_in_auto:
            return self.avx2_backend.is_native_available
        return True

    def _run_hot_tp2(self, x_hot0, ids_hot0, w_hot0, sync: bool = False):
        import torch

        if x_hot0.shape[0] == 0:
            return torch.zeros_like(x_hot0)
        x1 = x_hot0.to("cuda:1")
        ids1 = ids_hot0.to("cuda:1")
        w1 = w_hot0.to("cuda:1")

        outs = []
        for r, (xr, ir, wr) in enumerate(((x_hot0, ids_hot0, w_hot0), (x1, ids1, w1))):
            b = self.hot_tp_banks[r]
            with torch.cuda.device(r):
                def_s = torch.cuda.current_stream(r)
                self.comp_streams[r].wait_stream(def_s)
                xr.record_stream(self.comp_streams[r])
                ir.record_stream(self.comp_streams[r])
                wr.record_stream(self.comp_streams[r])
                with torch.cuda.stream(self.comp_streams[r]):
                    yr = _run_marlin_expert_subset(
                        xr, b.w1_q, b.w1_s, b.w2_q, b.w2_s, ir, wr,
                        self.workspaces[r], self.num_hot,
                    )
                def_s.wait_stream(self.comp_streams[r])
                yr.record_stream(def_s)
                outs.append(yr)
        # Keep GPU 1 inputs & buffer alive across async NCCL until GPU 1 sync completes
        self._keepalive_hot = (x1, ids1, w1, outs[1])
        # AllReduce TP=2 partial results using NCCL (fastest on NV6!)
        torch.cuda.nccl.all_reduce(outs)
        if sync:
            torch.cuda.synchronize(0)
            torch.cuda.synchronize(1)
            self._keepalive_hot = None
        return outs[0]

    def _copy_chunk_to_bank(
        self,
        bank_idx: int,
        chunk_eids: List[int],
        non_blocking: bool,
        *,
        rank: int = 0,
    ) -> int:
        """Transfer `chunk_eids` from pinned host RAM to `rank`'s foreign bank.

        When `use_contiguous_slab=True`, issues exactly **1** PCIe `.copy_()` per expert
        into `cold_device_slab_banks[rank][bank_idx]`, returning the exact H2D copy count.
        """
        pool = self._ensure_gpu_cold_pool(rank)
        dev_slabs = self.cold_device_slab_banks[rank]
        if self.cold_host_slab_pool is not None and dev_slabs is not None:
            dst_slab_pool = dev_slabs[bank_idx]
            for slot_i, global_e in enumerate(chunk_eids):
                ce = int(global_e) - self.num_hot
                assert 0 <= ce < self.num_cold, (
                    f"Cold expert {global_e} out of bounds [{self.num_hot}, {self.num_hot + self.num_cold})"
                )
                self.cold_host_slab_pool.copy_expert_to(
                    dst_slab_pool, slot_i, ce, non_blocking=non_blocking
                )
            return len(chunk_eids)

        for slot_i, global_e in enumerate(chunk_eids):
            ce = int(global_e) - self.num_hot
            assert 0 <= ce < self.num_cold, (
                f"Cold expert {global_e} out of bounds [{self.num_hot}, {self.num_hot + self.num_cold})"
            )
            pool.w1_q_banks[bank_idx][slot_i].copy_(self.cold_host_w1_q[ce], non_blocking=non_blocking)
            pool.w1_s_banks[bank_idx][slot_i].copy_(self.cold_host_w1_s[ce], non_blocking=non_blocking)
            pool.w2_q_banks[bank_idx][slot_i].copy_(self.cold_host_w2_q[ce], non_blocking=non_blocking)
            pool.w2_s_banks[bank_idx][slot_i].copy_(self.cold_host_w2_s[ce], non_blocking=non_blocking)
        return 4 * len(chunk_eids)

    def _run_marlin_from_bank(
        self,
        *,
        rank: int,
        bank_idx: int,
        chunk_len: int,
        x_sub,
        slot_sub,
        w_sub,
        pool: MarlinSharedForeignSlotPool,
        dev_slab_pool: Optional[ContiguousColdExpertSlabPool],
    ):
        """Execute `fused_marlin_moe` from a staged slab bank (zero D2D copy for single expert)."""
        if dev_slab_pool is not None:
            if chunk_len == 1:
                w1q_v, w1s_v, w2q_v, w2s_v = dev_slab_pool.expert_views(0)
                return _run_marlin_expert_subset(
                    x_sub,
                    w1q_v.unsqueeze(0),
                    w1s_v.unsqueeze(0),
                    w2q_v.unsqueeze(0),
                    w2s_v.unsqueeze(0),
                    slot_sub,
                    w_sub,
                    self.workspaces[rank],
                    1,
                )
            # Multi-expert chunk: fast on-HBM2 D2D scatter (900 GB/s, ~19 us/expert)
            # into contiguous [num_slots, ...] tensors required by fused_marlin_moe.
            for slot_i in range(chunk_len):
                w1q_v, w1s_v, w2q_v, w2s_v = dev_slab_pool.expert_views(slot_i)
                pool.w1_q_banks[bank_idx][slot_i].copy_(w1q_v, non_blocking=True)
                pool.w1_s_banks[bank_idx][slot_i].copy_(w1s_v, non_blocking=True)
                pool.w2_q_banks[bank_idx][slot_i].copy_(w2q_v, non_blocking=True)
                pool.w2_s_banks[bank_idx][slot_i].copy_(w2s_v, non_blocking=True)

        return _run_marlin_expert_subset(
            x_sub,
            pool.w1_q_banks[bank_idx],
            pool.w1_s_banks[bank_idx],
            pool.w2_q_banks[bank_idx],
            pool.w2_s_banks[bank_idx],
            slot_sub,
            w_sub,
            self.workspaces[rank],
            self.num_slots,
        )

    def _group_sorted_cold_metadata(self, cold_eids):
        """Sort cold routes once and extract `(uniq_list, counts_list)` in ONE D2H sync."""
        import torch

        if cold_eids.numel() == 0:
            return None, [], [], {}
        sort_idx = torch.argsort(cold_eids, stable=True)
        sorted_eids = cold_eids[sort_idx]
        uniq_t, counts_t = torch.unique_consecutive(sorted_eids, return_counts=True)
        # Single batched D2H readback instead of 2 separate .tolist() syncs per layer.
        meta_cpu = torch.stack([uniq_t.to(torch.int64), counts_t.to(torch.int64)], dim=0).cpu().tolist()
        uniq_list = [int(x) for x in meta_cpu[0]]
        counts_list = [int(x) for x in meta_cpu[1]]
        spans: Dict[int, Tuple[int, int]] = {}
        off = 0
        for e, c in zip(uniq_list, counts_list):
            spans[e] = (off, c)
            off += c
        return sort_idx, uniq_list, counts_list, spans

    def _build_chunks_for_eids(
        self,
        x_cold0,
        w_cold0,
        sort_idx,
        spans: Dict[int, Tuple[int, int]],
        target_eids: Sequence[int],
        *,
        dst_rank: int = 0,
    ) -> List[Tuple[List[int], object, object, object, object]]:
        import torch

        if not target_eids:
            return []
        dev = f"cuda:{dst_rank}"
        chunks = []
        for i in range(0, len(target_eids), self.num_slots):
            chunk_eids = [int(e) for e in target_eids[i : i + self.num_slots]]
            idx_parts = []
            chunk_counts = []
            for e in chunk_eids:
                off, cnt = spans[e]
                idx_parts.append(sort_idx[off : off + cnt])
                chunk_counts.append(cnt)
            idx_sub0 = idx_parts[0].contiguous() if len(idx_parts) == 1 else torch.cat(idx_parts, dim=0).contiguous()
            x_sub = x_cold0[idx_sub0].to(dev, non_blocking=(dst_rank != 0)).contiguous()
            w_sub = w_cold0[idx_sub0].unsqueeze(1).to(dev, non_blocking=(dst_rank != 0)).contiguous()
            counts_dev = torch.tensor(chunk_counts, dtype=torch.int64, device=dev)
            slot_sub = torch.repeat_interleave(
                torch.arange(len(chunk_eids), dtype=torch.int32, device=dev),
                counts_dev,
            ).unsqueeze(1).contiguous()
            chunks.append((chunk_eids, idx_sub0, x_sub, slot_sub, w_sub))
        return chunks

    def _prepare_cold_chunks(
        self,
        x_cold0,
        cold_eids,
        w_cold0,
    ) -> List[Tuple[List[int], object, object, object, object]]:
        import torch

        if x_cold0.shape[0] == 0:
            return []
        sort_idx, uniq_list, counts_list, _spans = self._group_sorted_cold_metadata(cold_eids)
        counts_gpu = torch.tensor(counts_list, dtype=torch.int64, device="cuda:0")

        prepared_chunks = []
        offset = 0
        for i in range(0, len(uniq_list), self.num_slots):
            chunk_eids = uniq_list[i : i + self.num_slots]
            chunk_counts = counts_list[i : i + self.num_slots]
            chunk_total = sum(chunk_counts)
            idx_sub = sort_idx[offset : offset + chunk_total].contiguous()
            x_sub = x_cold0[idx_sub].contiguous()
            w_sub = w_cold0[idx_sub].unsqueeze(1).contiguous()
            slot_sub = torch.repeat_interleave(
                torch.arange(len(chunk_eids), dtype=torch.int32, device="cuda:0"),
                counts_gpu[i : i + len(chunk_eids)],
            ).unsqueeze(1).contiguous()
            offset += chunk_total
            prepared_chunks.append((chunk_eids, idx_sub, x_sub, slot_sub, w_sub))
        return prepared_chunks

    def _run_cold_batched(self, x_cold0, prepared_chunks, layer_id: int):
        import torch

        if not prepared_chunks:
            return torch.zeros_like(x_cold0), 0

        out_total = torch.zeros_like(x_cold0)
        base_bank = self.cold_pool.bank_index(layer_id)
        dev_slabs = self.cold_device_slab_banks[0]
        copies = 0

        with torch.cuda.device(0):
            for c_idx, (chunk_eids, idx_sub, x_sub, slot_sub, w_sub) in enumerate(prepared_chunks):
                cur_bank = (base_bank + c_idx) % 2
                copies += self._copy_chunk_to_bank(cur_bank, chunk_eids, non_blocking=False, rank=0)
                torch.cuda.synchronize(0)
                y_sub = self._run_marlin_from_bank(
                    rank=0,
                    bank_idx=cur_bank,
                    chunk_len=len(chunk_eids),
                    x_sub=x_sub,
                    slot_sub=slot_sub,
                    w_sub=w_sub,
                    pool=self.cold_pool,
                    dev_slab_pool=dev_slabs[cur_bank] if dev_slabs is not None else None,
                )
                out_total.index_add_(0, idx_sub, y_sub)
                torch.cuda.synchronize(0)
        return out_total, copies

    def _launch_rank_cold_pipeline(
        self,
        rank: int,
        chunks: List[Tuple[List[int], object, object, object, object]],
        prep_ev,
        layer_id: int,
        *,
        first_chunk_ev=None,
    ) -> Tuple[List[Tuple[object, object]], int]:
        """Enqueue double-buffered async H2D + Marlin compute on GPU `rank` without blocking host."""
        import torch

        if not chunks:
            return [], 0
        pool = self._ensure_gpu_cold_pool(rank)
        dev_slabs = self.cold_device_slab_banks[rank]
        base_bank = pool.bank_index(layer_id)
        h2d_s = self.h2d_streams[rank]
        comp_s = self.comp_streams[rank]
        copies = 0
        outputs: List[Tuple[object, object]] = []
        bank_done_ev: List[Optional[object]] = [None, None]

        with torch.cuda.device(rank):
            comp_s.wait_event(prep_ev)
            if first_chunk_ev is None:
                with torch.cuda.stream(h2d_s):
                    h2d_s.wait_event(prep_ev)
                    copies += self._copy_chunk_to_bank(base_bank, chunks[0][0], non_blocking=True, rank=rank)
                first_chunk_ev = torch.cuda.Event()
                first_chunk_ev.record(h2d_s)
            comp_s.wait_event(first_chunk_ev)

            for c_idx, (chunk_eids, idx_sub0, x_sub, slot_sub, w_sub) in enumerate(chunks):
                cur_bank = (base_bank + c_idx) % 2
                x_sub.record_stream(comp_s)
                slot_sub.record_stream(comp_s)
                w_sub.record_stream(comp_s)

                next_ev = None
                if c_idx + 1 < len(chunks):
                    nxt_bank = (base_bank + c_idx + 1) % 2
                    nxt_eids = chunks[c_idx + 1][0]
                    with torch.cuda.stream(h2d_s):
                        if bank_done_ev[nxt_bank] is not None:
                            h2d_s.wait_event(bank_done_ev[nxt_bank])
                        copies += self._copy_chunk_to_bank(nxt_bank, nxt_eids, non_blocking=True, rank=rank)
                    next_ev = torch.cuda.Event()
                    next_ev.record(h2d_s)

                with torch.cuda.stream(comp_s):
                    y_sub = self._run_marlin_from_bank(
                        rank=rank,
                        bank_idx=cur_bank,
                        chunk_len=len(chunk_eids),
                        x_sub=x_sub,
                        slot_sub=slot_sub,
                        w_sub=w_sub,
                        pool=pool,
                        dev_slab_pool=dev_slabs[cur_bank] if dev_slabs is not None else None,
                    )
                done_ev = torch.cuda.Event()
                done_ev.record(comp_s)
                bank_done_ev[cur_bank] = done_ev
                outputs.append((idx_sub0, y_sub))
                if next_ev is not None:
                    comp_s.wait_event(next_ev)

        return outputs, copies

    def _run_cpu_avx2_eids(
        self,
        x_cpu_packed,
        w_cpu_packed,
        cpu_eid_counts: List[Tuple[int, int]],
    ):
        """Execute W4A16 SwiGLU MLP on host DDR4 physical cores for packed `[T_cpu, H]` tokens."""
        import torch

        assert self.cold_avx2_experts is not None
        out_cpu = torch.empty_like(x_cpu_packed)
        off = 0
        for global_e, cnt in cpu_eid_counts:
            ce = int(global_e) - self.num_hot
            assert 0 <= ce < self.num_cold
            exp = self.cold_avx2_experts[ce]
            out_cpu[off : off + cnt] = self.avx2_backend.swiglu_mlp_expert(
                x_cpu_packed[off : off + cnt],
                exp,
                routing_weights=w_cpu_packed[off : off + cnt],
            )
            off += cnt
        return out_cpu

    def _run_cold_tp2(
        self,
        x_cold0,
        prepared_chunks: List[Tuple[List[int], object, object, object, object]],
        layer_id: int,
        overlapped: bool,
    ) -> Tuple[object, int]:
        """Shard each cold expert's `I` across GPU 0 & GPU 1 (`8.70 MiB/GPU`) + NCCL AllReduce."""
        import torch

        if self.cold_tp_host_slab_pools is None:
            raise RuntimeError(
                "cold_mode='tp2_split' requires cold_mode='tp2_split' or "
                "build_tp2_cold_slabs=True in HybridV100OffloadEngine.__init__"
            )
        self._ensure_tp2_cold_pools()
        assert self.cold_tp_pools is not None and self.cold_tp_device_slab_banks is not None

        if not prepared_chunks:
            return torch.zeros_like(x_cold0), 0

        out_total = torch.zeros_like(x_cold0)
        base_bank = self.cold_tp_pools[0].bank_index(layer_id)
        copies = 0

        def _stage_tp_chunk(bank_idx: int, chunk_eids: List[int], non_blocking: bool) -> int:
            cnt_copies = 0
            for r in range(2):
                with torch.cuda.device(r):
                    dst_slab = self.cold_tp_device_slab_banks[r][bank_idx]
                    src_slab = self.cold_tp_host_slab_pools[r]
                    if non_blocking:
                        with torch.cuda.stream(self.h2d_streams[r]):
                            for slot_i, global_e in enumerate(chunk_eids):
                                src_slab.copy_expert_to(dst_slab, slot_i, int(global_e) - self.num_hot, non_blocking=True)
                    else:
                        for slot_i, global_e in enumerate(chunk_eids):
                            src_slab.copy_expert_to(dst_slab, slot_i, int(global_e) - self.num_hot, non_blocking=False)
                    cnt_copies += len(chunk_eids)
            return cnt_copies

        evs_cur: List[Optional[object]] = [None, None]
        bank_done: List[List[Optional[object]]] = [[None, None], [None, None]]
        if overlapped:
            copies += _stage_tp_chunk(base_bank, prepared_chunks[0][0], non_blocking=True)
            for r in range(2):
                with torch.cuda.device(r):
                    ev = torch.cuda.Event()
                    ev.record(self.h2d_streams[r])
                    evs_cur[r] = ev

        for c_idx, (chunk_eids, idx_sub0, x_sub0, slot_sub0, w_sub0) in enumerate(prepared_chunks):
            cur_bank = (base_bank + c_idx) % 2
            if not overlapped:
                copies += _stage_tp_chunk(cur_bank, chunk_eids, non_blocking=False)
                torch.cuda.synchronize(0)
                torch.cuda.synchronize(1)

            evs_next: List[Optional[object]] = [None, None]
            if overlapped and c_idx + 1 < len(prepared_chunks):
                nxt_bank = (base_bank + c_idx + 1) % 2
                for r in range(2):
                    if bank_done[r][nxt_bank] is not None:
                        self.h2d_streams[r].wait_event(bank_done[r][nxt_bank])
                copies += _stage_tp_chunk(nxt_bank, prepared_chunks[c_idx + 1][0], non_blocking=True)
                for r in range(2):
                    with torch.cuda.device(r):
                        ev = torch.cuda.Event()
                        ev.record(self.h2d_streams[r])
                        evs_next[r] = ev

            x_sub1 = x_sub0.to("cuda:1", non_blocking=overlapped)
            slot_sub1 = slot_sub0.to("cuda:1", non_blocking=overlapped)
            w_sub1 = w_sub0.to("cuda:1", non_blocking=overlapped)
            partials = []
            for r, (xr, sr, wr) in enumerate(((x_sub0, slot_sub0, w_sub0), (x_sub1, slot_sub1, w_sub1))):
                with torch.cuda.device(r):
                    def_s = torch.cuda.current_stream(r)
                    self.comp_streams[r].wait_stream(def_s)
                    xr.record_stream(self.comp_streams[r])
                    sr.record_stream(self.comp_streams[r])
                    wr.record_stream(self.comp_streams[r])
                    if evs_cur[r] is not None:
                        self.comp_streams[r].wait_event(evs_cur[r])
                    with torch.cuda.stream(self.comp_streams[r]):
                        yr = self._run_marlin_from_bank(
                            rank=r,
                            bank_idx=cur_bank,
                            chunk_len=len(chunk_eids),
                            x_sub=xr,
                            slot_sub=sr,
                            w_sub=wr,
                            pool=self.cold_tp_pools[r],
                            dev_slab_pool=self.cold_tp_device_slab_banks[r][cur_bank],
                        )
                    ev_d = torch.cuda.Event()
                    ev_d.record(self.comp_streams[r])
                    bank_done[r][cur_bank] = ev_d
                    def_s.wait_stream(self.comp_streams[r])
                    yr.record_stream(def_s)
                    partials.append(yr)

            torch.cuda.nccl.all_reduce(partials)
            with torch.cuda.device(0):
                out_total.index_add_(0, idx_sub0, partials[0])
            evs_cur = evs_next

        for r in range(2):
            self.h2d_streams[r].synchronize()
            self.comp_streams[r].synchronize()
        return out_total, copies

    def forward(
        self,
        x0,
        topk_ids0,
        topk_weights0,
        layer_id: int = 0,
        overlapped: bool = True,
        cold_mode: Optional[str] = None,
    ):
        """Run 1 hybrid MoE layer: Tier 1 Hot-TP in HBM2 + Tier 2 Cold offload/AVX2."""
        import torch

        mode = validate_cold_mode(self.cold_mode if cold_mode is None else cold_mode)

        with torch.cuda.device(0):
            T, top_k = topk_ids0.shape
            flat_eid = topk_ids0.reshape(-1)
            flat_w = topk_weights0.reshape(-1).to(torch.float32)
            flat_tok = torch.arange(T, dtype=torch.int64, device="cuda:0").repeat_interleave(top_k)
            flat_x = x0.unsqueeze(1).expand(T, top_k, self.hidden).reshape(-1, self.hidden)

            is_hot = flat_eid < self.num_hot
            hot_idx = torch.nonzero(is_hot, as_tuple=False).squeeze(-1)
            cold_idx = torch.nonzero(~is_hot, as_tuple=False).squeeze(-1)

            x_hot = flat_x[hot_idx].contiguous() if hot_idx.numel() > 0 else torch.empty((0, self.hidden), dtype=x0.dtype, device="cuda:0")
            eid_hot = flat_eid[hot_idx].to(torch.int32).unsqueeze(1).contiguous() if hot_idx.numel() > 0 else torch.empty((0, 1), dtype=torch.int32, device="cuda:0")
            w_hot = flat_w[hot_idx].unsqueeze(1).contiguous() if hot_idx.numel() > 0 else torch.empty((0, 1), dtype=torch.float32, device="cuda:0")

            x_cold = flat_x[cold_idx].contiguous() if cold_idx.numel() > 0 else torch.empty((0, self.hidden), dtype=x0.dtype, device="cuda:0")
            eid_cold = flat_eid[cold_idx].to(torch.int32).contiguous() if cold_idx.numel() > 0 else torch.empty((0,), dtype=torch.int32, device="cuda:0")
            w_cold = flat_w[cold_idx].contiguous() if cold_idx.numel() > 0 else torch.empty((0,), dtype=torch.float32, device="cuda:0")

            out = torch.zeros_like(x0)

            if x_cold.shape[0] == 0:
                y_hot = self._run_hot_tp2(x_hot, eid_hot, w_hot, sync=True)
                if y_hot.shape[0] > 0:
                    out.index_add_(0, flat_tok[hot_idx], y_hot)
                self.last_cold_stats = {
                    "mode": mode,
                    "h2d_copy_calls": 0,
                    "unique_cold_total": 0,
                    "cpu_cold_experts": 0,
                    "gpu_cold_experts_per_rank": [0] * self.num_cold_gpus,
                    "used_contiguous_slab": self.use_contiguous_slab,
                }
                return out

            if mode == "gpu0_legacy":
                prepared_chunks = self._prepare_cold_chunks(x_cold, eid_cold, w_cold)
                if overlapped and len(prepared_chunks) > 0:
                    out_cold_total = torch.zeros_like(x_cold)
                    def_s0 = torch.cuda.current_stream(0)
                    prep_ev = torch.cuda.Event()
                    prep_ev.record(def_s0)

                    out_cold_total.record_stream(self.comp_streams[0])
                    for _ceids, idx_sub, x_sub, slot_sub, w_sub in prepared_chunks:
                        idx_sub.record_stream(self.comp_streams[0])
                        x_sub.record_stream(self.comp_streams[0])
                        slot_sub.record_stream(self.comp_streams[0])
                        w_sub.record_stream(self.comp_streams[0])

                    bank0 = self.cold_pool.bank_index(layer_id)
                    with torch.cuda.stream(self.h2d_stream):
                        self.h2d_stream.wait_event(prep_ev)
                        first_copies = self._copy_chunk_to_bank(bank0, prepared_chunks[0][0], non_blocking=True, rank=0)
                    ev0 = torch.cuda.Event()
                    ev0.record(self.h2d_stream)

                    y_hot = self._run_hot_tp2(x_hot, eid_hot, w_hot, sync=False)
                    if y_hot.shape[0] > 0:
                        out.index_add_(0, flat_tok[hot_idx], y_hot)

                    y_cold, rest_copies = self._run_cold_first_and_rest(out_cold_total, prepared_chunks, ev0, prep_ev, layer_id)
                    total_copies = first_copies + rest_copies
                    if y_cold.shape[0] > 0:
                        out.index_add_(0, flat_tok[cold_idx], y_cold)
                else:
                    y_hot = self._run_hot_tp2(x_hot, eid_hot, w_hot, sync=True)
                    if y_hot.shape[0] > 0:
                        out.index_add_(0, flat_tok[hot_idx], y_hot)
                    y_cold, total_copies = self._run_cold_batched(x_cold, prepared_chunks, layer_id=layer_id)
                    if y_cold.shape[0] > 0:
                        out.index_add_(0, flat_tok[cold_idx], y_cold)

                n_uniq = sum(len(c[0]) for c in prepared_chunks)
                self.last_cold_stats = {
                    "mode": mode,
                    "h2d_copy_calls": total_copies,
                    "unique_cold_total": n_uniq,
                    "cpu_cold_experts": 0,
                    "gpu_cold_experts_per_rank": [n_uniq] + [0] * (self.num_cold_gpus - 1),
                    "used_contiguous_slab": self.use_contiguous_slab,
                }

            elif mode == "tp2_split":
                prepared_chunks = self._prepare_cold_chunks(x_cold, eid_cold, w_cold)
                y_hot = self._run_hot_tp2(x_hot, eid_hot, w_hot, sync=not overlapped)
                if y_hot.shape[0] > 0:
                    out.index_add_(0, flat_tok[hot_idx], y_hot)
                y_cold, total_copies = self._run_cold_tp2(x_cold, prepared_chunks, layer_id=layer_id, overlapped=overlapped)
                if y_cold.shape[0] > 0:
                    out.index_add_(0, flat_tok[cold_idx], y_cold)
                n_uniq = sum(len(c[0]) for c in prepared_chunks)
                self.last_cold_stats = {
                    "mode": mode,
                    "h2d_copy_calls": total_copies,
                    "unique_cold_total": n_uniq,
                    "cpu_cold_experts": 0,
                    "gpu_cold_experts_per_rank": [n_uniq, n_uniq],
                    "used_contiguous_slab": True,
                }

            else:
                # ep2_split, cpu_avx2, or auto (single batched D2H metadata extraction!)
                sort_idx, uniq_list, counts_list, spans = self._group_sorted_cold_metadata(eid_cold)
                if mode == "cpu_avx2":
                    if not self._can_run_cpu_avx2(for_auto=False):
                        raise RuntimeError(
                            "cold_mode='cpu_avx2' requires cold_mode='cpu_avx2'/'auto' or "
                            "build_avx2_cold_weights=True in HybridV100OffloadEngine.__init__"
                        )
                    cpu_eids, gpu_eids = uniq_list, []
                elif mode == "ep2_split":
                    cpu_eids, gpu_eids = [], uniq_list
                else:  # auto
                    cpu_eids, gpu_eids = route_cold_experts_auto(
                        uniq_list,
                        counts_list,
                        cpu_crossover_tokens=self.cpu_crossover_tokens,
                        avx2_available=self._can_run_cpu_avx2(for_auto=True),
                        num_gpus=self.num_cold_gpus,
                    )

                gpu_counts = [spans[e][1] for e in gpu_eids]
                per_rank_eids = partition_cold_experts_ep(gpu_eids, gpu_counts, num_gpus=self.num_cold_gpus)
                per_rank_chunks = [
                    self._build_chunks_for_eids(x_cold, w_cold, sort_idx, spans, per_rank_eids[r], dst_rank=r)
                    for r in range(self.num_cold_gpus)
                ]

                # Pack tiny [T_cpu, H] activations for host AVX2 D2H if any experts route to CPU.
                cpu_idx0 = None
                x_cpu_pinned = None
                w_cpu_pinned = None
                cpu_eid_counts: List[Tuple[int, int]] = []
                d2h_ev = None
                if cpu_eids:
                    idx_parts = []
                    for e in cpu_eids:
                        off, cnt = spans[e]
                        idx_parts.append(sort_idx[off : off + cnt])
                        cpu_eid_counts.append((e, cnt))
                    cpu_idx0 = idx_parts[0].contiguous() if len(idx_parts) == 1 else torch.cat(idx_parts, dim=0).contiguous()
                    t_cpu = int(cpu_idx0.numel())
                    # Keep tiny transient per-forward activation buffers on PyTorch's cached
                    # pinned allocator to avoid per-step cudaHostRegister page-lock ioctl overhead.
                    x_cpu_pinned = torch.empty((t_cpu, self.hidden), dtype=x_cold.dtype, pin_memory=True)
                    w_cpu_pinned = torch.empty((t_cpu,), dtype=torch.float32, pin_memory=True)
                    def_s0 = torch.cuda.current_stream(0)
                    with torch.cuda.stream(self.d2h_stream):
                        self.d2h_stream.wait_stream(def_s0)
                        x_cpu_pinned.copy_(x_cold[cpu_idx0], non_blocking=True)
                        w_cpu_pinned.copy_(w_cold[cpu_idx0], non_blocking=True)
                    d2h_ev = torch.cuda.Event()
                    d2h_ev.record(self.d2h_stream)

                prep_ev = torch.cuda.Event()
                prep_ev.record(torch.cuda.current_stream(0))

                # Kick off first cold slab H2D on EVERY participating GPU's independent PCIe link concurrently!
                total_copies = 0
                first_evs: List[Optional[object]] = [None] * self.num_cold_gpus
                if overlapped:
                    for r in range(self.num_cold_gpus):
                        if per_rank_chunks[r]:
                            pool_r = self._ensure_gpu_cold_pool(r)
                            b0 = pool_r.bank_index(layer_id)
                            with torch.cuda.device(r):
                                with torch.cuda.stream(self.h2d_streams[r]):
                                    self.h2d_streams[r].wait_event(prep_ev)
                                    total_copies += self._copy_chunk_to_bank(
                                        b0, per_rank_chunks[r][0][0], non_blocking=True, rank=r
                                    )
                                ev = torch.cuda.Event()
                                ev.record(self.h2d_streams[r])
                                first_evs[r] = ev

                # Run Tier 1 Hot-TP concurrently with PCIe cold prefetch & CPU AVX2 D2H!
                y_hot = self._run_hot_tp2(x_hot, eid_hot, w_hot, sync=not overlapped)
                if y_hot.shape[0] > 0:
                    out.index_add_(0, flat_tok[hot_idx], y_hot)

                # Enqueue GPU cold-expert pipelines across all ranks asynchronously.
                rank_outputs: List[List[Tuple[object, object]]] = [[] for _ in range(self.num_cold_gpus)]
                for r in range(self.num_cold_gpus):
                    if per_rank_chunks[r]:
                        outs_r, c_r = self._launch_rank_cold_pipeline(
                            r, per_rank_chunks[r], prep_ev, layer_id, first_chunk_ev=first_evs[r]
                        )
                        rank_outputs[r] = outs_r
                        total_copies += c_r

                # Run host DDR4 AVX2 SwiGLU concurrently while GPUs compute their cold chunks!
                out_cold_total = torch.zeros_like(x_cold)
                if cpu_idx0 is not None and x_cpu_pinned is not None and w_cpu_pinned is not None:
                    assert d2h_ev is not None
                    d2h_ev.synchronize()
                    y_cpu = self._run_cpu_avx2_eids(x_cpu_pinned, w_cpu_pinned, cpu_eid_counts)
                    y_cpu_gpu0 = y_cpu.to("cuda:0", non_blocking=True)
                    out_cold_total.index_add_(0, cpu_idx0, y_cpu_gpu0)

                # Synchronize GPU cold pipelines and P2P-combine results onto GPU 0.
                for r in range(self.num_cold_gpus):
                    if per_rank_chunks[r]:
                        self.h2d_streams[r].synchronize()
                        self.comp_streams[r].synchronize()
                        for idx_sub0, y_sub in rank_outputs[r]:
                            y_on_0 = y_sub if r == 0 else y_sub.to("cuda:0", non_blocking=True)
                            out_cold_total.index_add_(0, idx_sub0, y_on_0)

                out.index_add_(0, flat_tok[cold_idx], out_cold_total)
                self.last_cold_stats = {
                    "mode": mode,
                    "h2d_copy_calls": total_copies,
                    "unique_cold_total": len(uniq_list),
                    "cpu_cold_experts": len(cpu_eids),
                    "gpu_cold_experts_per_rank": [len(b) for b in per_rank_eids],
                    "used_contiguous_slab": self.use_contiguous_slab,
                }

        for r in range(max(2, self.num_cold_gpus)):
            torch.cuda.synchronize(r)
        self._keepalive_hot = None
        return out

    def _run_cold_first_and_rest(self, out_total, prepared_chunks, ev0, prep_ev, layer_id: int):
        import torch

        base_bank = self.cold_pool.bank_index(layer_id)
        dev_slabs = self.cold_device_slab_banks[0]
        self.comp_streams[0].wait_event(prep_ev)
        self.comp_streams[0].wait_event(ev0)
        bank_done_ev: List[Optional[object]] = [None, None]
        copies = 0

        with torch.cuda.device(0):
            for c_idx, (chunk_eids, idx_sub, x_sub, slot_sub, w_sub) in enumerate(prepared_chunks):
                cur_bank = (base_bank + c_idx) % 2
                next_ev = None
                if c_idx + 1 < len(prepared_chunks):
                    nxt_bank = (base_bank + c_idx + 1) % 2
                    nxt_chunk_eids = prepared_chunks[c_idx + 1][0]
                    with torch.cuda.stream(self.h2d_stream):
                        if bank_done_ev[nxt_bank] is not None:
                            self.h2d_stream.wait_event(bank_done_ev[nxt_bank])
                        copies += self._copy_chunk_to_bank(nxt_bank, nxt_chunk_eids, non_blocking=True, rank=0)
                    next_ev = torch.cuda.Event()
                    next_ev.record(self.h2d_stream)

                with torch.cuda.stream(self.comp_streams[0]):
                    y_sub = self._run_marlin_from_bank(
                        rank=0,
                        bank_idx=cur_bank,
                        chunk_len=len(chunk_eids),
                        x_sub=x_sub,
                        slot_sub=slot_sub,
                        w_sub=w_sub,
                        pool=self.cold_pool,
                        dev_slab_pool=dev_slabs[cur_bank] if dev_slabs is not None else None,
                    )
                    out_total.index_add_(0, idx_sub, y_sub)
                done_ev = torch.cuda.Event()
                done_ev.record(self.comp_streams[0])
                bank_done_ev[cur_bank] = done_ev
                if next_ev is not None:
                    self.comp_streams[0].wait_event(next_ev)

        self.h2d_stream.synchronize()
        self.comp_streams[0].synchronize()
        return out_total, copies

    def forward_full_vram_reference(self, x0, topk_ids0, topk_weights0):
        """Exact in-VRAM parity reference (for unit test validation only)."""
        import torch

        T, top_k = topk_ids0.shape
        flat_eid = topk_ids0.reshape(-1)
        flat_w = topk_weights0.reshape(-1).to(torch.float32)
        flat_tok = torch.arange(T, dtype=torch.int64, device="cuda:0").repeat_interleave(top_k)
        flat_x = x0.unsqueeze(1).expand(T, top_k, self.hidden).reshape(-1, self.hidden)

        is_hot = flat_eid < self.num_hot
        hot_idx = torch.nonzero(is_hot, as_tuple=False).squeeze(-1)
        cold_idx = torch.nonzero(~is_hot, as_tuple=False).squeeze(-1)
        out = torch.zeros_like(x0)

        if hot_idx.numel() > 0:
            y_hot = self._run_hot_tp2(
                flat_x[hot_idx].contiguous(),
                flat_eid[hot_idx].to(torch.int32).unsqueeze(1).contiguous(),
                flat_w[hot_idx].unsqueeze(1).contiguous(),
                sync=True,
            )
            out.index_add_(0, flat_tok[hot_idx], y_hot)

        if cold_idx.numel() > 0:
            cb = self.cold_bank_ref
            y_cold = _run_marlin_expert_subset(
                flat_x[cold_idx].contiguous(),
                cb.w1_q, cb.w1_s, cb.w2_q, cb.w2_s,
                (flat_eid[cold_idx] - self.num_hot).to(torch.int32).unsqueeze(1).contiguous(),
                flat_w[cold_idx].unsqueeze(1).contiguous(),
                self.workspaces[0], self.num_cold,
            )
            out.index_add_(0, flat_tok[cold_idx], y_cold)

        torch.cuda.synchronize(0)
        return out
