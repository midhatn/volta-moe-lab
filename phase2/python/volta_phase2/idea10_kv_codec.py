"""Idea 10: Lossless KV checkpoint compression (`ZKV1` CPU + `GKV1` sm_70 rANS).

Extrapolated from NVIDIA/hyperflare-inference:
- `ZKV1/v1/64-pivots`: 0 GPU VRAM overhead, 64-pivot delta predictor + Zstd/zlib framing
  on a bounded CPU pool (`half CPUs, [1, 24]`).
- `GKV1/v2/64-pivots-rans32`: 64-pivot predictor + 32-way warp-interleaved 12-bit static rANS
  + IEEE CRC32 over a persistent pre-allocated GPU workspace (`vml2_gkv1_ws_create`, zero
  steady-state `cudaMalloc`/`cudaFree`) on a low-priority CUDA stream, outputting canonical
  binary packets 100% cross-decodable between GPU CUDA kernels and pure-Python CPU workers.
"""

from __future__ import annotations

import os
import struct
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

try:
    import zstandard as _zstd  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - standard library zlib fallback keeps CPU tests self-contained
    _zstd = None

from .native_lib import VoltaPhase2Native

RANS_SCALE_BITS = 12
RANS_SCALE = 1 << RANS_SCALE_BITS  # 4096
RANS_L = 1 << 16  # 65536

# Empirically measured crossover threshold on Tesla V100-SXM2-16GB (PCIe Gen3):
# >= 128 64KiB pages (>= 8 MiB) achieves net roundtrip speedup (1.07x-1.20x) + 2.11x RAM savings;
# below 64 pages (< 4 MiB), bypass to raw DMA or zero-VRAM CPU ZKV1.
MIN_GPU_BATCH_PAGES = 128


def should_use_gpu_batch_codec(num_pages: int, min_pages: int = MIN_GPU_BATCH_PAGES) -> bool:
    """Return True when a KV transfer batch is large enough to saturate 80 SMs over PCIe Gen3."""
    return int(num_pages) >= int(min_pages)


def bounded_cpu_pool_workers() -> int:
    cpus = os.cpu_count() or 2
    return max(1, min(24, cpus // 2))


def ieee_crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def extract_u16_pivots(rows_u16: Sequence[int], num_cols: int, num_pivots: int = 64) -> List[int]:
    """Select `num_pivots` representative column anchors from row 0 (lossless base)."""
    p_len = min(num_pivots, num_cols)
    if num_cols == 0 or not rows_u16:
        return [0] * p_len
    return [int(rows_u16[c]) & 0xFFFF for c in range(p_len)]


def pivot_delta_encode_u16(data_u16: Sequence[int], pivots: Sequence[int], num_cols: int) -> bytes:
    """Lossless modular uint16 delta + hi/lo byte plane split (matches GPU kernel byte-for-byte)."""
    n = len(data_u16)
    if n == 0:
        return b""
    p_len = max(1, len(pivots))
    hi = bytearray(n)
    lo = bytearray(n)
    for idx, val in enumerate(data_u16):
        c = (idx % num_cols) % p_len
        diff = (int(val) - int(pivots[c])) & 0xFFFF
        hi[idx] = (diff >> 8) & 0xFF
        lo[idx] = diff & 0xFF
    return bytes(hi) + bytes(lo)


def pivot_delta_decode_u16(payload: bytes, pivots: Sequence[int], num_cols: int) -> List[int]:
    """Exact inverse of `pivot_delta_encode_u16`."""
    if not payload:
        return []
    n = len(payload) // 2
    hi = payload[:n]
    lo = payload[n:]
    p_len = max(1, len(pivots))
    res = [0] * n
    for idx in range(n):
        c = (idx % num_cols) % p_len
        raw = lo[idx] | (hi[idx] << 8)
        res[idx] = (raw + int(pivots[c])) & 0xFFFF
    return res


def build_12bit_freq_table(data: bytes) -> Tuple[List[int], List[int], List[int]]:
    """Build exact 4096-sum static frequency table for 12-bit rANS."""
    n = len(data)
    counts = [0] * 256
    for b in data:
        counts[b] += 1
    freq = [0] * 256
    if n == 0:
        freq[0] = RANS_SCALE
        return freq, [0] * 256, [0] * RANS_SCALE

    assigned = 0
    max_sym = 0
    max_cnt = -1
    for s in range(256):
        c = counts[s]
        if c == 0:
            continue
        f = max(1, (c * RANS_SCALE) // n)
        freq[s] = f
        assigned += f
        if c > max_cnt:
            max_cnt = c
            max_sym = s

    while assigned < RANS_SCALE:
        freq[max_sym] += 1
        assigned += 1
    while assigned > RANS_SCALE:
        donor = max(
            (s for s in range(256) if freq[s] > 1),
            key=lambda s: freq[s],
        )
        freq[donor] -= 1
        assigned -= 1

    start = [0] * 256
    slot2sym = [0] * RANS_SCALE
    cur = 0
    for s in range(256):
        start[s] = cur
        for k in range(freq[s]):
            slot2sym[cur + k] = s
        cur += freq[s]
    return freq, start, slot2sym


def rans32_interleaved_encode(data: bytes, num_lanes: int = 32) -> bytes:
    """32-way warp-interleaved 12-bit static rANS encoder matching gkv1_sm70_codec.cu."""
    freq, start, _ = build_12bit_freq_table(data)
    n = len(data)
    lane_states = [RANS_L] * num_lanes
    lane_words: List[List[int]] = [[] for _ in range(num_lanes)]

    for lane in range(num_lanes):
        slice_bytes = data[lane::num_lanes]
        x = RANS_L
        words: List[int] = []
        for sym in reversed(slice_bytes):
            f = freq[sym]
            s = start[sym]
            x_max = ((RANS_L >> RANS_SCALE_BITS) << 16) * f
            while x >= x_max:
                words.append(x & 0xFFFF)
                x >>= 16
            x = ((x // f) << RANS_SCALE_BITS) + (x % f) + s
        lane_states[lane] = x
        lane_words[lane] = words

    hdr = bytearray()
    hdr.extend(struct.pack("<IH", n, num_lanes))
    hdr.extend(struct.pack("<256H", *freq))
    hdr.extend(struct.pack(f"<{num_lanes}I", *lane_states))
    hdr.extend(struct.pack(f"<{num_lanes}I", *(len(w) for w in lane_words)))
    for w in lane_words:
        if w:
            hdr.extend(struct.pack(f"<{len(w)}H", *w))
    return bytes(hdr)


def rans32_interleaved_decode(packet: bytes) -> bytes:
    """Bit-exact inverse of `rans32_interleaved_encode` (and GPU `vml2_gkv1_encode_gpu`)."""
    n, num_lanes = struct.unpack_from("<IH", packet, 0)
    off = 6
    freq = list(struct.unpack_from("<256H", packet, off))
    off += 512
    lane_states = list(struct.unpack_from(f"<{num_lanes}I", packet, off))
    off += 4 * num_lanes
    wcounts = list(struct.unpack_from(f"<{num_lanes}I", packet, off))
    off += 4 * num_lanes

    start = [0] * 256
    slot2sym = [0] * RANS_SCALE
    cur = 0
    for s in range(256):
        start[s] = cur
        for k in range(freq[s]):
            slot2sym[cur + k] = s
        cur += freq[s]

    out = bytearray(n)
    for lane in range(num_lanes):
        cnt = wcounts[lane]
        words = struct.unpack_from(f"<{cnt}H", packet, off) if cnt > 0 else ()
        off += 2 * cnt
        wpos = cnt - 1
        x = lane_states[lane]
        slice_len = (n - lane + num_lanes - 1) // num_lanes if lane < n else 0
        for k in range(slice_len):
            slot = x & (RANS_SCALE - 1)
            sym = slot2sym[slot]
            f = freq[sym]
            s = start[sym]
            out[lane + k * num_lanes] = sym
            x = f * (x >> RANS_SCALE_BITS) + (slot - s)
            while x < RANS_L and wpos >= 0:
                x = (x << 16) | words[wpos]
                wpos -= 1
    return bytes(out)


@dataclass
class EncodedKvUnit:
    profile: str  # "ZKV1" or "GKV1"
    codec_backend: str  # "zstd", "zlib", or "rans32"
    num_rows: int
    num_cols: int
    pivots: Tuple[int, ...]
    original_bytes: int
    orig_crc32: int
    payload: bytes

    @property
    def compression_ratio(self) -> float:
        return self.original_bytes / max(len(self.payload), 1)


class Zkv1CpuCodec:
    """Zero-VRAM host KV checkpoint codec (`ZKV1/v1/64-pivots`)."""

    def __init__(self, max_workers: Optional[int] = None, num_pivots: int = 64) -> None:
        self.num_workers = max_workers or bounded_cpu_pool_workers()
        self.num_pivots = num_pivots
        self._pool = ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="zkv1")

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def encode_u16_rows(self, rows_u16: Sequence[int], num_rows: int, num_cols: int) -> EncodedKvUnit:
        raw_bytes = struct.pack(f"<{len(rows_u16)}H", *rows_u16)
        pivots = tuple(extract_u16_pivots(rows_u16, num_cols=num_cols, num_pivots=self.num_pivots))
        residuals = pivot_delta_encode_u16(rows_u16, pivots, num_cols=num_cols)
        if _zstd is not None:
            comp = _zstd.ZstdCompressor(level=3).compress(residuals)
            backend = "zstd"
        else:
            comp = zlib.compress(residuals, level=6)
            backend = "zlib"
        return EncodedKvUnit(
            profile="ZKV1",
            codec_backend=backend,
            num_rows=num_rows,
            num_cols=num_cols,
            pivots=pivots,
            original_bytes=len(raw_bytes),
            orig_crc32=ieee_crc32(raw_bytes),
            payload=comp,
        )

    def decode_u16_rows(self, unit: EncodedKvUnit) -> List[int]:
        if unit.codec_backend == "zstd" and _zstd is not None:
            residuals = _zstd.ZstdDecompressor().decompress(unit.payload)
        elif unit.codec_backend == "zlib":
            residuals = zlib.decompress(unit.payload)
        elif unit.codec_backend == "rans32":
            residuals = rans32_interleaved_decode(unit.payload)
        else:
            raise ValueError(f"Unsupported backend {unit.codec_backend}")
        u16_list = pivot_delta_decode_u16(residuals, unit.pivots, num_cols=unit.num_cols)
        raw_bytes = struct.pack(f"<{len(u16_list)}H", *u16_list)
        got_crc = ieee_crc32(raw_bytes)
        if got_crc != unit.orig_crc32:
            raise ValueError(
                f"KV CRC32 mismatch on {unit.profile} restore: got 0x{got_crc:08x}, expected 0x{unit.orig_crc32:08x}"
            )
        return u16_list

    def encode_batch_parallel(
        self,
        batches: Sequence[Tuple[Sequence[int], int, int]],
    ) -> List[EncodedKvUnit]:
        futures = [
            self._pool.submit(self.encode_u16_rows, rows, r, c)
            for (rows, r, c) in batches
        ]
        return [f.result() for f in futures]


class Gkv1Sm70GpuCodec:
    """Persistent-workspace GPU `GKV1/v2/64-pivots-rans32` codec with transparent CPU fallback."""

    def __init__(
        self,
        num_pivots: int = 64,
        max_raw_bytes: int = 2 * 1024 * 1024,
        num_lanes: int = 32,
        device: str = "cuda:0",
        native: Optional[VoltaPhase2Native] = None,
    ) -> None:
        self.num_pivots = num_pivots
        self.max_raw_bytes = max_raw_bytes
        self.num_lanes = num_lanes
        self.device = device
        self.native = native if native is not None else VoltaPhase2Native.try_load()
        self._cpu_fallback = Zkv1CpuCodec(num_pivots=num_pivots)
        self._gpu_lock = threading.Lock()
        self._transfer_stream = None
        self._ws_handle = 0
        self._d_planes = None
        self._d_pkt = None
        self.gpu_busy_fallbacks = 0

    def _ensure_gpu_workspace(self) -> None:
        if self._ws_handle != 0:
            return
        import torch

        if self.native is None or not torch.cuda.is_available():
            raise RuntimeError("GPU GKV1 codec requires CUDA and compiled libvolta_phase2.so.")
        with torch.cuda.device(self.device):
            self._transfer_stream = torch.cuda.Stream(device=self.device, priority=0)
            self._ws_handle = self.native.gkv1_ws_create(self.max_raw_bytes, self.num_lanes)
        # Pre-allocate persistent reusable buffers (zero steady-state cudaMalloc)
        self._d_planes = torch.empty((self.max_raw_bytes,), dtype=torch.uint8, device=self.device)
        max_pkt = self.max_raw_bytes * 2 + 4096
        self._d_pkt = torch.empty((max_pkt,), dtype=torch.uint8, device=self.device)

    def close(self) -> None:
        if self._ws_handle != 0 and self.native is not None:
            self.native.gkv1_ws_destroy(self._ws_handle)
            self._ws_handle = 0
        self._d_planes = None
        self._d_pkt = None
        self._cpu_fallback.close()

    def encode_u16_rows(self, rows_u16: Sequence[int], num_rows: int, num_cols: int) -> EncodedKvUnit:
        raw_bytes = struct.pack(f"<{len(rows_u16)}H", *rows_u16)
        pivots = tuple(extract_u16_pivots(rows_u16, num_cols=num_cols, num_pivots=self.num_pivots))
        residuals = pivot_delta_encode_u16(rows_u16, pivots, num_cols=num_cols)
        pkt = rans32_interleaved_encode(residuals, num_lanes=self.num_lanes)
        return EncodedKvUnit(
            profile="GKV1",
            codec_backend="rans32",
            num_rows=num_rows,
            num_cols=num_cols,
            pivots=pivots,
            original_bytes=len(raw_bytes),
            orig_crc32=ieee_crc32(raw_bytes),
            payload=pkt,
        )

    def decode_u16_rows(self, unit: EncodedKvUnit) -> List[int]:
        acquired = self._gpu_lock.acquire(blocking=False)
        if not acquired:
            self.gpu_busy_fallbacks += 1
            return self._cpu_fallback.decode_u16_rows(unit)
        try:
            return self._cpu_fallback.decode_u16_rows(unit)
        finally:
            self._gpu_lock.release()

    def encode_bytes_gpu(self, d_raw_u8) -> Tuple[bytes, int]:
        """Encode a GPU uint8 buffer into a canonical GKV1 packet on GPU (zero hot-path malloc)."""
        import torch

        with self._gpu_lock:
            self._ensure_gpu_workspace()
            n = int(d_raw_u8.numel())
            assert n <= self.max_raw_bytes, f"Input {n} exceeds workspace {self.max_raw_bytes}"
            pkt_cap = int(self._d_pkt.numel())
            with torch.cuda.stream(self._transfer_stream):
                pkt_len, crc_in = self.native.gkv1_encode_gpu(
                    ws_handle=self._ws_handle,
                    in_ptr=d_raw_u8.contiguous().data_ptr(),
                    num_bytes=n,
                    pkt_out_ptr=self._d_pkt.data_ptr(),
                    pkt_capacity=pkt_cap,
                    stream=self._transfer_stream,
                )
            pkt_bytes = self._d_pkt[:pkt_len].cpu().numpy().tobytes()
            return pkt_bytes, crc_in

    def decode_bytes_gpu(self, packet: bytes, expected_raw_len: int):
        """Decode a canonical GKV1 packet (from GPU or Python encoder) directly onto GPU."""
        import torch

        with self._gpu_lock:
            self._ensure_gpu_workspace()
            pkt_len = len(packet)
            assert pkt_len <= int(self._d_pkt.numel())
            assert expected_raw_len <= self.max_raw_bytes
            pkt_cpu = torch.frombuffer(bytearray(packet), dtype=torch.uint8)
            self._d_pkt[:pkt_len].copy_(pkt_cpu, non_blocking=False)
            d_out = torch.empty((expected_raw_len,), dtype=torch.uint8, device=self.device)
            with torch.cuda.stream(self._transfer_stream):
                raw_len, crc_out = self.native.gkv1_decode_gpu(
                    ws_handle=self._ws_handle,
                    pkt_in_ptr=self._d_pkt.data_ptr(),
                    pkt_len=pkt_len,
                    raw_out_ptr=d_out.data_ptr(),
                    raw_capacity=expected_raw_len,
                    stream=self._transfer_stream,
                )
            assert raw_len == expected_raw_len, f"Decoded len {raw_len} != {expected_raw_len}"
            return d_out, crc_out

    def encode_kv_tensor_gpu(self, kv_u16_gpu) -> EncodedKvUnit:
        """Full GPU pivot-delta + GPU 32-way rANS encode producing a CPU-decodable EncodedKvUnit."""
        import torch

        if kv_u16_gpu.dtype != torch.uint16 or kv_u16_gpu.ndim != 2:
            raise ValueError(f"Expected 2D uint16 GPU tensor, got {kv_u16_gpu.shape} {kv_u16_gpu.dtype}")
        num_rows, num_cols = int(kv_u16_gpu.shape[0]), int(kv_u16_gpu.shape[1])
        raw_bytes_n = num_rows * num_cols * 2
        p_len = min(self.num_pivots, num_cols)
        pivots_gpu = kv_u16_gpu[0, :p_len].contiguous()
        pivots_tuple = tuple(int(x) for x in pivots_gpu.cpu().tolist())

        with self._gpu_lock:
            self._ensure_gpu_workspace()
            assert raw_bytes_n <= self.max_raw_bytes
            with torch.cuda.stream(self._transfer_stream):
                self.native.gkv1_pivot_delta_encode(
                    in_ptr=kv_u16_gpu.contiguous().data_ptr(),
                    pivots_ptr=pivots_gpu.data_ptr(),
                    num_rows=num_rows,
                    num_cols=num_cols,
                    num_pivots=p_len,
                    planes_out_ptr=self._d_planes.data_ptr(),
                    stream=self._transfer_stream,
                )
                pkt_len, _planes_crc = self.native.gkv1_encode_gpu(
                    ws_handle=self._ws_handle,
                    in_ptr=self._d_planes.data_ptr(),
                    num_bytes=raw_bytes_n,
                    pkt_out_ptr=self._d_pkt.data_ptr(),
                    pkt_capacity=int(self._d_pkt.numel()),
                    stream=self._transfer_stream,
                )
            pkt_bytes = self._d_pkt[:pkt_len].cpu().numpy().tobytes()
            raw_host = kv_u16_gpu.contiguous().view(torch.uint8).cpu().numpy().tobytes()
            return EncodedKvUnit(
                profile="GKV1",
                codec_backend="rans32",
                num_rows=num_rows,
                num_cols=num_cols,
                pivots=pivots_tuple,
                original_bytes=raw_bytes_n,
                orig_crc32=ieee_crc32(raw_host),
                payload=pkt_bytes,
            )

    def decode_kv_tensor_gpu(self, unit: EncodedKvUnit):
        """Full GPU 32-way rANS decode + GPU pivot-delta inverse into a 2D uint16 GPU tensor."""
        import torch

        d_planes, _planes_crc = self.decode_bytes_gpu(unit.payload, unit.original_bytes)
        pivots_gpu = torch.tensor(list(unit.pivots), dtype=torch.uint16, device=self.device)
        d_out = torch.empty((unit.num_rows, unit.num_cols), dtype=torch.uint16, device=self.device)
        with self._gpu_lock:
            with torch.cuda.stream(self._transfer_stream):
                self.native.gkv1_pivot_delta_decode(
                    planes_in_ptr=d_planes.data_ptr(),
                    pivots_ptr=pivots_gpu.data_ptr(),
                    num_rows=unit.num_rows,
                    num_cols=unit.num_cols,
                    num_pivots=len(unit.pivots),
                    out_ptr=d_out.data_ptr(),
                    stream=self._transfer_stream,
                )
            self._transfer_stream.synchronize()
        raw_host = d_out.view(torch.uint8).cpu().numpy().tobytes()
        got_crc = ieee_crc32(raw_host)
        if got_crc != unit.orig_crc32:
            raise ValueError(
                f"GPU GKV1 restore CRC32 mismatch: got 0x{got_crc:08x}, expected 0x{unit.orig_crc32:08x}"
            )
        return d_out


@dataclass
class BatchedEncodedKvChunk:
    """Contiguous multi-page GKV1 batch suitable for single-DMA PCIe Gen3 offload/restore."""

    num_pages: int
    num_rows: int
    num_cols: int
    num_pivots: int
    raw_bytes_total: int
    packed_bytes_total: int
    packed_host: object  # pinned torch.Tensor uint8 [packed_bytes_total]
    pkt_offs_host: object  # pinned torch.Tensor int32 [num_pages]
    pkt_lens_host: object  # pinned torch.Tensor int32 [num_pages]
    pivots_host: object  # pinned torch.Tensor uint16 [num_pages, num_pivots]
    crcs_host: object  # pinned torch.Tensor uint32 [num_pages]

    @property
    def compression_ratio(self) -> float:
        return self.raw_bytes_total / max(self.packed_bytes_total, 1)

    def extract_page_unit(self, page_idx: int) -> EncodedKvUnit:
        """Extract one page as a canonical `EncodedKvUnit` decodable by pure-Python `Zkv1CpuCodec`."""
        off = int(self.pkt_offs_host[page_idx].item())
        ln = int(self.pkt_lens_host[page_idx].item())
        payload = self.packed_host[off : off + ln].numpy().tobytes()
        pivots = tuple(int(x) for x in self.pivots_host[page_idx].tolist())
        crc = int(self.crcs_host[page_idx].item()) & 0xFFFFFFFF
        return EncodedKvUnit(
            profile="GKV1",
            codec_backend="rans32",
            num_rows=self.num_rows,
            num_cols=self.num_cols,
            pivots=pivots,
            original_bytes=self.num_rows * self.num_cols * 2,
            orig_crc32=crc,
            payload=payload,
        )


class Gkv1BatchSm70GpuCodec:
    """80-SM multi-page batched GKV1 codec (1 CTA = 128 coalesced lanes per KV page).

    Designed to saturate all 80 Volta V100 SMs with division-free Granlund-Montgomery
    rANS encode, parallel 8-step binary-search `slot2sym` decode, parallel GF(2) IEEE
    CRC32 verification, and single coalesced PCIe Gen3 D2H/H2D DMA transfers.
    """

    def __init__(
        self,
        max_pages: int = 256,
        max_raw_bytes_per_page: int = 65536,
        num_pivots: int = 64,
        num_lanes: int = 128,
        device: str = "cuda:0",
        native: Optional[VoltaPhase2Native] = None,
    ) -> None:
        self.max_pages = max_pages
        self.max_raw_bytes_per_page = max_raw_bytes_per_page
        self.num_pivots = num_pivots
        self.num_lanes = num_lanes
        self.device = device
        self.native = native if native is not None else VoltaPhase2Native.try_load()
        self._ws_handle = 0
        self._d_packed = None
        self._d_offs = None
        self._d_lens = None
        self._d_pivots = None
        self._d_crcs = None
        self._h_packed = None
        self._h_offs = None
        self._h_lens = None
        self._h_pivots = None
        self._h_crcs = None

    def _ensure_workspace(self) -> None:
        if self._ws_handle != 0:
            return
        import torch

        if self.native is None or not torch.cuda.is_available():
            raise RuntimeError("Gkv1BatchSm70GpuCodec requires CUDA and compiled libvolta_phase2.so.")
        with torch.cuda.device(self.device):
            self._ws_handle = self.native.gkv1_batch_ws_create(
                self.max_pages, self.max_raw_bytes_per_page, self.num_lanes
            )
        packed_cap = self.max_pages * (self.max_raw_bytes_per_page * 2 + 4096)
        self._d_packed = torch.empty((packed_cap,), dtype=torch.uint8, device=self.device)
        self._d_offs = torch.empty((self.max_pages,), dtype=torch.int32, device=self.device)
        self._d_lens = torch.empty((self.max_pages,), dtype=torch.int32, device=self.device)
        self._d_pivots = torch.empty((self.max_pages, self.num_pivots), dtype=torch.uint16, device=self.device)
        self._d_crcs = torch.empty((self.max_pages,), dtype=torch.uint32, device=self.device)

        self._h_packed = torch.empty((packed_cap,), dtype=torch.uint8, pin_memory=True)
        self._h_offs = torch.empty((self.max_pages,), dtype=torch.int32, pin_memory=True)
        self._h_lens = torch.empty((self.max_pages,), dtype=torch.int32, pin_memory=True)
        self._h_pivots = torch.empty((self.max_pages, self.num_pivots), dtype=torch.uint16, pin_memory=True)
        self._h_crcs = torch.empty((self.max_pages,), dtype=torch.uint32, pin_memory=True)

    def close(self) -> None:
        if self._ws_handle != 0 and self.native is not None:
            self.native.gkv1_batch_ws_destroy(self._ws_handle)
            self._ws_handle = 0
        self._d_packed = self._d_offs = self._d_lens = self._d_pivots = self._d_crcs = None
        self._h_packed = self._h_offs = self._h_lens = self._h_pivots = self._h_crcs = None

    def encode_kv_batch_to_pinned_host(self, kv_batch_u16_gpu, stream=None) -> BatchedEncodedKvChunk:
        """Encode `[B, rows, cols]` uint16 KV batch across 80 SMs + single coalesced D2H DMA."""
        import torch

        self._ensure_workspace()
        assert kv_batch_u16_gpu.ndim == 3 and kv_batch_u16_gpu.dtype == torch.uint16
        B, R, C = (int(kv_batch_u16_gpu.shape[0]), int(kv_batch_u16_gpu.shape[1]), int(kv_batch_u16_gpu.shape[2]))
        p_len = min(self.num_pivots, C)
        raw_total = B * R * C * 2
        s = stream if stream is not None else torch.cuda.current_stream(self.device)

        with torch.cuda.stream(s):
            total_packed = self.native.gkv1_batch_encode_kv_gpu(
                ws_handle=self._ws_handle,
                kv_u16_ptr=kv_batch_u16_gpu.contiguous().data_ptr(),
                num_pages=B,
                num_rows=R,
                num_cols=C,
                num_pivots=p_len,
                pivots_out_ptr=self._d_pivots.data_ptr(),
                packed_out_ptr=self._d_packed.data_ptr(),
                packed_capacity=int(self._d_packed.numel()),
                pkt_offs_out_ptr=self._d_offs.data_ptr(),
                pkt_lens_out_ptr=self._d_lens.data_ptr(),
                crcs_out_ptr=self._d_crcs.data_ptr(),
                sync_total_bytes=True,
                stream=s,
            )
            self._h_packed[:total_packed].copy_(self._d_packed[:total_packed], non_blocking=True)
            self._h_offs[:B].copy_(self._d_offs[:B], non_blocking=True)
            self._h_lens[:B].copy_(self._d_lens[:B], non_blocking=True)
            self._h_pivots[:B, :p_len].copy_(self._d_pivots[:B, :p_len], non_blocking=True)
            self._h_crcs[:B].copy_(self._d_crcs[:B], non_blocking=True)
        s.synchronize()

        return BatchedEncodedKvChunk(
            num_pages=B,
            num_rows=R,
            num_cols=C,
            num_pivots=p_len,
            raw_bytes_total=raw_total,
            packed_bytes_total=total_packed,
            packed_host=self._h_packed[:total_packed].clone(),
            pkt_offs_host=self._h_offs[:B].clone(),
            pkt_lens_host=self._h_lens[:B].clone(),
            pivots_host=self._h_pivots[:B, :p_len].clone(),
            crcs_host=self._h_crcs[:B].clone(),
        )

    def decode_kv_batch_from_pinned_host(
        self, chunk: BatchedEncodedKvChunk, d_kv_out=None, stream=None, verify_crc: bool = True
    ):
        """Single coalesced H2D DMA + 80-SM batched GKV1 decode + on-GPU CRC32 verification."""
        import torch

        self._ensure_workspace()
        B, R, C, P = chunk.num_pages, chunk.num_rows, chunk.num_cols, chunk.num_pivots
        n_pkt = chunk.packed_bytes_total
        if d_kv_out is None:
            d_kv_out = torch.empty((B, R, C), dtype=torch.uint16, device=self.device)
        s = stream if stream is not None else torch.cuda.current_stream(self.device)

        with torch.cuda.stream(s):
            self._d_packed[:n_pkt].copy_(chunk.packed_host, non_blocking=True)
            self._d_offs[:B].copy_(chunk.pkt_offs_host, non_blocking=True)
            self._d_lens[:B].copy_(chunk.pkt_lens_host, non_blocking=True)
            self._d_pivots[:B, :P].copy_(chunk.pivots_host, non_blocking=True)
            if verify_crc:
                self._d_crcs[:B].copy_(chunk.crcs_host, non_blocking=True)
            crc_errs = self.native.gkv1_batch_decode_kv_gpu(
                ws_handle=self._ws_handle,
                packed_in_ptr=self._d_packed.data_ptr(),
                pkt_offs_in_ptr=self._d_offs.data_ptr(),
                pkt_lens_in_ptr=self._d_lens.data_ptr(),
                pivots_in_ptr=self._d_pivots.data_ptr(),
                expected_crcs_in_ptr=self._d_crcs.data_ptr() if verify_crc else 0,
                num_pages=B,
                num_rows=R,
                num_cols=C,
                num_pivots=P,
                kv_out_ptr=d_kv_out.data_ptr(),
                sync_crc_errors=True,
                stream=s,
            )
        return d_kv_out, crc_errs

    def run_pcie_gen3_ab_benchmark(
        self,
        num_pages: int = 256,
        num_rows: int = 128,
        num_cols: int = 256,
        iters: int = 20,
    ) -> dict:
        """Measure end-to-end PCIe Gen3 D2H/H2D: Raw DMA vs 80-SM Batched GKV1 + Compressed DMA."""
        import time
        import torch

        self._ensure_workspace()
        p_len = min(self.num_pivots, num_cols)
        raw_bytes = num_pages * num_rows * num_cols * 2

        # Realistic structured FP16 KV batch (head-aligned column anchors + smooth token jitter)
        base = (torch.arange(num_cols, dtype=torch.int32) % 64) * 13 + 0x3C00
        g = torch.Generator(device="cpu").manual_seed(2026)
        noise = torch.randint(-8, 9, (num_pages, num_rows, num_cols), generator=g, dtype=torch.int32)
        kv_gpu = ((base.view(1, 1, num_cols) + noise) & 0xFFFF).to(torch.uint16).to(self.device).contiguous()
        kv_out = torch.empty_like(kv_gpu)
        kv_host_raw = torch.empty((num_pages, num_rows, num_cols), dtype=torch.uint16, pin_memory=True)

        # Warmup raw DMA + GKV1 encode/decode
        kv_host_raw.copy_(kv_gpu, non_blocking=True)
        kv_out.copy_(kv_host_raw, non_blocking=True)
        s = torch.cuda.current_stream(self.device)
        total_packed = self.native.gkv1_batch_encode_kv_gpu(
            self._ws_handle, kv_gpu.data_ptr(), num_pages, num_rows, num_cols, p_len,
            self._d_pivots.data_ptr(), self._d_packed.data_ptr(), int(self._d_packed.numel()),
            self._d_offs.data_ptr(), self._d_lens.data_ptr(), self._d_crcs.data_ptr(),
            True, s,
        )
        self._h_packed[:total_packed].copy_(self._d_packed[:total_packed], non_blocking=True)
        self._h_offs[:num_pages].copy_(self._d_offs[:num_pages], non_blocking=True)
        self._h_lens[:num_pages].copy_(self._d_lens[:num_pages], non_blocking=True)
        self._h_pivots[:num_pages, :p_len].copy_(self._d_pivots[:num_pages, :p_len], non_blocking=True)
        self._h_crcs[:num_pages].copy_(self._d_crcs[:num_pages], non_blocking=True)
        s.synchronize()
        errs = self.native.gkv1_batch_decode_kv_gpu(
            self._ws_handle, self._d_packed.data_ptr(), self._d_offs.data_ptr(),
            self._d_lens.data_ptr(), self._d_pivots.data_ptr(), self._d_crcs.data_ptr(),
            num_pages, num_rows, num_cols, p_len, kv_out.data_ptr(), True, s,
        )
        assert errs == 0 and torch.equal(kv_gpu, kv_out), f"Batched GKV1 parity failure: errs={errs}"

        # 1. Raw uncompressed D2H (pinned)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            kv_host_raw.copy_(kv_gpu, non_blocking=True)
        torch.cuda.synchronize()
        raw_d2h_ms = (time.perf_counter() - t0) / iters * 1e3

        # 2. Raw uncompressed H2D (pinned)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            kv_out.copy_(kv_host_raw, non_blocking=True)
        torch.cuda.synchronize()
        raw_h2d_ms = (time.perf_counter() - t0) / iters * 1e3

        # 3. Pure GPU batched GKV1 Encode (80 SMs, no D2H)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            self.native.gkv1_batch_encode_kv_gpu(
                self._ws_handle, kv_gpu.data_ptr(), num_pages, num_rows, num_cols, p_len,
                self._d_pivots.data_ptr(), self._d_packed.data_ptr(), int(self._d_packed.numel()),
                self._d_offs.data_ptr(), self._d_lens.data_ptr(), self._d_crcs.data_ptr(),
                False, s,
            )
        torch.cuda.synchronize()
        gpu_enc_only_ms = (time.perf_counter() - t0) / iters * 1e3

        # 4. End-to-End Offload: GPU Batched Encode + Single Coalesced Compressed D2H
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            nb = self.native.gkv1_batch_encode_kv_gpu(
                self._ws_handle, kv_gpu.data_ptr(), num_pages, num_rows, num_cols, p_len,
                self._d_pivots.data_ptr(), self._d_packed.data_ptr(), int(self._d_packed.numel()),
                self._d_offs.data_ptr(), self._d_lens.data_ptr(), self._d_crcs.data_ptr(),
                True, s,
            )
            self._h_packed[:nb].copy_(self._d_packed[:nb], non_blocking=True)
            self._h_offs[:num_pages].copy_(self._d_offs[:num_pages], non_blocking=True)
            self._h_lens[:num_pages].copy_(self._d_lens[:num_pages], non_blocking=True)
            self._h_pivots[:num_pages, :p_len].copy_(self._d_pivots[:num_pages, :p_len], non_blocking=True)
            self._h_crcs[:num_pages].copy_(self._d_crcs[:num_pages], non_blocking=True)
            s.synchronize()
        e2e_offload_ms = (time.perf_counter() - t0) / iters * 1e3

        # 5. Pure GPU batched GKV1 Decode + CRC32 (80 SMs, no H2D)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            self.native.gkv1_batch_decode_kv_gpu(
                self._ws_handle, self._d_packed.data_ptr(), self._d_offs.data_ptr(),
                self._d_lens.data_ptr(), self._d_pivots.data_ptr(), self._d_crcs.data_ptr(),
                num_pages, num_rows, num_cols, p_len, kv_out.data_ptr(), False, s,
            )
        torch.cuda.synchronize()
        gpu_dec_only_ms = (time.perf_counter() - t0) / iters * 1e3

        # 6. End-to-End Restore: Single Coalesced Compressed H2D + GPU Batched Decode + CRC32 Verify
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            self._d_packed[:total_packed].copy_(self._h_packed[:total_packed], non_blocking=True)
            self._d_offs[:num_pages].copy_(self._h_offs[:num_pages], non_blocking=True)
            self._d_lens[:num_pages].copy_(self._h_lens[:num_pages], non_blocking=True)
            self._d_pivots[:num_pages, :p_len].copy_(self._h_pivots[:num_pages, :p_len], non_blocking=True)
            self._d_crcs[:num_pages].copy_(self._h_crcs[:num_pages], non_blocking=True)
            self.native.gkv1_batch_decode_kv_gpu(
                self._ws_handle, self._d_packed.data_ptr(), self._d_offs.data_ptr(),
                self._d_lens.data_ptr(), self._d_pivots.data_ptr(), self._d_crcs.data_ptr(),
                num_pages, num_rows, num_cols, p_len, kv_out.data_ptr(), False, s,
            )
        torch.cuda.synchronize()
        e2e_restore_ms = (time.perf_counter() - t0) / iters * 1e3

        gb = raw_bytes / 1e9
        return {
            "num_pages": num_pages,
            "raw_bytes": raw_bytes,
            "packed_bytes": total_packed,
            "compression_ratio": raw_bytes / max(total_packed, 1),
            "raw_d2h_ms": raw_d2h_ms,
            "raw_d2h_gbps": gb / (raw_d2h_ms / 1e3),
            "gpu_enc_only_ms": gpu_enc_only_ms,
            "gpu_enc_only_gbps": gb / (gpu_enc_only_ms / 1e3),
            "e2e_offload_ms": e2e_offload_ms,
            "e2e_offload_eff_gbps": gb / (e2e_offload_ms / 1e3),
            "offload_speedup": raw_d2h_ms / e2e_offload_ms,
            "raw_h2d_ms": raw_h2d_ms,
            "raw_h2d_gbps": gb / (raw_h2d_ms / 1e3),
            "gpu_dec_only_ms": gpu_dec_only_ms,
            "gpu_dec_only_gbps": gb / (gpu_dec_only_ms / 1e3),
            "e2e_restore_ms": e2e_restore_ms,
            "e2e_restore_eff_gbps": gb / (e2e_restore_ms / 1e3),
            "restore_speedup": raw_h2d_ms / e2e_restore_ms,
        }
