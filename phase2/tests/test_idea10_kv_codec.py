"""Bidirectional GPU<->CPU cross-validation tests for Idea 10 (`ZKV1` & `GKV1` sm_70 rANS)."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

_PY_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from volta_phase2.idea10_kv_codec import (
    MIN_GPU_BATCH_PAGES,
    Gkv1BatchSm70GpuCodec,
    Gkv1Sm70GpuCodec,
    Zkv1CpuCodec,
    ieee_crc32,
    rans32_interleaved_decode,
    rans32_interleaved_encode,
    should_use_gpu_batch_codec,
)
from volta_phase2.native_lib import VoltaPhase2Native


def test_zkv1_and_gkv1_bit_exact_roundtrip_cpu() -> None:
    rng = random.Random(2026)
    num_rows, num_cols = 128, 256
    base_cols = [0x3C00 + ((c % 64) * 13) % 512 for c in range(num_cols)]
    rows_u16 = [
        (base_cols[c] + rng.randint(-12, 12) + (r & 3)) & 0xFFFF
        for r in range(num_rows)
        for c in range(num_cols)
    ]

    unaligned_base = [0x3C00 + (c * 13) % 512 for c in range(num_cols)]
    unaligned_rows = [
        (unaligned_base[c] + rng.randint(-8, 8)) & 0xFFFF
        for _r in range(32)
        for c in range(num_cols)
    ]

    # Adversarial byte edge cases for 32-way rANS: all zeros, single byte, prime lengths, full random
    adversarial = [
        b"\x00" * 512,
        b"\xFF" * 1009,
        b"A",
        bytes(rng.getrandbits(8) for _ in range(37)),
        bytes(rng.getrandbits(8) for _ in range(4099)),
    ]
    for sample in adversarial:
        pkt = rans32_interleaved_encode(sample, num_lanes=32)
        rec = rans32_interleaved_decode(pkt)
        assert rec == sample, f"CPU rANS mismatch for len={len(sample)}"

    assert MIN_GPU_BATCH_PAGES == 128
    assert not should_use_gpu_batch_codec(32)
    assert not should_use_gpu_batch_codec(64)
    assert should_use_gpu_batch_codec(128)
    assert should_use_gpu_batch_codec(256)

    zkv = Zkv1CpuCodec(max_workers=2, num_pivots=64)
    gkv = Gkv1Sm70GpuCodec(num_pivots=64)
    try:
        unit_z = zkv.encode_u16_rows(rows_u16, num_rows=num_rows, num_cols=num_cols)
        assert zkv.decode_u16_rows(unit_z) == rows_u16
        assert unit_z.compression_ratio > 1.8

        unit_g = gkv.encode_u16_rows(rows_u16, num_rows=num_rows, num_cols=num_cols)
        assert gkv.decode_u16_rows(unit_g) == rows_u16
        assert zkv.decode_u16_rows(unit_g) == rows_u16
        assert unit_g.compression_ratio > 1.8

        unit_u = gkv.encode_u16_rows(unaligned_rows, num_rows=32, num_cols=num_cols)
        assert gkv.decode_u16_rows(unit_u) == unaligned_rows
        assert unit_u.compression_ratio > 1.3

        print(
            f"PASS CPU Idea 10 (KV Compression + Adversarial Edge Cases): "
            f"ZKV1({unit_z.codec_backend})={unit_z.compression_ratio:.2f}x, "
            f"GKV1(rans32)={unit_g.compression_ratio:.2f}x (CRC32=0x{unit_g.orig_crc32:08x})"
        )
    finally:
        gkv.close()
        zkv.close()


def test_gkv1_gpu_bidirectional_cross_codec_optional() -> None:
    try:
        import torch
    except ImportError:
        print("SKIP GPU Idea 10: torch not installed")
        return
    if not torch.cuda.is_available():
        print("SKIP GPU Idea 10: CUDA not available")
        return

    native = VoltaPhase2Native.try_load()
    if native is None:
        print("SKIP GPU Idea 10: libvolta_phase2.so not built yet")
        return

    gkv = Gkv1Sm70GpuCodec(num_pivots=64, max_raw_bytes=512 * 1024, device="cuda:0", native=native)
    zkv = Zkv1CpuCodec(max_workers=2, num_pivots=64)
    try:
        # 1. Bidirectional GPU<->Python byte-level cross-validation across adversarial payloads
        rng = random.Random(77)
        cases = [
            ("zeros_512", b"\x00" * 512),
            ("single_byte", b"Z"),
            ("prime_1009", bytes((i * 17) & 0xFF for i in range(1009))),
            ("high_entropy_4099", bytes(rng.getrandbits(8) for _ in range(4099))),
        ]
        for label, raw in cases:
            expected_crc = ieee_crc32(raw)
            d_raw = torch.frombuffer(bytearray(raw), dtype=torch.uint8).cuda()

            # GPU encode -> independent Python CPU decode!
            gpu_pkt, gpu_crc_in = gkv.encode_bytes_gpu(d_raw)
            assert gpu_crc_in == expected_crc, f"{label}: GPU CRC {gpu_crc_in:#x} != {expected_crc:#x}"
            py_dec = rans32_interleaved_decode(gpu_pkt)
            assert py_dec == raw, f"{label}: GPU-encode -> Python-decode bit mismatch!"

            # Independent Python CPU encode -> GPU decode!
            py_pkt = rans32_interleaved_encode(raw, num_lanes=32)
            d_dec, gpu_crc_out = gkv.decode_bytes_gpu(py_pkt, expected_raw_len=len(raw))
            assert gpu_crc_out == expected_crc
            gpu_dec_bytes = d_dec.cpu().numpy().tobytes()
            assert gpu_dec_bytes == raw, f"{label}: Python-encode -> GPU-decode bit mismatch!"

        # 2. Full 2D KV tensor GPU pivot-delta + GPU rANS <-> CPU cross-decode
        num_rows, num_cols = 128, 256
        base = (torch.arange(num_cols, dtype=torch.int32) % 64) * 13 + 0x3C00
        mat = base.unsqueeze(0).repeat(num_rows, 1)
        g = torch.Generator(device="cpu").manual_seed(99)
        noise = torch.randint(-10, 11, mat.shape, generator=g, dtype=torch.int32)
        kv_gpu = ((mat + noise) & 0xFFFF).to(torch.uint16).cuda()

        unit_from_gpu = gkv.encode_kv_tensor_gpu(kv_gpu)
        assert unit_from_gpu.compression_ratio > 1.8, f"GPU KV ratio too low: {unit_from_gpu.compression_ratio:.2f}x"
        # Decode GPU-created unit on CPU AND on GPU -> both must match bit-identically!
        cpu_restored = zkv.decode_u16_rows(unit_from_gpu)
        gpu_restored = gkv.decode_kv_tensor_gpu(unit_from_gpu)
        assert torch.equal(kv_gpu, gpu_restored), "GPU->GPU KV tensor mismatch!"
        assert cpu_restored == kv_gpu.cpu().reshape(-1).tolist(), "GPU->CPU KV tensor mismatch!"

        print(
            f"PASS GPU Idea 10 (Bidirectional GPU<->CPU GKV1 Cross-Codec): "
            f"KV ratio={unit_from_gpu.compression_ratio:.2f}x, all 4 adversarial + KV tensor bit-exact "
            f"(CRC32=0x{unit_from_gpu.orig_crc32:08x})"
        )
    finally:
        gkv.close()
        zkv.close()


def test_gkv1_80sm_batched_pcie_optional() -> None:
    try:
        import torch
    except ImportError:
        print("SKIP GPU Idea 10 Batched: torch not installed")
        return
    if not torch.cuda.is_available():
        print("SKIP GPU Idea 10 Batched: CUDA not available")
        return

    native = VoltaPhase2Native.try_load()
    if native is None:
        print("SKIP GPU Idea 10 Batched: libvolta_phase2.so not built yet")
        return

    B, R, C = 128, 128, 256  # 128 pages x 64 KiB = 8 MiB
    batch_codec = Gkv1BatchSm70GpuCodec(
        max_pages=256, max_raw_bytes_per_page=R * C * 2, num_pivots=64, num_lanes=128,
        device="cuda:0", native=native,
    )
    zkv = Zkv1CpuCodec(max_workers=2, num_pivots=64)
    try:
        base = (torch.arange(C, dtype=torch.int32) % 64) * 13 + 0x3C00
        g = torch.Generator(device="cpu").manual_seed(202612)
        noise = torch.randint(-9, 10, (B, R, C), generator=g, dtype=torch.int32)
        kv_batch = ((base.view(1, 1, C) + noise) & 0xFFFF).to(torch.uint16).cuda()
        # Inject adversarial pages inside the batch: page 1 = all zeros, page 2 = high-entropy random
        kv_batch[1].zero_()
        kv_batch[2].copy_(torch.randint(0, 65536, (R, C), generator=g, dtype=torch.int32).to(torch.uint16).cuda())

        chunk = batch_codec.encode_kv_batch_to_pinned_host(kv_batch)
        assert chunk.compression_ratio > 1.8, f"Expected batched ratio > 1.8x, got {chunk.compression_ratio:.2f}x"

        # Verify independent pure-Python CPU decode of structured, all-zero, random, & last pages!
        for p_idx in (0, 1, 2, B - 1):
            unit = chunk.extract_page_unit(p_idx)
            py_u16 = zkv.decode_u16_rows(unit)
            expected_u16 = kv_batch[p_idx].cpu().reshape(-1).tolist()
            assert py_u16 == expected_u16, f"Batched GPU->Python cross-decode mismatch on page {p_idx}"

        # Full GPU batched decode + on-GPU parallel GF(2) CRC32 verification
        kv_restored, crc_errs = batch_codec.decode_kv_batch_from_pinned_host(chunk)
        assert crc_errs == 0, f"Expected 0 GPU CRC errors, got {crc_errs}"
        assert torch.equal(kv_batch, kv_restored), "Batched GPU restore mismatch!"

        # Negative test: corrupt 1 page's expected CRC32 and verify GPU detects exact 1 error!
        chunk.crcs_host[5] = int(chunk.crcs_host[5].item()) ^ 1
        _, bad_errs = batch_codec.decode_kv_batch_from_pinned_host(chunk)
        assert bad_errs == 1, f"Expected GPU CRC32 verify to catch 1 corrupted page, got {bad_errs}"

        # Real 256-page (16 MiB) PCIe Gen3 A/B benchmark on live V100
        ab = batch_codec.run_pcie_gen3_ab_benchmark(num_pages=256, num_rows=128, num_cols=256, iters=15)
        print(
            f"PASS GPU Idea 10 (80-SM Batched GKV1-128L, 16MiB PCIe A/B): "
            f"ratio={ab['compression_ratio']:.2f}x | "
            f"enc_only={ab['gpu_enc_only_ms']:.2f}ms ({ab['gpu_enc_only_gbps']:.1f} GB/s), "
            f"dec_only={ab['gpu_dec_only_ms']:.2f}ms ({ab['gpu_dec_only_gbps']:.1f} GB/s) | "
            f"D2H raw={ab['raw_d2h_ms']:.2f}ms vs GKV1={ab['e2e_offload_ms']:.2f}ms ({ab['offload_speedup']:.2f}x) | "
            f"H2D raw={ab['raw_h2d_ms']:.2f}ms vs GKV1={ab['e2e_restore_ms']:.2f}ms ({ab['restore_speedup']:.2f}x)"
        )
    finally:
        batch_codec.close()
        zkv.close()


def test_gkv1_crc_lut_per_device_contract_cpu() -> None:
    """Verify per-device CRC32 LUT initialization contract in gkv1_sm70_codec.cu."""
    codec_cu = Path(__file__).resolve().parents[1] / "csrc" / "idea10_kv_codec" / "gkv1_sm70_codec.cu"
    src = codec_cu.read_text(encoding="utf-8")
    assert "static bool g_crc_lut_ready = false;" not in src, (
        "Process-global bool g_crc_lut_ready breaks multi-GPU same-process CRC32 LUT init"
    )
    assert "std::atomic<bool> g_crc_lut_ready[" in src
    assert "cudaGetDevice(&dev)" in src
    assert "std::lock_guard<std::mutex>" in src
    print("PASS CPU Idea 10 (Per-Device CRC32 LUT Contract): OK")


def test_gkv1_multigpu_crc_lut_optional() -> None:
    """Verify same-process GPU 0 + GPU >= 1 both populate __constant__ CRC32 & GF(2) LUTs."""
    try:
        import torch
    except ImportError:
        print("SKIP Multi-GPU Idea 10: torch not installed")
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print("SKIP Multi-GPU Idea 10: requires >= 2 CUDA devices")
        return
    native = VoltaPhase2Native.try_load()
    if native is None:
        print("SKIP Multi-GPU Idea 10: libvolta_phase2.so not built yet")
        return

    payload = bytes((i * 31 + 7) & 0xFF for i in range(4099))
    expected_crc = ieee_crc32(payload)
    B, R, C = 4, 32, 128
    base = (torch.arange(C, dtype=torch.int32) % 64) * 13 + 0x3C00
    g = torch.Generator(device="cpu").manual_seed(20261207)
    noise = torch.randint(-6, 7, (B, R, C), generator=g, dtype=torch.int32)
    kv_cpu = ((base.view(1, 1, C) + noise) & 0xFFFF).to(torch.uint16)
    expected_page_crcs = [ieee_crc32(kv_cpu[p].numpy().tobytes()) for p in range(B)]

    for dev_idx in range(min(torch.cuda.device_count(), 2)):
        dev = f"cuda:{dev_idx}"
        gkv = Gkv1Sm70GpuCodec(num_pivots=64, max_raw_bytes=64 * 1024, device=dev, native=native)
        batch_codec = Gkv1BatchSm70GpuCodec(
            max_pages=B, max_raw_bytes_per_page=R * C * 2, num_pivots=64, num_lanes=128,
            device=dev, native=native,
        )
        try:
            d_raw = torch.frombuffer(bytearray(payload), dtype=torch.uint8).to(dev)
            pkt, gpu_crc_in = gkv.encode_bytes_gpu(d_raw)
            assert gpu_crc_in == expected_crc, f"{dev}: encode CRC {gpu_crc_in:#x} != {expected_crc:#x}"
            d_dec, gpu_crc_out = gkv.decode_bytes_gpu(pkt, expected_raw_len=len(payload))
            assert gpu_crc_out == expected_crc, f"{dev}: decode CRC {gpu_crc_out:#x} != {expected_crc:#x}"
            assert d_dec.cpu().numpy().tobytes() == payload

            kv_dev = kv_cpu.to(dev)
            chunk = batch_codec.encode_kv_batch_to_pinned_host(kv_dev)
            got_crcs = [int(chunk.crcs_host[p].item()) for p in range(B)]
            assert got_crcs == expected_page_crcs, f"{dev}: batched GF(2) CRC mismatch {got_crcs} != {expected_page_crcs}"
            kv_restored, crc_errs = batch_codec.decode_kv_batch_from_pinned_host(chunk)
            assert crc_errs == 0, f"{dev}: expected 0 batched CRC errors, got {crc_errs}"
            assert torch.equal(kv_dev, kv_restored)
        finally:
            batch_codec.close()
            gkv.close()

    print("PASS Multi-GPU Idea 10 (Same-process cuda:0 + cuda:1 CRC32 & GF(2) LUT init): OK")


if __name__ == "__main__":
    test_zkv1_and_gkv1_bit_exact_roundtrip_cpu()
    test_gkv1_crc_lut_per_device_contract_cpu()
    test_gkv1_gpu_bidirectional_cross_codec_optional()
    test_gkv1_80sm_batched_pcie_optional()
    test_gkv1_multigpu_crc_lut_optional()
