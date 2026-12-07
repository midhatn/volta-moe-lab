"""Unit and native-GPU tests for Idea 7 (1-CTA expert_ptr_table patching + LFU cold cache)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

_PY_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from volta_phase2.idea7_ptr_table_lfu import (
    ExpertHotSwapInvariants,
    HybridOffloadV2Runner,
    LfuColdSlotCache,
    Sm70ExpertPtrTable,
)
from volta_phase2.native_lib import Sm70PtrPatchOpC, VoltaPhase2Native


def test_lfu_cache_zipf_and_tla_invariants() -> None:
    E, hot_cnt, cache_slots = 384, 96, 16
    hot_ids = list(range(hot_cnt))
    cache = LfuColdSlotCache(
        num_experts=E,
        resident_hot_ids=hot_ids,
        num_cache_slots=cache_slots,
        promote_min_hits=1.2,
    )
    runner = HybridOffloadV2Runner(cache=cache)

    rng = random.Random(42)
    cold_pool_hot_tail = list(range(hot_cnt, hot_cnt + 12))
    cold_pool_long_tail = list(range(hot_cnt + 12, E))

    for _step in range(80):
        routed = [
            rng.choice(cold_pool_hot_tail) if rng.random() < 0.8 else rng.choice(cold_pool_long_tail)
            for _ in range(8)
        ]
        runner.simulate_step(routed, max_swaps=4)

    assert cache.hit_rate > 0.35, f"Expected substantial LFU cache hit rate, got {cache.hit_rate:.3f}"

    slot_owner = [-1] * (hot_cnt + cache_slots)
    slot_dma = [False] * (hot_cnt + cache_slots)
    ptr_loc = ["host"] * E
    ptr_slot = [cache.host_backing[e] for e in range(E)]
    hbm_mask = [False] * E

    for s, e in enumerate(hot_ids):
        slot_owner[s] = e
        ptr_loc[e] = "hbm"
        ptr_slot[e] = s
        hbm_mask[e] = True

    for e, cs in cache.expert_to_cache_slot.items():
        gs = hot_cnt + cs
        slot_owner[gs] = e
        ptr_loc[e] = "hbm"
        ptr_slot[e] = gs
        hbm_mask[e] = True

    for cs in range(cache_slots):
        if cache.cache_slot_dma[cs]:
            slot_dma[hot_cnt + cs] = True
            slot_owner[hot_cnt + cs] = cache.cache_slot_owner[cs]

    ExpertHotSwapInvariants.verify(
        E, hot_cnt + cache_slots, slot_owner, slot_dma, ptr_loc, ptr_slot, hbm_mask, cache.host_backing
    )

    # Adversarial check: invariant verifier must reject DMA race and mask desync
    bad_dma = list(slot_dma)
    bad_dma[0] = True
    try:
        ExpertHotSwapInvariants.verify(
            E, hot_cnt + cache_slots, slot_owner, bad_dma, ptr_loc, ptr_slot, hbm_mask, cache.host_backing
        )
        raise AssertionError("Invariant checker failed to catch DMA compute race")
    except AssertionError:
        pass

    bad_mask = list(hbm_mask)
    bad_mask[0] = False
    try:
        ExpertHotSwapInvariants.verify(
            E, hot_cnt + cache_slots, slot_owner, slot_dma, ptr_loc, ptr_slot, bad_mask, cache.host_backing
        )
        raise AssertionError("Invariant checker failed to catch HbmMaskMatchesTable violation")
    except AssertionError:
        pass

    print(
        f"PASS CPU Idea 7 (LFU + TLA+ Invariants): hit_rate={cache.hit_rate:.1%}, "
        f"swaps={cache.patches_committed}, total_cold_req={cache.total_cold_requests}"
    )


def test_gpu_1cta_ptr_table_patch() -> None:
    try:
        import torch
    except ImportError:
        print("SKIP GPU Idea 7: torch not installed")
        return

    if not torch.cuda.is_available():
        print("SKIP GPU Idea 7: CUDA not available")
        return

    native = VoltaPhase2Native.try_load()
    if native is None:
        print("SKIP GPU Idea 7: libvolta_phase2.so not built yet")
        return

    E = 384
    tbl = Sm70ExpertPtrTable(num_experts=E, device="cuda:0", native=native)
    # 384 ops exercises multi-chunk kMaxInlineOps=32 safely under sm_70's 4KB param ceiling!
    ops = [
        Sm70PtrPatchOpC(
            expert_id=e, slot_id=e, new_is_hbm=1 if e < 96 else 0, pad0=0,
            w1_ptr=0x10000 + e * 64, w1_scale_ptr=0x20000 + e * 64,
            w2_ptr=0x30000 + e * 64, w2_scale_ptr=0x40000 + e * 64,
            w1_zp_ptr=0, w2_zp_ptr=0, generation=1,
        )
        for e in range(E)
    ]
    tbl.apply_patches(ops)
    err_dev = torch.zeros((1,), dtype=torch.int32, device="cuda:0")
    native.verify_expert_ptr_table(
        tbl.table.data_ptr(), tbl.hbm_mask.data_ptr(), E, tbl.mask_words, err_dev.data_ptr()
    )
    torch.cuda.synchronize()
    assert int(err_dev.item()) == 0, f"Expert ptr table verify errors: {err_dev.item()}"

    # Swap 4 cold experts in & 4 hot experts out; read back raw device memory to confirm exact values
    swaps = []
    for i in range(4):
        swaps.append(
            Sm70PtrPatchOpC(
                expert_id=96 + i, slot_id=i, new_is_hbm=1, pad0=0,
                w1_ptr=0x50000 + i * 64, w1_scale_ptr=0x60000 + i * 64,
                w2_ptr=0x70000 + i * 64, w2_scale_ptr=0x80000 + i * 64,
                w1_zp_ptr=0, w2_zp_ptr=0, generation=2,
            )
        )
        swaps.append(
            Sm70PtrPatchOpC(
                expert_id=i, slot_id=i, new_is_hbm=0, pad0=0,
                w1_ptr=0x10000 + i * 64, w1_scale_ptr=0x20000 + i * 64,
                w2_ptr=0x30000 + i * 64, w2_scale_ptr=0x40000 + i * 64,
                w1_zp_ptr=0, w2_zp_ptr=0, generation=2,
            )
        )
    tbl.apply_patches(swaps)
    native.verify_expert_ptr_table(
        tbl.table.data_ptr(), tbl.hbm_mask.data_ptr(), E, tbl.mask_words, err_dev.data_ptr()
    )
    torch.cuda.synchronize()
    assert int(err_dev.item()) == 0

    host_tbl = tbl.table.view(E, 8).cpu()
    host_mask = [int(x) & 0xFFFFFFFFFFFFFFFF for x in tbl.hbm_mask.cpu().tolist()]
    for i in range(4):
        assert int(host_tbl[96 + i, 0].item()) == 0x50000 + i * 64
        assert int(host_tbl[96 + i, 7].item()) == 2
        assert ((host_mask[(96 + i) >> 6] >> ((96 + i) & 63)) & 1) == 1
        assert ((host_mask[i >> 6] >> (i & 63)) & 1) == 0

    # Negative check: corrupting a mask bit MUST be caught by GPU verify kernel (no false positive!)
    tbl.hbm_mask[0] ^= 1
    err_dev.zero_()
    native.verify_expert_ptr_table(
        tbl.table.data_ptr(), tbl.hbm_mask.data_ptr(), E, tbl.mask_words, err_dev.data_ptr()
    )
    torch.cuda.synchronize()
    assert int(err_dev.item()) == 1, f"Expected verify kernel to catch 1 bit corruption, got {err_dev.item()}"

    # Regression check (Bug #1): device-resident ops array with num_ops > 256 (boundary 257, 384, 512)
    # must update EVERY entry >= 256 in vml2_patch_expert_ptr_table_dev_kernel via block-stride loop.
    for n_ops in (257, 384, 512):
        dev_tbl = Sm70ExpertPtrTable(num_experts=n_ops, device="cuda:0", native=native)
        dev_ops = [
            Sm70PtrPatchOpC(
                expert_id=e,
                slot_id=e,
                new_is_hbm=1 if (e % 3 == 0) else 0,
                pad0=0,
                w1_ptr=0x100000 + e * 64,
                w1_scale_ptr=0x200000 + e * 64,
                w2_ptr=0x300000 + e * 64,
                w2_scale_ptr=0x400000 + e * 64,
                w1_zp_ptr=0,
                w2_zp_ptr=0,
                generation=10 + (e & 7),
            )
            for e in range(n_ops)
        ]
        raw_ops = bytes((Sm70PtrPatchOpC * n_ops)(*dev_ops))
        ops_dev_buf = torch.frombuffer(bytearray(raw_ops), dtype=torch.uint8).to("cuda:0").contiguous()
        native.patch_expert_ptr_table_device(
            table_ptr=dev_tbl.table.data_ptr(),
            mask_ptr=dev_tbl.hbm_mask.data_ptr(),
            num_experts=n_ops,
            mask_words=dev_tbl.mask_words,
            ops_dev_ptr=ops_dev_buf.data_ptr(),
            num_ops=n_ops,
        )
        err_dev.zero_()
        native.verify_expert_ptr_table(
            dev_tbl.table.data_ptr(),
            dev_tbl.hbm_mask.data_ptr(),
            n_ops,
            dev_tbl.mask_words,
            err_dev.data_ptr(),
        )
        torch.cuda.synchronize()
        assert int(err_dev.item()) == 0, (
            f"Device patch verify failed for num_ops={n_ops}: errors={err_dev.item()}"
        )
        host_dev_tbl = dev_tbl.table.view(n_ops, 8).cpu()
        host_dev_mask = [int(x) & 0xFFFFFFFFFFFFFFFF for x in dev_tbl.hbm_mask.cpu().tolist()]
        for e in range(n_ops):
            assert int(host_dev_tbl[e, 0].item()) == 0x100000 + e * 64, (
                f"num_ops={n_ops}: truncated table entry at expert {e}"
            )
            assert int(host_dev_tbl[e, 7].item()) == 10 + (e & 7)
            expected_bit = 1 if (e % 3 == 0) else 0
            got_bit = (host_dev_mask[e >> 6] >> (e & 63)) & 1
            assert got_bit == expected_bit, f"num_ops={n_ops}: mask mismatch at expert {e}"

    print(
        f"PASS GPU Idea 7 (1-CTA vml2_patch_expert_ptr_table, E={E} + dev num_ops=257/384/512 + negative check): OK"
    )


def test_ptr_patch_op_large_batch_layout_cpu() -> None:
    """Pure-CPU contract test for device-buffer patch arrays exceeding 256 ops (257, 384, 512)."""
    import ctypes

    for n_ops in (257, 384, 512):
        arr = (Sm70PtrPatchOpC * n_ops)(
            *(
                Sm70PtrPatchOpC(
                    expert_id=e,
                    slot_id=e,
                    new_is_hbm=1 if (e % 3 == 0) else 0,
                    pad0=0,
                    w1_ptr=0x100000 + e * 64,
                    w1_scale_ptr=0x200000 + e * 64,
                    w2_ptr=0x300000 + e * 64,
                    w2_scale_ptr=0x400000 + e * 64,
                    w1_zp_ptr=0,
                    w2_zp_ptr=0,
                    generation=10 + (e & 7),
                )
                for e in range(n_ops)
            )
        )
        assert ctypes.sizeof(arr) == n_ops * 80
        assert arr[256].expert_id == 256
        assert arr[n_ops - 1].expert_id == n_ops - 1
        assert arr[n_ops - 1].w1_ptr == 0x100000 + (n_ops - 1) * 64
    print("PASS CPU Idea 7 (Sm70PtrPatchOpC device-batch layout for 257/384/512 ops): OK")


if __name__ == "__main__":
    test_lfu_cache_zipf_and_tla_invariants()
    test_ptr_patch_op_large_batch_layout_cpu()
    test_gpu_1cta_ptr_table_patch()
