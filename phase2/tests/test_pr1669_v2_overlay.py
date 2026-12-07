"""CPU + real vLLM GPU parity tests for PR #1669 v2 LFU + 1-CTA PtrTable + CopyEngineGate overlay."""

from __future__ import annotations

import sys
from pathlib import Path

_PAYLOAD = Path(__file__).resolve().parents[1]
if str(_PAYLOAD / "pr1669_v2_patch") not in sys.path:
    sys.path.insert(0, str(_PAYLOAD / "pr1669_v2_patch"))

from sm70_marlin_hybrid_offload_v2_overlay import (
    GpuLfuMarlinHybridOverlay,
    HybridOffloadV2Coordinator,
    get_v2_env_flags,
)


def test_pr1669_v2_coordinator_cpu() -> None:
    coord = HybridOffloadV2Coordinator(
        num_experts=384,
        hot_expert_ids=list(range(96)),
        num_lfu_slots=8,
        enable_ptr_table=False,
        enable_copy_gate=True,
    )
    assert coord.copy_gate is not None
    assert get_v2_env_flags()["lfu_slots"] >= 1

    for _ in range(5):
        out = coord.partition_cold_ids_with_lfu([96, 97, 98, 99, 250], promote_budget=4)
        for cand in out["promote_candidates"]:
            slot = coord.cache.cache_slot_owner.index(cand)
            coord.cache.finish_promote(cand, slot)

    assert coord.cache.hit_rate > 0.4
    coord.cache.check_invariants()
    print(f"PASS CPU PR #1669 v2 Overlay: lfu_hit_rate={coord.cache.hit_rate:.1%}")


def test_pr1669_v2_single_h2d_d2d_promote_cpu() -> None:
    """Verify miss+promote issues ONLY 1 async H2D transfer + zero-PCIe D2D promotion."""
    from volta_phase2.idea7_ptr_table_lfu import LfuColdSlotCache
    from volta_phase2.idea8_copy_engine_gate import CopyEngineGate

    events_log: list[tuple] = []

    class _FakeScalar:
        def __init__(self, v: int) -> None:
            self._v = int(v)

        def item(self) -> int:
            return self._v

    class _FakeSlot:
        def __init__(self, tag: str, ptr: int, val: str = "") -> None:
            self.tag = tag
            self._ptr = ptr
            self.val = val

        def data_ptr(self) -> int:
            return self._ptr

        def copy_(self, src: "_FakeSlot", non_blocking: bool = False) -> "_FakeSlot":
            assert non_blocking is True, f"Expected async non_blocking=True copy into {self.tag}"
            assert not src.tag.startswith("host_cold_"), (
                f"Redundant 2nd PCIe H2D copy detected from {src.tag} -> {self.tag}!"
            )
            self.val = src.val
            events_log.append(("d2d_copy", src.tag, self.tag, src.val))
            return self

    class _FakeHostTensor:
        def __init__(self, name: str, ptr: int, values: list[str]) -> None:
            self.name = name
            self._ptr = ptr
            self._values = values
            self.host_reads = 0

        def data_ptr(self) -> int:
            return self._ptr

        def __getitem__(self, idx: int) -> _FakeSlot:
            self.host_reads += 1
            return _FakeSlot(f"host_cold_{self.name}[{idx}]", self._ptr + idx * 64, self._values[idx])

    class _FakeStream:
        def __init__(self) -> None:
            self.sync_calls = 0

        def synchronize(self) -> None:
            self.sync_calls += 1

    class _FakePtrTable:
        def apply_patches(self, ops, stream=None) -> int:
            for op in ops:
                events_log.append(("ptr_patch", int(op.expert_id), int(op.slot_id), int(op.new_is_hbm)))
            return len(ops)

    class _FakePool:
        def __init__(self, num_banks: int = 2, slots_per_bank: int = 2) -> None:
            self.num_banks = num_banks
            self.h2d_stream = _FakeStream()
            self.h2d_calls: list[tuple[int, list[int], bool]] = []
            self.w1_banks = [[_FakeSlot(f"bank{b}.w1[{s}]", 0x1000 + b * 256 + s * 64) for s in range(slots_per_bank)] for b in range(num_banks)]
            self.w2_banks = [[_FakeSlot(f"bank{b}.w2[{s}]", 0x2000 + b * 256 + s * 64) for s in range(slots_per_bank)] for b in range(num_banks)]
            self.w1_scale_banks = [[_FakeSlot(f"bank{b}.w1s[{s}]", 0x3000 + b * 256 + s * 64) for s in range(slots_per_bank)] for b in range(num_banks)]
            self.w2_scale_banks = [[_FakeSlot(f"bank{b}.w2s[{s}]", 0x4000 + b * 256 + s * 64) for s in range(slots_per_bank)] for b in range(num_banks)]
            self.w1_zp_banks = None
            self.w2_zp_banks = None

        def copy_chunk_to_bank(self, bank_idx: int, chunk_cold_ids, state, *, non_blocking: bool = False) -> None:
            cids = [int(c) for c in chunk_cold_ids]
            self.h2d_calls.append((bank_idx, cids, non_blocking))
            for slot_i, cid in enumerate(cids):
                self.w1_banks[bank_idx][slot_i].val = state.cold_w1[cid].val
                self.w2_banks[bank_idx][slot_i].val = state.cold_w2[cid].val
                self.w1_scale_banks[bank_idx][slot_i].val = state.cold_w1_scale[cid].val
                self.w2_scale_banks[bank_idx][slot_i].val = state.cold_w2_scale[cid].val

    class _FakeState:
        def __init__(self) -> None:
            # Experts 0..1 hot, 2..5 cold -> cold indices 0..3
            self.local_to_cold = [_FakeScalar(-1), _FakeScalar(-1), _FakeScalar(0), _FakeScalar(1), _FakeScalar(2), _FakeScalar(3)]
            self.cold_w1 = _FakeHostTensor("w1", 0xA000, ["e2_w1", "e3_w1", "e4_w1", "e5_w1"])
            self.cold_w2 = _FakeHostTensor("w2", 0xB000, ["e2_w2", "e3_w2", "e4_w2", "e5_w2"])
            self.cold_w1_scale = _FakeHostTensor("w1s", 0xC000, ["e2_w1s", "e3_w1s", "e4_w1s", "e5_w1s"])
            self.cold_w2_scale = _FakeHostTensor("w2s", 0xD000, ["e2_w2s", "e3_w2s", "e4_w2s", "e5_w2s"])

    assert not hasattr(GpuLfuMarlinHybridOverlay, "_copy_cold_to_lfu_slot"), (
        "Legacy 2nd-H2D helper _copy_cold_to_lfu_slot should be removed in favor of D2D promotion"
    )

    overlay = object.__new__(GpuLfuMarlinHybridOverlay)
    overlay.state = _FakeState()
    overlay.num_lfu_slots = 2
    overlay.promote_budget = 4
    overlay.copy_gate = CopyEngineGate()
    overlay.cache = LfuColdSlotCache(
        num_experts=6, resident_hot_ids=[0, 1], num_cache_slots=2, promote_min_hits=1.0
    )
    overlay.ptr_table = _FakePtrTable()
    overlay.lfu_w1 = [_FakeSlot(f"lfu.w1[{s}]", 0x5000 + s * 64) for s in range(2)]
    overlay.lfu_w2 = [_FakeSlot(f"lfu.w2[{s}]", 0x6000 + s * 64) for s in range(2)]
    overlay.lfu_w1s = [_FakeSlot(f"lfu.w1s[{s}]", 0x7000 + s * 64) for s in range(2)]
    overlay.lfu_w2s = [_FakeSlot(f"lfu.w2s[{s}]", 0x8000 + s * 64) for s in range(2)]
    overlay.lfu_w1zp = None
    overlay.lfu_w2zp = None
    overlay.pcie_expert_copies_saved = 0
    overlay.pcie_expert_copies_issued = 0
    overlay.d2d_promotions = 0

    pool = _FakePool(num_banks=2, slots_per_bank=2)

    # Step 1: miss experts [2, 3] (cold indices [0, 1]) -> single async H2D + D2D promote
    overlay.cache.step_decay()
    hits, misses = overlay.cache.observe_cold_batch([2, 3])
    assert hits == [] and misses == [2, 3]
    overlay._copy_chunk_guarded(pool, 0, [0, 1], non_blocking=True)
    assert len(pool.h2d_calls) == 1 and pool.h2d_calls[0] == (0, [0, 1], True)
    assert pool.h2d_stream.sync_calls == 0, "Unexpected blocking sync when no peer activity"
    host_reads_after_h2d = overlay.state.cold_w1.host_reads
    assert host_reads_after_h2d == 2

    promoted = overlay._promote_chunk_d2d(
        pool, 0, [0, 1], promote_targets={0: 2, 1: 3}, protected={2, 3}, stream=None
    )
    assert promoted == 2 and overlay.d2d_promotions == 2
    assert overlay.state.cold_w1.host_reads == host_reads_after_h2d, (
        "Promotion read host cold_w1 instead of resident GPU staging bank!"
    )
    assert len(pool.h2d_calls) == 1, f"Expected exactly 1 H2D chunk transfer, got {len(pool.h2d_calls)}"
    assert overlay.lfu_w1[0].val == "e2_w1" and overlay.lfu_w1[1].val == "e3_w1"
    overlay.cache.check_invariants()

    # Step 2: miss expert 4 (cold idx 2) while [2] is hit & protected -> must evict 3 with PatchBeforeOverwrite!
    events_log.clear()
    overlay.cache.step_decay()
    hits, misses = overlay.cache.observe_cold_batch([2, 4])
    assert hits == [2] and misses == [4]
    overlay._copy_chunk_guarded(pool, 1, [2], non_blocking=True)
    host_reads_step2 = overlay.state.cold_w1.host_reads
    assert host_reads_step2 == 3  # exactly +1 H2D read for expert 4
    promoted2 = overlay._promote_chunk_d2d(
        pool, 1, [2], promote_targets={2: 4}, protected={2, 4}, stream=None
    )
    assert promoted2 == 1 and overlay.d2d_promotions == 3
    assert overlay.state.cold_w1.host_reads == host_reads_step2
    assert overlay.lfu_w1[1].val == "e4_w1"
    # Verify TLA+ PatchBeforeOverwrite order: demote(3) strictly precedes d2d_copy -> promote(4)
    assert events_log[0] == ("ptr_patch", 3, 1, 0), f"Expected demote first, got {events_log}"
    assert events_log[1][0] == "d2d_copy" and events_log[1][2] == "lfu.w1[1]"
    assert events_log[-1] == ("ptr_patch", 4, 1, 1)
    overlay.cache.check_invariants()

    # Verify CopyEngineGate.has_peer_activity() reports idle vs active peer state
    assert not overlay.copy_gate.has_peer_activity()
    with overlay.copy_gate.acquire_peer_graph():
        assert overlay.copy_gate.has_peer_activity()
    assert not overlay.copy_gate.has_peer_activity()

    print("PASS CPU PR #1669 v2 Single-H2D + Zero-PCIe D2D Promote & PatchBeforeOverwrite: OK")


def test_pr1669_v2_gpu_marlin_parity_optional() -> None:
    try:
        import torch
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig,
            FusedMoEParallelConfig,
            RoutingMethodType,
            int4_w4a16_moe_quant_config,
        )
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
        from vllm.model_executor.layers.fused_moe.experts.sm70_marlin_hybrid_offload import (
            MarlinHybridOffloadExperts,
            clear_shared_cold_slot_pools,
            partition_marlin_moe_layer_for_hybrid_offload,
            quantize_experts_to_marlin_u4b8,
        )
        from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import make_wna16_moe_kernel
        from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized
    except Exception as exc:
        print(f"SKIP GPU PR #1669 v2 Overlay: vLLM PR #1669 environment not active ({type(exc).__name__})")
        return

    if not torch.cuda.is_available():
        print("SKIP GPU PR #1669 v2 Overlay: CUDA not available")
        return

    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda:0"))
    clear_shared_cold_slot_pools()

    E, H, I, top_k, group_size = 16, 5120, 2304, 4, 128
    moe_cfg = FusedMoEConfig(
        num_experts=E,
        experts_per_token=top_k,
        hidden_dim=H,
        intermediate_size_per_partition=I,
        num_local_experts=E,
        num_logical_experts=E,
        activation=MoEActivation.SILU,
        device="cuda:0",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.float16,
    )

    gen = torch.Generator(device="cuda:0").manual_seed(71)
    w1_fp16 = torch.randn((E, 2 * I, H), dtype=torch.float16, device="cuda:0", generator=gen) * 0.04
    w2_fp16 = torch.randn((E, H, I), dtype=torch.float16, device="cuda:0", generator=gen) * 0.04
    bank = quantize_experts_to_marlin_u4b8(w1_fp16, w2_fp16, group_size=group_size)
    del w1_fp16, w2_fp16

    def _mk_layer():
        empty_g = torch.empty((E, 0), dtype=torch.int32, device="cuda:0")
        layer = torch.nn.Module()
        layer.layer_id = 0
        layer.register_parameter("w13_qweight", torch.nn.Parameter(bank.w1_q.clone(), requires_grad=False))
        layer.register_parameter("w2_qweight", torch.nn.Parameter(bank.w2_q.clone(), requires_grad=False))
        layer.register_parameter("w13_scales", torch.nn.Parameter(bank.w1_s.clone(), requires_grad=False))
        layer.register_parameter("w2_scales", torch.nn.Parameter(bank.w2_s.clone(), requires_grad=False))
        layer.register_parameter("w13_g_idx", torch.nn.Parameter(empty_g.clone(), requires_grad=False))
        layer.register_parameter("w2_g_idx", torch.nn.Parameter(empty_g.clone(), requires_grad=False))
        layer.register_parameter("w13_g_idx_sort_indices", torch.nn.Parameter(empty_g.clone(), requires_grad=False))
        layer.register_parameter("w2_g_idx_sort_indices", torch.nn.Parameter(empty_g.clone(), requires_grad=False))
        return layer

    ref_layer = _mk_layer()
    ref_qcfg = int4_w4a16_moe_quant_config(
        w1_scale=ref_layer.w13_scales, w2_scale=ref_layer.w2_scales,
        w1_zp=None, w2_zp=None, block_shape=[0, group_size],
    )
    ref_kernel = make_wna16_moe_kernel(
        moe_quant_config=ref_qcfg, moe_config=moe_cfg, experts_cls=MarlinExperts, is_k_full=True,
        w13_g_idx=ref_layer.w13_g_idx, w2_g_idx=ref_layer.w2_g_idx,
        w13_g_idx_sort_indices=ref_layer.w13_g_idx_sort_indices,
        w2_g_idx_sort_indices=ref_layer.w2_g_idx_sort_indices,
    )

    off_layer = _mk_layer()
    state = partition_marlin_moe_layer_for_hybrid_offload(
        off_layer, num_hot_experts=4, num_slots_per_bank=4, policy="first", overlapped=True, set_weight_aliases=True,
    )
    assert state is not None
    off_qcfg = int4_w4a16_moe_quant_config(
        w1_scale=off_layer.w13_scales, w2_scale=off_layer.w2_scales,
        w1_zp=None, w2_zp=None, block_shape=[0, group_size],
    )
    off_kernel = make_wna16_moe_kernel(
        moe_quant_config=off_qcfg, moe_config=moe_cfg, experts_cls=MarlinExperts, is_k_full=True,
        w13_g_idx=off_layer.w13_g_idx, w2_g_idx=off_layer.w2_g_idx,
        w13_g_idx_sort_indices=off_layer.w13_g_idx_sort_indices,
        w2_g_idx_sort_indices=off_layer.w2_g_idx_sort_indices,
        hybrid_offload_state=state,
    )
    assert isinstance(off_kernel.fused_experts, MarlinHybridOffloadExperts)

    overlay = GpuLfuMarlinHybridOverlay(state, off_kernel.fused_experts, num_lfu_slots=4)

    # Instrument H2D staging copies to verify async non_blocking=True and exactly 1 H2D copy per miss
    h2d_record: list[tuple[int, int, bool]] = []
    orig_copy_chunk = state.shared_pool.copy_chunk_to_bank

    def _tracked_copy_chunk(bank_idx, chunk_eids, st_arg, *, non_blocking=False):
        h2d_record.append((int(bank_idx), len(chunk_eids), bool(non_blocking)))
        return orig_copy_chunk(bank_idx, chunk_eids, st_arg, non_blocking=non_blocking)

    state.shared_pool.copy_chunk_to_bank = _tracked_copy_chunk

    # Run 6 steps where cold experts [4, 5, 6, 7] repeat frequently:
    # Step 0 streams over PCIe and promotes them via zero-PCIe D2D; Steps 1..5 serve them from HBM2!
    max_err = 0.0
    for step in range(6):
        x = torch.randn((32, H), dtype=torch.float16, device="cuda:0") * 0.2
        ids = torch.tensor(
            [[0, 1, 4, 5] if (t % 2 == 0) else [2, 6, 7, 8 + (step % 4)] for t in range(32)],
            dtype=torch.int32, device="cuda:0",
        )
        w = torch.full((32, top_k), 0.25, dtype=torch.float32, device="cuda:0")
        y_ref = ref_kernel.apply(
            hidden_states=x, w1=ref_layer.w13_qweight, w2=ref_layer.w2_qweight,
            topk_weights=w, topk_ids=ids, activation=MoEActivation.SILU,
            global_num_experts=E, expert_map=None, apply_router_weight_on_input=False,
        )
        y_v2 = overlay.apply_forward(
            hidden_states=x, w1_hot=off_layer.w13_qweight, w2_hot=off_layer.w2_qweight,
            topk_weights=w, topk_ids=ids, activation=MoEActivation.SILU,
        )
        err = (y_v2 - y_ref).abs().max().item()
        max_err = max(max_err, err)
        assert err < 1e-2, f"Step {step}: PR #1669 v2 LFU parity error {err}"

    assert overlay.pcie_expert_copies_saved >= 16, (
        f"Expected >=16 saved PCIe expert copies via LFU cache, got {overlay.pcie_expert_copies_saved}"
    )
    assert overlay.d2d_promotions >= 4, (
        f"Expected >=4 zero-PCIe D2D promotions, got {overlay.d2d_promotions}"
    )
    assert h2d_record and all(nb for _b, _n, nb in h2d_record), (
        f"Expected all H2D staging copies to use non_blocking=True, got {h2d_record}"
    )
    total_h2d_experts = sum(n for _b, n, _nb in h2d_record)
    assert total_h2d_experts == overlay.pcie_expert_copies_issued, (
        f"H2D expert transfer mismatch: tracked={total_h2d_experts} vs issued={overlay.pcie_expert_copies_issued}"
    )
    # 6 steps: step 0 misses 5 cold experts [4,5,6,7,8] (promotes 4 via D2D -> 0 extra H2D!);
    # steps 1..5 each miss only 1 cold expert (8 + step%4), so total H2D experts == 10 (NOT 14+).
    assert total_h2d_experts == 10, (
        f"Expected exactly 10 single-H2D cold-expert transfers across 6 steps, got {total_h2d_experts}"
    )
    err_dev = torch.zeros((1,), dtype=torch.int32, device="cuda:0")
    if overlay.ptr_table.native is not None:
        overlay.ptr_table.native.verify_expert_ptr_table(
            overlay.ptr_table.table.data_ptr(),
            overlay.ptr_table.hbm_mask.data_ptr(),
            E,
            overlay.ptr_table.mask_words,
            err_dev.data_ptr(),
        )
        torch.cuda.synchronize()
        assert int(err_dev.item()) == 0

    print(
        f"PASS GPU PR #1669 v2 Overlay (Real Marlin W4A16 + LFU + 1-CTA PtrTable + CopyGate): "
        f"max_err={max_err:.6f}, pcie_copies_saved={overlay.pcie_expert_copies_saved}, "
        f"pcie_copies_issued={overlay.pcie_expert_copies_issued}, lfu_hit_rate={overlay.cache.hit_rate:.1%}"
    )
    clear_shared_cold_slot_pools()


if __name__ == "__main__":
    test_pr1669_v2_coordinator_cpu()
    test_pr1669_v2_single_h2d_d2d_promote_cpu()
    test_pr1669_v2_gpu_marlin_parity_optional()
