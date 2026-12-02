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

    # Run 6 steps where cold experts [4, 5, 6, 7] repeat frequently:
    # Step 0 streams over PCIe and promotes them; Steps 1..5 MUST serve them from persistent LFU HBM2 slots!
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
    test_pr1669_v2_gpu_marlin_parity_optional()
