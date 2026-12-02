"""Live A/B benchmark: PR #1669 v1 (AsyncOverlap, LFU=0) vs v2 (Persistent LFU + D2D Promote + CopyGate).

Measures real `MarlinHybridOffloadExperts` (`fused_marlin_moe` W4A16) latency, PCIe
cold-copy savings, LFU hit rate, VRAM footprint, and FP16 numerical parity across
both stationary Zipf cold-tail and shifted-domain workloads on Volta (`sm_70`).
"""

from __future__ import annotations

import argparse
import math
import random
import time
from typing import List, Tuple

import torch


def _sample_zipf_steps(
    *,
    num_steps: int,
    tokens: int,
    num_experts: int,
    top_k: int,
    hot_count: int,
    domain_cold_start: int,
    domain_cold_span: int,
    cold_domain_prob: float,
    cold_routing_prob: float,
    seed: int,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Generate deterministic multi-step Zipf MoE routing traces (CPU -> GPU)."""
    rng = random.Random(seed)
    steps: List[Tuple[torch.Tensor, torch.Tensor]] = []
    dom_ids = [domain_cold_start + i for i in range(domain_cold_span) if domain_cold_start + i < num_experts]
    tail_ids = [e for e in range(hot_count, num_experts) if e not in set(dom_ids)]

    for _ in range(num_steps):
        ids_rows = []
        for _t in range(tokens):
            chosen = set()
            while len(chosen) < top_k:
                if rng.random() < cold_routing_prob:
                    if rng.random() < cold_domain_prob and dom_ids:
                        e = rng.choice(dom_ids)
                    elif tail_ids:
                        e = rng.choice(tail_ids)
                    else:
                        e = rng.randrange(hot_count, num_experts)
                else:
                    # Power-law draw inside static hot tier
                    u = rng.random()
                    idx = min(hot_count - 1, int(hot_count * (u ** 2.2)))
                    e = idx
                chosen.add(e)
            ids_rows.append(sorted(chosen))
        ids_t = torch.tensor(ids_rows, dtype=torch.int32, device="cuda:0")
        w_t = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32, device="cuda:0")
        steps.append((ids_t, w_t))
    return steps


def run_v1_vs_v2_benchmark(
    *,
    num_experts: int = 128,
    num_hot: int = 32,
    num_lfu_slots: int = 24,
    slots_per_bank: int = 8,
    hidden: int = 5120,
    intermediate: int = 2304,
    top_k: int = 6,
    group_size: int = 128,
    warmup_steps: int = 10,
    timed_steps: int = 24,
    enable_ptr_table: bool = True,
) -> None:
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
        int4_w4a16_moe_quant_config,
    )
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
    from vllm.model_executor.layers.fused_moe.experts.sm70_marlin_hybrid_offload import (
        Sm70CopyEngineGate,
        clear_shared_cold_slot_pools,
        partition_marlin_moe_layer_for_hybrid_offload,
        quantize_experts_to_marlin_u4b8,
    )
    from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import make_wna16_moe_kernel
    from vllm.v1.worker.workspace import init_workspace_manager, is_workspace_manager_initialized

    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda:0"))
    clear_shared_cold_slot_pools()

    moe_cfg = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size_per_partition=intermediate,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device="cuda:0",
        routing_method=RoutingMethodType.Default,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.float16,
    )

    print(
        f"Quantizing W4A16 Marlin bank: E={num_experts} (hot={num_hot}, cold={num_experts - num_hot}, "
        f"v2_lfu={num_lfu_slots}), H={hidden}, I={intermediate}, top_k={top_k}, g={group_size} ..."
    )
    # Quantize 16 distinct experts and tile deterministically to keep setup fast while maintaining
    # realistic full-size 128-expert pinned cold backing & HBM2 footprints!
    gen = torch.Generator(device="cuda:0").manual_seed(2026)
    base_e = min(16, num_experts)
    w1_fp16 = torch.randn((base_e, 2 * intermediate, hidden), dtype=torch.float16, device="cuda:0", generator=gen) * 0.03
    w2_fp16 = torch.randn((base_e, hidden, intermediate), dtype=torch.float16, device="cuda:0", generator=gen) * 0.03
    sub_bank = quantize_experts_to_marlin_u4b8(w1_fp16, w2_fp16, group_size=group_size)
    del w1_fp16, w2_fp16

    reps = math.ceil(num_experts / base_e)
    w1_q_all = sub_bank.w1_q.repeat(reps, 1, 1)[:num_experts].contiguous()
    w2_q_all = sub_bank.w2_q.repeat(reps, 1, 1)[:num_experts].contiguous()
    w1_s_all = sub_bank.w1_s.repeat(reps, 1, 1)[:num_experts].contiguous()
    w2_s_all = sub_bank.w2_s.repeat(reps, 1, 1)[:num_experts].contiguous()
    del sub_bank
    torch.cuda.empty_cache()

    def _build_arm(lfu_slots: int, use_gate: bool, use_ptr: bool):
        empty_g = torch.empty((num_experts, 0), dtype=torch.int32, device="cuda:0")
        layer = torch.nn.Module()
        layer.layer_id = 0
        layer.register_parameter("w13_qweight", torch.nn.Parameter(w1_q_all.clone(), requires_grad=False))
        layer.register_parameter("w2_qweight", torch.nn.Parameter(w2_q_all.clone(), requires_grad=False))
        layer.register_parameter("w13_scales", torch.nn.Parameter(w1_s_all.clone(), requires_grad=False))
        layer.register_parameter("w2_scales", torch.nn.Parameter(w2_s_all.clone(), requires_grad=False))
        layer.register_parameter("w13_g_idx", torch.nn.Parameter(empty_g.clone(), requires_grad=False))
        layer.register_parameter("w2_g_idx", torch.nn.Parameter(empty_g.clone(), requires_grad=False))
        layer.register_parameter("w13_g_idx_sort_indices", torch.nn.Parameter(empty_g.clone(), requires_grad=False))
        layer.register_parameter("w2_g_idx_sort_indices", torch.nn.Parameter(empty_g.clone(), requires_grad=False))

        gate = Sm70CopyEngineGate() if use_gate else None
        st = partition_marlin_moe_layer_for_hybrid_offload(
            layer,
            num_hot_experts=num_hot,
            num_slots_per_bank=slots_per_bank,
            policy="first",
            overlapped=True,
            set_weight_aliases=True,
            num_lfu_slots=lfu_slots,
            lfu_promote_budget=4,
            lfu_min_hits=1.0,
            enable_copy_gate=use_gate,
            copy_gate=gate,
            enable_ptr_table=use_ptr,
        )
        assert st is not None
        qcfg = int4_w4a16_moe_quant_config(
            w1_scale=layer.w13_scales,
            w2_scale=layer.w2_scales,
            w1_zp=None,
            w2_zp=None,
            block_shape=[0, group_size],
        )
        kern = make_wna16_moe_kernel(
            moe_quant_config=qcfg,
            moe_config=moe_cfg,
            experts_cls=MarlinExperts,
            is_k_full=True,
            w13_g_idx=layer.w13_g_idx,
            w2_g_idx=layer.w2_g_idx,
            w13_g_idx_sort_indices=layer.w13_g_idx_sort_indices,
            w2_g_idx_sort_indices=layer.w2_g_idx_sort_indices,
            hybrid_offload_state=st,
        )
        return layer, st, kern

    layer_v1, st_v1, kern_v1 = _build_arm(0, False, False)
    layer_v2, st_v2, kern_v2 = _build_arm(num_lfu_slots, True, enable_ptr_table)
    del w1_q_all, w2_q_all, w1_s_all, w2_s_all
    torch.cuda.empty_cache()

    mib = 1024 * 1024
    lfu_mb = st_v2.lfu_cache.memory_footprint_bytes() / mib if st_v2.lfu_cache is not None else 0.0
    print(
        f"Footprint (1 layer, E={num_experts}): "
        f"v1 Hot={st_v1.resident_hot_vram_bytes/mib:.1f} MiB | "
        f"v2 Hot+LFU({num_lfu_slots})={st_v2.resident_hot_vram_bytes/mib:.1f} MiB (+{lfu_mb:.1f} MiB LFU) | "
        f"Pinned Cold={st_v1.pinned_cold_ram_bytes/mib:.1f} MiB"
    )
    ptr_mode = (
        "1-CTA_GPU"
        if (st_v2.lfu_cache is not None and st_v2.lfu_cache.ptr_table is not None)
        else "builtin_gpu_map"
    )
    print(f"v2 Pointer Table Mode: {ptr_mode}")

    regimes = [
        ("Decode_T1_DomainShift", 1, 48, 16, 0.90, 0.70, 101),
        ("Decode_T16_ZipfTail", 16, 32, 20, 0.85, 0.45, 202),
        ("Decode_T16_DomainShift", 16, 48, 20, 0.90, 0.70, 303),
        ("Prefill_T256_ZipfTail", 256, 32, 20, 0.85, 0.45, 404),
    ]

    for name, T, dom_start, dom_span, dom_prob, cold_prob, seed in regimes:
        # Reset LFU cache cleanly per regime (using demote_before_overwrite to keep 1-CTA ptr_table consistent)
        if st_v2.lfu_cache is not None:
            lfu = st_v2.lfu_cache
            for s_idx, owner in enumerate(list(lfu.slot_owner)):
                if owner >= 0:
                    lfu.demote_before_overwrite(owner, s_idx, st_v2)
            lfu.scores.clear()
            lfu.total_cold_requests = 0
            lfu.cache_hits = 0
            lfu.pcie_copies_saved = 0
            lfu.promotions = 0
            lfu.evictions = 0
            lfu.d2d_promotions = 0

        x = torch.randn((T, hidden), dtype=torch.float16, device="cuda:0") * 0.15
        all_steps = _sample_zipf_steps(
            num_steps=warmup_steps + timed_steps,
            tokens=T,
            num_experts=num_experts,
            top_k=top_k,
            hot_count=num_hot,
            domain_cold_start=dom_start,
            domain_cold_span=dom_span,
            cold_domain_prob=dom_prob,
            cold_routing_prob=cold_prob,
            seed=seed,
        )
        warm = all_steps[:warmup_steps]
        timed = all_steps[warmup_steps:]

        def _run_v1(ids_t, w_t):
            return kern_v1.apply(
                hidden_states=x, w1=layer_v1.w13_qweight, w2=layer_v1.w2_qweight,
                topk_weights=w_t, topk_ids=ids_t, activation=MoEActivation.SILU,
                global_num_experts=num_experts, expert_map=None, apply_router_weight_on_input=False,
            )

        def _run_v2(ids_t, w_t):
            return kern_v2.apply(
                hidden_states=x, w1=layer_v2.w13_qweight, w2=layer_v2.w2_qweight,
                topk_weights=w_t, topk_ids=ids_t, activation=MoEActivation.SILU,
                global_num_experts=num_experts, expert_map=None, apply_router_weight_on_input=False,
            )

        # Warmup both arms + check exact FP16 parity on last warmup step
        for ids_t, w_t in warm:
            y1 = _run_v1(ids_t, w_t)
            y2 = _run_v2(ids_t, w_t)
        torch.cuda.synchronize()
        parity_err = (y2 - y1).abs().max().item()
        assert parity_err < 1e-2, f"{name}: v1 vs v2 parity error {parity_err}"

        # Reset counters right before timed window to measure steady-state hit rate accurately
        if st_v2.lfu_cache is not None:
            st_v2.lfu_cache.total_cold_requests = 0
            st_v2.lfu_cache.cache_hits = 0
            st_v2.lfu_cache.pcie_copies_saved = 0
            st_v2.lfu_cache.d2d_promotions = 0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for ids_t, w_t in timed:
            _run_v1(ids_t, w_t)
        torch.cuda.synchronize()
        v1_ms = (time.perf_counter() - t0) / len(timed) * 1e3

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for ids_t, w_t in timed:
            _run_v2(ids_t, w_t)
        torch.cuda.synchronize()
        v2_ms = (time.perf_counter() - t0) / len(timed) * 1e3

        lfu = st_v2.lfu_cache
        assert lfu is not None
        lfu.check_invariants()
        if lfu.ptr_table is not None and lfu.ptr_table.native is not None:
            err_dev = torch.zeros((1,), dtype=torch.int32, device="cuda:0")
            lfu.ptr_table.native.verify_expert_ptr_table(
                lfu.ptr_table.table.data_ptr(),
                lfu.ptr_table.hbm_mask.data_ptr(),
                num_experts,
                lfu.ptr_table.mask_words,
                err_dev.data_ptr(),
            )
            torch.cuda.synchronize()
            assert int(err_dev.item()) == 0, f"{name}: 1-CTA ptr_table errors={err_dev.item()}"
        print(
            f"[{name:22s}] v1_AsyncOverlap={v1_ms:6.2f} ms | v2_LFU+Gate={v2_ms:6.2f} ms "
            f"({v1_ms / v2_ms:4.2f}x) | LFU_hit={lfu.hit_rate:5.1%} "
            f"(saved={lfu.pcie_copies_saved:3d}/{lfu.total_cold_requests:3d}, d2d={lfu.d2d_promotions:2d}) | "
            f"parity={parity_err:.6f}"
        )

    clear_shared_cold_slot_pools()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--hot", type=int, default=32)
    ap.add_argument("--lfu-slots", type=int, default=24)
    ap.add_argument("--steps", type=int, default=24)
    args = ap.parse_args()
    run_v1_vs_v2_benchmark(
        num_experts=args.experts,
        num_hot=args.hot,
        num_lfu_slots=args.lfu_slots,
        timed_steps=args.steps,
    )
