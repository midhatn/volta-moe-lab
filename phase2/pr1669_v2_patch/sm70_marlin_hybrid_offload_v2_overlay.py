"""PR #1669 v2 GPU-executable overlay: LFU Persistent Cold Cache + 1-CTA PtrTable + CopyEngineGate.

Provides:
1. `HybridOffloadV2Coordinator`: CPU/GPU scheduling state coordinating `LfuColdSlotCache`,
   `Sm70ExpertPtrTable`, and `CopyEngineGate`.
2. `GpuLfuMarlinHybridOverlay`: genuine GPU runtime wrapping `1CatAI/1Cat-vLLM#1669`'s
   `MarlinHybridOffloadLayerState` & `MarlinHybridOffloadExperts`! Allocates a small persistent
   GPU LFU slot bank (`num_lfu_slots`) per layer; cold experts hit in the LFU bank execute
   directly from HBM2 via `fused_marlin_moe` with ZERO PCIe H2D transfers, while true cold
   misses transfer under `CopyEngineGate` and promote hot-tail misses via 1-CTA
   `Sm70ExpertPtrTable` patching.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_PY_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from volta_phase2.idea7_ptr_table_lfu import LfuColdSlotCache, Sm70ExpertPtrTable
from volta_phase2.idea8_copy_engine_gate import CopyEngineGate
from volta_phase2.native_lib import Sm70PtrPatchOpC


class HybridOffloadV2Coordinator:
    """Layer-pool coordinator bridging PR #1668 P2P, PR #1669 Hybrid Offload, and Ideas 7+8."""

    def __init__(
        self,
        num_experts: int,
        hot_expert_ids: Sequence[int],
        num_lfu_slots: int = 8,
        device: str = "cuda:0",
        enable_ptr_table: bool = True,
        enable_copy_gate: bool = True,
    ) -> None:
        self.num_experts = num_experts
        self.cache = LfuColdSlotCache(
            num_experts=num_experts,
            resident_hot_ids=hot_expert_ids,
            num_cache_slots=num_lfu_slots,
        )
        self.copy_gate = CopyEngineGate() if enable_copy_gate else None
        self.ptr_table = (
            Sm70ExpertPtrTable(num_experts=num_experts, device=device)
            if enable_ptr_table
            else None
        )

    def partition_cold_ids_with_lfu(
        self,
        routed_cold_ids: Sequence[int],
        promote_budget: int = 2,
    ) -> Dict[str, Any]:
        self.cache.step_decay()
        hits, misses = self.cache.observe_cold_batch(routed_cold_ids)
        promoted: List[int] = []
        protected = set(int(e) for e in routed_cold_ids)

        for miss_e in misses[: max(0, promote_budget)]:
            res = self.cache.begin_promote(miss_e, protected=protected)
            if res is not None:
                promoted.append(miss_e)

        return {
            "lfu_hits": hits,
            "pcie_misses": misses,
            "promote_candidates": promoted,
            "hit_rate": self.cache.hit_rate,
        }


class GpuLfuMarlinHybridOverlay:
    """Real GPU execution wrapper adding persistent LFU HBM2 slots over PR #1669 state.

    Given an initialized `MarlinHybridOffloadLayerState` (from `1Cat-vLLM` PR #1669)
    and a `MarlinHybridOffloadExperts` instance, this wrapper intercepts cold expert
    dispatches so repeated Zipf cold experts execute directly from persistent HBM2 LFU
    slots (`0` PCIe bytes!) while true misses stream under `CopyEngineGate` and promote
    into the LFU bank with 1-CTA `Sm70ExpertPtrTable` pointer-table updates.
    """

    def __init__(
        self,
        offload_state: Any,
        experts: Any,
        num_lfu_slots: int = 8,
        copy_gate: Optional[CopyEngineGate] = None,
    ) -> None:
        import torch

        self.state = offload_state
        self.experts = experts
        self.device = offload_state.local_to_hot.device
        self.num_lfu_slots = min(int(num_lfu_slots), int(offload_state.num_cold))
        self.copy_gate = copy_gate if copy_gate is not None else CopyEngineGate()

        self.cache = LfuColdSlotCache(
            num_experts=offload_state.num_local_experts,
            resident_hot_ids=offload_state.hot_expert_ids,
            num_cache_slots=self.num_lfu_slots,
            promote_min_hits=1.0,
        )
        self.ptr_table = Sm70ExpertPtrTable(
            num_experts=offload_state.num_local_experts,
            device=str(self.device),
        )

        # Persistent HBM2 LFU cache tensors (mirrors SharedLayerColdSlotPool tensor shapes)
        cw1 = offload_state.cold_w1
        cw2 = offload_state.cold_w2
        cw1s = offload_state.cold_w1_scale
        cw2s = offload_state.cold_w2_scale
        self.lfu_w1 = torch.empty((self.num_lfu_slots, *cw1.shape[1:]), dtype=cw1.dtype, device=self.device)
        self.lfu_w2 = torch.empty((self.num_lfu_slots, *cw2.shape[1:]), dtype=cw2.dtype, device=self.device)
        self.lfu_w1s = torch.empty((self.num_lfu_slots, *cw1s.shape[1:]), dtype=cw1s.dtype, device=self.device)
        self.lfu_w2s = torch.empty((self.num_lfu_slots, *cw2s.shape[1:]), dtype=cw2s.dtype, device=self.device)
        self.lfu_w1zp = (
            torch.empty((self.num_lfu_slots, *offload_state.cold_w1_zp.shape[1:]),
                        dtype=offload_state.cold_w1_zp.dtype, device=self.device)
            if offload_state.cold_w1_zp is not None else None
        )
        self.lfu_w2zp = (
            torch.empty((self.num_lfu_slots, *offload_state.cold_w2_zp.shape[1:]),
                        dtype=offload_state.cold_w2_zp.dtype, device=self.device)
            if offload_state.cold_w2_zp is not None else None
        )

        self.pcie_expert_copies_saved = 0
        self.pcie_expert_copies_issued = 0
        self._init_ptr_table(offload_state)

    def _init_ptr_table(self, st: Any) -> None:
        ops: List[Sm70PtrPatchOpC] = []
        for e in range(st.num_local_experts):
            is_hot = e in self.cache.resident_hot_set
            ops.append(
                Sm70PtrPatchOpC(
                    expert_id=e,
                    slot_id=int(st.local_to_hot[e].item()) if is_hot else int(st.local_to_cold[e].item()),
                    new_is_hbm=1 if is_hot else 0,
                    pad0=0,
                    w1_ptr=1 if is_hot else st.cold_w1.data_ptr(),
                    w1_scale_ptr=1 if is_hot else st.cold_w1_scale.data_ptr(),
                    w2_ptr=1 if is_hot else st.cold_w2.data_ptr(),
                    w2_scale_ptr=1 if is_hot else st.cold_w2_scale.data_ptr(),
                    w1_zp_ptr=0,
                    w2_zp_ptr=0,
                    generation=1,
                )
            )
        self.ptr_table.apply_patches(ops)

    def _copy_cold_to_lfu_slot(self, cold_local_idx: int, slot: int, stream) -> None:
        import torch

        st = self.state
        with torch.cuda.stream(stream):
            self.lfu_w1[slot].copy_(st.cold_w1[cold_local_idx], non_blocking=True)
            self.lfu_w2[slot].copy_(st.cold_w2[cold_local_idx], non_blocking=True)
            self.lfu_w1s[slot].copy_(st.cold_w1_scale[cold_local_idx], non_blocking=True)
            self.lfu_w2s[slot].copy_(st.cold_w2_scale[cold_local_idx], non_blocking=True)
            if self.lfu_w1zp is not None and st.cold_w1_zp is not None:
                self.lfu_w1zp[slot].copy_(st.cold_w1_zp[cold_local_idx], non_blocking=True)
            if self.lfu_w2zp is not None and st.cold_w2_zp is not None:
                self.lfu_w2zp[slot].copy_(st.cold_w2_zp[cold_local_idx], non_blocking=True)

    def apply_forward(
        self,
        hidden_states,
        w1_hot,
        w2_hot,
        topk_weights,
        topk_ids,
        activation,
    ):
        """Execute Hot + LFU-Cached-Cold + PCIe-Miss-Cold Marlin MoE with exact parity."""
        import torch
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            fused_marlin_moe,
            marlin_moe_intermediate_size,
        )

        st = self.state
        pool = st.shared_pool
        M, K = hidden_states.shape
        top_k = topk_ids.shape[1]
        N = marlin_moe_intermediate_size(w1_hot, w2_hot)
        w13_shard_n = (2 if activation.is_gated else 1) * N
        output = torch.zeros((M, K), dtype=hidden_states.dtype, device=self.device)

        flat_eid = topk_ids.reshape(-1).to(torch.int64)
        hot_slot = st.local_to_hot[flat_eid]
        cold_slot = st.local_to_cold[flat_eid]

        hot_idx = torch.nonzero(hot_slot >= 0, as_tuple=False).squeeze(-1)
        cold_idx = torch.nonzero(cold_slot >= 0, as_tuple=False).squeeze(-1)

        flat_w = topk_weights.reshape(-1)
        flat_tok = torch.arange(M, dtype=torch.int64, device=self.device).repeat_interleave(top_k)
        flat_x = hidden_states.unsqueeze(1).expand(M, top_k, K).reshape(-1, K)

        max_pairs = max(int(hot_idx.numel()), int(cold_idx.numel()), 1)
        cache13, cache2 = pool.get_nonblocking_caches(
            max_pairs, w13_shard_n, N, K, hidden_states.dtype
        )

        # 1. Hot resident HBM2 experts
        if hot_idx.numel() > 0:
            y_hot = torch.empty((hot_idx.numel(), K), dtype=output.dtype, device=self.device)
            fused_marlin_moe(
                hidden_states=flat_x[hot_idx].contiguous(),
                w1=w1_hot,
                w2=w2_hot,
                bias1=self.experts.w1_bias,
                bias2=self.experts.w2_bias,
                w1_scale=self.experts.w1_scale,
                w2_scale=self.experts.w2_scale,
                topk_weights=flat_w[hot_idx].unsqueeze(1).contiguous(),
                topk_ids=hot_slot[hot_idx].to(torch.int32).unsqueeze(1).contiguous(),
                quant_type_id=self.experts.quant_type_id,
                apply_router_weight_on_input=False,
                global_num_experts=st.num_hot,
                activation=activation,
                activation_func=self.experts.activation,
                moe_sum=None,
                expert_map=None,
                output=y_hot,
                intermediate_cache13=cache13,
                intermediate_cache2=cache2,
                w1_zeros=self.experts.w1_zp,
                w2_zeros=self.experts.w2_zp,
                workspace=pool.workspace,
                is_k_full=self.experts.is_k_full,
                input_dtype=self.experts.input_dtype,
                clamp_limit=self.experts.gemm1_clamp_limit,
            )
            output.index_add_(0, flat_tok[hot_idx], y_hot)

        if cold_idx.numel() == 0:
            return output

        # 2. Classify cold experts via LfuColdSlotCache (LFU HBM hits vs PCIe misses)
        self.cache.step_decay()
        cold_eids_host = [int(x) for x in flat_eid[cold_idx].cpu().tolist()]
        uniq_cold_eids = list(dict.fromkeys(cold_eids_host))
        lfu_hits_set = set()
        lfu_hits, pcie_misses = self.cache.observe_cold_batch(uniq_cold_eids)
        lfu_hits_set.update(lfu_hits)
        self.pcie_expert_copies_saved += len(lfu_hits)

        # Split cold token pairs into LFU-hit pairs (0 PCIe traffic!) vs PCIe-miss pairs
        hit_mask_list = [e in lfu_hits_set for e in cold_eids_host]
        hit_mask = torch.tensor(hit_mask_list, dtype=torch.bool, device=self.device)
        lfu_pair_idx = cold_idx[hit_mask]
        miss_pair_idx = cold_idx[~hit_mask]

        # 2a. Execute LFU-cached cold experts directly from persistent HBM2 LFU slots!
        if lfu_pair_idx.numel() > 0:
            lfu_slots_list = [
                self.cache.expert_to_cache_slot[int(e)]
                for e in flat_eid[lfu_pair_idx].cpu().tolist()
            ]
            lfu_slot_ids = torch.tensor(lfu_slots_list, dtype=torch.int32, device=self.device).unsqueeze(1)
            y_lfu = torch.empty((lfu_pair_idx.numel(), K), dtype=output.dtype, device=self.device)
            fused_marlin_moe(
                hidden_states=flat_x[lfu_pair_idx].contiguous(),
                w1=self.lfu_w1,
                w2=self.lfu_w2,
                bias1=None,
                bias2=None,
                w1_scale=self.lfu_w1s,
                w2_scale=self.lfu_w2s,
                topk_weights=flat_w[lfu_pair_idx].unsqueeze(1).contiguous(),
                topk_ids=lfu_slot_ids,
                quant_type_id=self.experts.quant_type_id,
                apply_router_weight_on_input=False,
                global_num_experts=self.num_lfu_slots,
                activation=activation,
                activation_func=self.experts.activation,
                moe_sum=None,
                expert_map=None,
                output=y_lfu,
                intermediate_cache13=cache13,
                intermediate_cache2=cache2,
                w1_zeros=self.lfu_w1zp if self.experts.w1_zp is not None else None,
                w2_zeros=self.lfu_w2zp if self.experts.w2_zp is not None else None,
                workspace=pool.workspace,
                is_k_full=self.experts.is_k_full,
                input_dtype=self.experts.input_dtype,
                clamp_limit=self.experts.gemm1_clamp_limit,
            )
            output.index_add_(0, flat_tok[lfu_pair_idx], y_lfu)

        # 2b. Stream true PCIe misses under CopyEngineGate, execute, and promote hot-tail misses
        if miss_pair_idx.numel() > 0:
            miss_cold_slots = cold_slot[miss_pair_idx].to(torch.int32)
            chunks = self.experts._prepare_cold_chunks(miss_cold_slots)
            x_miss = flat_x[miss_pair_idx].contiguous()
            w_miss = flat_w[miss_pair_idx].unsqueeze(1).contiguous()
            tok_miss = flat_tok[miss_pair_idx]
            bank = pool.bank_index(st.layer_id)
            for chunk_cold_ids, perm_sub, slot_ids_sub in chunks:
                with self.copy_gate.acquire_offload_batch():
                    pool.copy_chunk_to_bank(bank, chunk_cold_ids, st, non_blocking=False)
                self.pcie_expert_copies_issued += len(chunk_cold_ids)
                sub_out = torch.empty((perm_sub.numel(), K), dtype=output.dtype, device=self.device)
                self.experts._run_cold_marlin(
                    pool=pool,
                    bank_idx=bank,
                    x_sub=x_miss[perm_sub],
                    slot_ids_sub=slot_ids_sub,
                    w_sub=w_miss[perm_sub],
                    num_slots_active=len(chunk_cold_ids),
                    activation=activation,
                    apply_router_weight_on_input=False,
                    cache13=cache13,
                    cache2=cache2,
                    sub_out=sub_out,
                )
                output.index_add_(0, tok_miss[perm_sub], sub_out)

        # 3. Promote recurring misses into persistent LFU slots + 1-CTA pointer-table patch
        protected = set(uniq_cold_eids)
        patch_ops: List[Sm70PtrPatchOpC] = []
        for miss_e in pcie_misses[:4]:
            res = self.cache.begin_promote(miss_e, protected=protected)
            if res is None:
                continue
            slot, evicted = res
            if evicted >= 0:
                ev_cslot = int(st.local_to_cold[evicted].item())
                patch_ops.append(
                    Sm70PtrPatchOpC(
                        expert_id=evicted, slot_id=ev_cslot, new_is_hbm=0, pad0=0,
                        w1_ptr=st.cold_w1.data_ptr(), w1_scale_ptr=st.cold_w1_scale.data_ptr(),
                        w2_ptr=st.cold_w2.data_ptr(), w2_scale_ptr=st.cold_w2_scale.data_ptr(),
                        w1_zp_ptr=0, w2_zp_ptr=0, generation=self.cache.generation[evicted],
                    )
                )
            if patch_ops:
                # TLA+ PatchBeforeOverwrite: demote evicted pointer BEFORE DMA writes slot!
                self.ptr_table.apply_patches(patch_ops)
                patch_ops.clear()

            cold_idx_local = int(st.local_to_cold[miss_e].item())
            with self.copy_gate.acquire_offload_batch():
                self._copy_cold_to_lfu_slot(cold_idx_local, slot, pool.h2d_stream)
                pool.h2d_stream.synchronize()

            self.cache.finish_promote(miss_e, slot)
            patch_ops.append(
                Sm70PtrPatchOpC(
                    expert_id=miss_e, slot_id=slot, new_is_hbm=1, pad0=0,
                    w1_ptr=self.lfu_w1[slot].data_ptr(),
                    w1_scale_ptr=self.lfu_w1s[slot].data_ptr(),
                    w2_ptr=self.lfu_w2[slot].data_ptr(),
                    w2_scale_ptr=self.lfu_w2s[slot].data_ptr(),
                    w1_zp_ptr=self.lfu_w1zp[slot].data_ptr() if self.lfu_w1zp is not None else 0,
                    w2_zp_ptr=self.lfu_w2zp[slot].data_ptr() if self.lfu_w2zp is not None else 0,
                    generation=self.cache.generation[miss_e],
                )
            )
        if patch_ops:
            self.ptr_table.apply_patches(patch_ops)
        self.cache.check_invariants()
        return output


def get_v2_env_flags() -> Dict[str, Any]:
    return {
        "lfu_slots": int(os.environ.get("VLLM_SM70_HYBRID_V2_LFU_SLOTS", "8")),
        "copy_gate": os.environ.get("VLLM_SM70_HYBRID_V2_COPY_GATE", "1") == "1",
        "ptr_table_patch": os.environ.get("VLLM_SM70_HYBRID_V2_PTR_PATCH", "1") == "1",
    }
