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
        promote_budget: int = 4,
    ) -> None:
        import torch

        self.state = offload_state
        self.experts = experts
        self.device = offload_state.local_to_hot.device
        self.num_lfu_slots = min(int(num_lfu_slots), int(offload_state.num_cold))
        self.promote_budget = max(0, int(promote_budget))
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
        self.d2d_promotions = 0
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

    def _copy_chunk_guarded(
        self,
        pool: Any,
        bank_idx: int,
        chunk_cold_ids: Sequence[int],
        *,
        non_blocking: bool = True,
    ) -> None:
        with self.copy_gate.acquire_offload_batch():
            pool.copy_chunk_to_bank(bank_idx, chunk_cold_ids, self.state, non_blocking=non_blocking)
            if non_blocking and self.copy_gate.has_peer_activity():
                pool.h2d_stream.synchronize()

    def _copy_bank_slot_to_lfu_d2d(
        self,
        pool: Any,
        bank_idx: int,
        bank_slot_i: int,
        lfu_slot: int,
    ) -> None:
        """Zero-PCIe HBM2 Device-to-Device promotion from the resident staging bank slot."""
        self.lfu_w1[lfu_slot].copy_(pool.w1_banks[bank_idx][bank_slot_i], non_blocking=True)
        self.lfu_w2[lfu_slot].copy_(pool.w2_banks[bank_idx][bank_slot_i], non_blocking=True)
        self.lfu_w1s[lfu_slot].copy_(pool.w1_scale_banks[bank_idx][bank_slot_i], non_blocking=True)
        self.lfu_w2s[lfu_slot].copy_(pool.w2_scale_banks[bank_idx][bank_slot_i], non_blocking=True)
        w1_zp_banks = getattr(pool, "w1_zp_banks", None)
        w2_zp_banks = getattr(pool, "w2_zp_banks", None)
        if self.lfu_w1zp is not None and w1_zp_banks is not None:
            self.lfu_w1zp[lfu_slot].copy_(w1_zp_banks[bank_idx][bank_slot_i], non_blocking=True)
        if self.lfu_w2zp is not None and w2_zp_banks is not None:
            self.lfu_w2zp[lfu_slot].copy_(w2_zp_banks[bank_idx][bank_slot_i], non_blocking=True)

    def _promote_chunk_d2d(
        self,
        pool: Any,
        bank_idx: int,
        chunk_cold_ids: Sequence[int],
        promote_targets: Dict[int, int],
        protected: set[int],
        stream: Any = None,
    ) -> int:
        """Promote recurring misses via HBM2->HBM2 D2D copy while `bank_idx` is resident."""
        if not promote_targets or self.num_lfu_slots <= 0:
            return 0
        st = self.state
        promoted_cnt = 0
        promote_ops: List[Sm70PtrPatchOpC] = []
        for bank_slot_i, cold_local in enumerate(chunk_cold_ids):
            miss_e = promote_targets.pop(int(cold_local), None)
            if miss_e is None:
                continue
            res = self.cache.begin_promote(miss_e, protected=protected)
            if res is None:
                continue
            lfu_slot, evicted = res
            if evicted >= 0:
                ev_cslot = int(st.local_to_cold[evicted].item())
                # TLA+ PatchBeforeOverwrite: demote evicted pointer BEFORE D2D writes slot!
                self.ptr_table.apply_patches(
                    [
                        Sm70PtrPatchOpC(
                            expert_id=evicted,
                            slot_id=ev_cslot,
                            new_is_hbm=0,
                            pad0=0,
                            w1_ptr=st.cold_w1.data_ptr(),
                            w1_scale_ptr=st.cold_w1_scale.data_ptr(),
                            w2_ptr=st.cold_w2.data_ptr(),
                            w2_scale_ptr=st.cold_w2_scale.data_ptr(),
                            w1_zp_ptr=0,
                            w2_zp_ptr=0,
                            generation=self.cache.generation[evicted],
                        )
                    ],
                    stream=stream,
                )

            self._copy_bank_slot_to_lfu_d2d(pool, bank_idx, bank_slot_i, lfu_slot)
            self.d2d_promotions += 1
            promoted_cnt += 1
            self.cache.finish_promote(miss_e, lfu_slot)
            promote_ops.append(
                Sm70PtrPatchOpC(
                    expert_id=miss_e,
                    slot_id=lfu_slot,
                    new_is_hbm=1,
                    pad0=0,
                    w1_ptr=self.lfu_w1[lfu_slot].data_ptr(),
                    w1_scale_ptr=self.lfu_w1s[lfu_slot].data_ptr(),
                    w2_ptr=self.lfu_w2[lfu_slot].data_ptr(),
                    w2_scale_ptr=self.lfu_w2s[lfu_slot].data_ptr(),
                    w1_zp_ptr=self.lfu_w1zp[lfu_slot].data_ptr() if self.lfu_w1zp is not None else 0,
                    w2_zp_ptr=self.lfu_w2zp[lfu_slot].data_ptr() if self.lfu_w2zp is not None else 0,
                    generation=self.cache.generation[miss_e],
                )
            )
        if promote_ops:
            self.ptr_table.apply_patches(promote_ops, stream=stream)
        return promoted_cnt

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

        has_miss = miss_pair_idx.numel() > 0
        def_s = torch.cuda.current_stream(self.device)
        chunks = []
        base_bank = pool.bank_index(st.layer_id)
        num_banks = max(1, int(getattr(pool, "num_banks", 1)))
        ev0 = None

        # Pre-stage first cold-miss chunk asynchronously on h2d_stream behind LFU compute
        if has_miss:
            miss_cold_slots = cold_slot[miss_pair_idx].to(torch.int32)
            chunks = self.experts._prepare_cold_chunks(miss_cold_slots)
            x_miss = flat_x[miss_pair_idx].contiguous()
            w_miss = flat_w[miss_pair_idx].unsqueeze(1).contiguous()
            tok_miss = flat_tok[miss_pair_idx]
            if chunks:
                prep_ev = torch.cuda.Event()
                prep_ev.record(def_s)
                with torch.cuda.stream(pool.h2d_stream):
                    pool.h2d_stream.wait_event(prep_ev)
                    self._copy_chunk_guarded(pool, base_bank, chunks[0][0], non_blocking=True)
                self.pcie_expert_copies_issued += len(chunks[0][0])
                ev0 = torch.cuda.Event()
                ev0.record(pool.h2d_stream)

        # 2a. Execute LFU-cached cold experts directly from persistent HBM2 LFU slots!
        if lfu_pair_idx.numel() > 0:
            lfu_slots_list = [
                self.cache.expert_to_cache_slot[e]
                for e in cold_eids_host
                if e in lfu_hits_set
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

        # 2b. Execute async PCIe misses and promote hot-tail misses via ZERO-PCIe HBM2 D2D copy
        if has_miss and chunks:
            protected = set(uniq_cold_eids)
            promote_targets: Dict[int, int] = {
                int(st.local_to_cold[miss_e].item()): miss_e
                for miss_e in pcie_misses[: self.promote_budget]
            }
            if ev0 is not None:
                def_s.wait_event(ev0)
            bank_done_ev: List[Optional[Any]] = [None] * num_banks
            for c_idx, (chunk_cold_ids, perm_sub, slot_ids_sub) in enumerate(chunks):
                cur_bank = (base_bank + c_idx) % num_banks
                next_ev = None
                if c_idx + 1 < len(chunks) and num_banks > 1:
                    nxt_bank = (base_bank + c_idx + 1) % num_banks
                    nxt_eids = chunks[c_idx + 1][0]
                    with torch.cuda.stream(pool.h2d_stream):
                        prev_done = bank_done_ev[nxt_bank]
                        if prev_done is not None:
                            pool.h2d_stream.wait_event(prev_done)
                        self._copy_chunk_guarded(pool, nxt_bank, nxt_eids, non_blocking=True)
                    self.pcie_expert_copies_issued += len(nxt_eids)
                    next_ev = torch.cuda.Event()
                    next_ev.record(pool.h2d_stream)

                sub_out = torch.empty((perm_sub.numel(), K), dtype=output.dtype, device=self.device)
                self.experts._run_cold_marlin(
                    pool=pool,
                    bank_idx=cur_bank,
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

                # Promote directly from resident staging bank (0 extra PCIe bytes, 0 host sync!)
                self._promote_chunk_d2d(
                    pool=pool,
                    bank_idx=cur_bank,
                    chunk_cold_ids=chunk_cold_ids,
                    promote_targets=promote_targets,
                    protected=protected,
                    stream=def_s,
                )
                done_ev = torch.cuda.Event()
                done_ev.record(def_s)
                bank_done_ev[cur_bank] = done_ev

                if c_idx + 1 < len(chunks) and num_banks == 1:
                    nxt_eids = chunks[c_idx + 1][0]
                    with torch.cuda.stream(pool.h2d_stream):
                        pool.h2d_stream.wait_event(done_ev)
                        self._copy_chunk_guarded(pool, cur_bank, nxt_eids, non_blocking=True)
                    self.pcie_expert_copies_issued += len(nxt_eids)
                    next_ev = torch.cuda.Event()
                    next_ev.record(pool.h2d_stream)

                if next_ev is not None:
                    def_s.wait_event(next_ev)

        self.cache.check_invariants()
        return output


def get_v2_env_flags() -> Dict[str, Any]:
    return {
        "lfu_slots": int(os.environ.get("VLLM_SM70_HYBRID_V2_LFU_SLOTS", "8")),
        "copy_gate": os.environ.get("VLLM_SM70_HYBRID_V2_COPY_GATE", "1") == "1",
        "ptr_table_patch": os.environ.get("VLLM_SM70_HYBRID_V2_PTR_PATCH", "1") == "1",
    }
