"""Option 2B: EvenMoE 43-Layer Balancer Benchmark & 2-Tier Hybrid Pinned-RAM-to-ForeignSlot Offload Engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from .config import load_topology_config
from .idea2_mini_megamoe import plan_llep_reference
from .idea5_decode_hybrid import EasyBalanceScheduler
from .marlin_megamoe import (
    MarlinExpertBank,
    MarlinSharedForeignSlotPool,
    _run_marlin_expert_subset,
    quantize_experts_to_marlin_u4b8,
)
from .native_lib import VoltaMoeNative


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

    def evaluate_profile(self, profile_matrix: np.ndarray, world_size: int = 8) -> LayerBalanceSummary:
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
            # Count replicas per logical expert and divide load equally among its replicas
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
            # Normalize layer counts to an 8192-token/rank microbatch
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
    - Tier 2 (Pinned Host RAM -> MarlinSharedForeignSlotPool[bank] async H2D prefetch):
      Cold Marlin uint4b8 experts stored in pinned CPU RAM and streamed into double-buffered
      foreign slots on a dedicated high-priority h2d_stream overlapped behind Tier 1 compute.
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
    ) -> None:
        import torch
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new

        assert intermediate % (2 * group_size) == 0, f"I={intermediate} must be divisible by 2*group_size={2*group_size} for TP=2"
        self.native = native
        self.hidden = hidden
        self.intermediate = intermediate
        self.tp_intermediate = intermediate // 2
        self.num_hot = num_hot_experts
        self.num_cold = num_cold_experts
        self.num_experts = num_hot_experts + num_cold_experts
        self.group_size = group_size
        self.num_slots = num_slots_per_bank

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
        cw1q_l, cw1s_l, cw2q_l, cw2s_l = [], [], [], []
        for start in range(0, num_cold_experts, 16):
            cnt = min(16, num_cold_experts - start)
            w1_c = torch.randn((cnt, 2 * intermediate, hidden), dtype=torch.float16, device="cuda:0") * 0.03
            w2_c = torch.randn((cnt, hidden, intermediate), dtype=torch.float16, device="cuda:0") * 0.03
            cb = quantize_experts_to_marlin_u4b8(w1_c, w2_c, group_size=group_size)
            cw1q_l.append(cb.w1_q.cpu()); cw1s_l.append(cb.w1_s.cpu())
            cw2q_l.append(cb.w2_q.cpu()); cw2s_l.append(cb.w2_s.cpu())
            del w1_c, w2_c, cb
        torch.cuda.empty_cache()

        self.cold_host_w1_q = torch.cat(cw1q_l, dim=0).pin_memory()
        self.cold_host_w1_s = torch.cat(cw1s_l, dim=0).pin_memory()
        self.cold_host_w2_q = torch.cat(cw2q_l, dim=0).pin_memory()
        self.cold_host_w2_s = torch.cat(cw2s_l, dim=0).pin_memory()
        if keep_vram_ref:
            self.cold_bank_ref = MarlinExpertBank(
                w1_q=self.cold_host_w1_q.to("cuda:0"),
                w1_s=self.cold_host_w1_s.to("cuda:0"),
                w2_q=self.cold_host_w2_q.to("cuda:0"),
                w2_s=self.cold_host_w2_s.to("cuda:0"),
                hidden=hidden, intermediate=intermediate, group_size=group_size,
            )
        else:
            self.cold_bank_ref = None

        # Double-buffered foreign slots on GPU 0 for cold experts
        self.cold_pool = MarlinSharedForeignSlotPool(
            device_id=0, num_slots=num_slots_per_bank,
            hidden=hidden, intermediate=intermediate, group_size=group_size, num_banks=2, native=None,
        )
        self.workspaces = [
            marlin_make_workspace_new(torch.device(f"cuda:{r}"), 4)
            for r in range(2)
        ]
        self.comp_streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(2)]
        self.h2d_stream = torch.cuda.Stream(device="cuda:0", priority=-1)
        self._keepalive_hot = None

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

    def _copy_chunk_to_bank(self, bank_idx: int, chunk_eids: List[int], non_blocking: bool) -> None:
        for slot_i, global_e in enumerate(chunk_eids):
            ce = int(global_e) - self.num_hot
            assert 0 <= ce < self.num_cold, (
                f"Cold expert {global_e} out of bounds [{self.num_hot}, {self.num_hot + self.num_cold})"
            )
            self.cold_pool.w1_q_banks[bank_idx][slot_i].copy_(self.cold_host_w1_q[ce], non_blocking=non_blocking)
            self.cold_pool.w1_s_banks[bank_idx][slot_i].copy_(self.cold_host_w1_s[ce], non_blocking=non_blocking)
            self.cold_pool.w2_q_banks[bank_idx][slot_i].copy_(self.cold_host_w2_q[ce], non_blocking=non_blocking)
            self.cold_pool.w2_s_banks[bank_idx][slot_i].copy_(self.cold_host_w2_s[ce], non_blocking=non_blocking)

    def _prepare_cold_chunks(
        self,
        x_cold0,
        cold_eids,
        w_cold0,
    ) -> List[Tuple[List[int], object, object, object, object]]:
        import torch

        if x_cold0.shape[0] == 0:
            return []

        sort_idx = torch.argsort(cold_eids, stable=True)
        sorted_eids = cold_eids[sort_idx]
        uniq_t, counts_t = torch.unique_consecutive(sorted_eids, return_counts=True)
        uniq_list = [int(x) for x in uniq_t.tolist()]
        counts_list = [int(x) for x in counts_t.tolist()]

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
                torch.tensor(chunk_counts, dtype=torch.int64, device="cuda:0"),
            ).unsqueeze(1).contiguous()
            offset += chunk_total
            prepared_chunks.append((chunk_eids, idx_sub, x_sub, slot_sub, w_sub))
        return prepared_chunks

    def _run_cold_batched(self, x_cold0, prepared_chunks, layer_id: int):
        import torch

        if not prepared_chunks:
            return torch.zeros_like(x_cold0)

        out_total = torch.zeros_like(x_cold0)
        base_bank = self.cold_pool.bank_index(layer_id)

        with torch.cuda.device(0):
            for c_idx, (chunk_eids, idx_sub, x_sub, slot_sub, w_sub) in enumerate(prepared_chunks):
                cur_bank = (base_bank + c_idx) % 2
                self._copy_chunk_to_bank(cur_bank, chunk_eids, non_blocking=False)
                torch.cuda.synchronize(0)
                y_sub = _run_marlin_expert_subset(
                    x_sub,
                    self.cold_pool.w1_q_banks[cur_bank],
                    self.cold_pool.w1_s_banks[cur_bank],
                    self.cold_pool.w2_q_banks[cur_bank],
                    self.cold_pool.w2_s_banks[cur_bank],
                    slot_sub,
                    w_sub,
                    self.workspaces[0],
                    self.num_slots,
                )
                out_total.index_add_(0, idx_sub, y_sub)
                torch.cuda.synchronize(0)
        return out_total

    def forward(
        self,
        x0,
        topk_ids0,
        topk_weights0,
        layer_id: int = 0,
        overlapped: bool = True,
    ):
        """Run 1 hybrid MoE layer: Tier 1 Hot-TP in HBM2 + Tier 2 Cold Pinned-RAM->ForeignSlot."""
        import torch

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

                # Kick off first cold H2D bank transfer concurrently with Tier 1 Hot-TP execution!
                bank0 = self.cold_pool.bank_index(layer_id)
                with torch.cuda.stream(self.h2d_stream):
                    self.h2d_stream.wait_event(prep_ev)
                    self._copy_chunk_to_bank(bank0, prepared_chunks[0][0], non_blocking=True)
                ev0 = torch.cuda.Event()
                ev0.record(self.h2d_stream)

                # Tier 1 Hot-TP runs in parallel with H2D above
                y_hot = self._run_hot_tp2(x_hot, eid_hot, w_hot, sync=False)
                if y_hot.shape[0] > 0:
                    out.index_add_(0, flat_tok[hot_idx], y_hot)

                # Wait for first cold chunk and compute + pipeline any additional cold chunks
                y_cold = self._run_cold_first_and_rest(out_cold_total, prepared_chunks, ev0, prep_ev, layer_id)
                if y_cold.shape[0] > 0:
                    out.index_add_(0, flat_tok[cold_idx], y_cold)
            else:
                y_hot = self._run_hot_tp2(x_hot, eid_hot, w_hot, sync=True)
                if y_hot.shape[0] > 0:
                    out.index_add_(0, flat_tok[hot_idx], y_hot)
                if len(prepared_chunks) > 0:
                    y_cold = self._run_cold_batched(x_cold, prepared_chunks, layer_id=layer_id)
                    if y_cold.shape[0] > 0:
                        out.index_add_(0, flat_tok[cold_idx], y_cold)

        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        self._keepalive_hot = None
        return out

    def _run_cold_first_and_rest(self, out_total, prepared_chunks, ev0, prep_ev, layer_id: int):
        import torch

        base_bank = self.cold_pool.bank_index(layer_id)
        self.comp_streams[0].wait_event(prep_ev)
        self.comp_streams[0].wait_event(ev0)
        bank_done_ev = [None, None]

        with torch.cuda.device(0):
            for c_idx, (_chunk_eids, idx_sub, x_sub, slot_sub, w_sub) in enumerate(prepared_chunks):
                cur_bank = (base_bank + c_idx) % 2
                # Prefetch NEXT chunk onto alternate bank while current chunk computes,
                # guarding bank reuse with bank_done_ev[nxt_bank].
                next_ev = None
                if c_idx + 1 < len(prepared_chunks):
                    nxt_bank = (base_bank + c_idx + 1) % 2
                    nxt_chunk_eids = prepared_chunks[c_idx + 1][0]
                    with torch.cuda.stream(self.h2d_stream):
                        if bank_done_ev[nxt_bank] is not None:
                            self.h2d_stream.wait_event(bank_done_ev[nxt_bank])
                        self._copy_chunk_to_bank(nxt_bank, nxt_chunk_eids, non_blocking=True)
                    next_ev = torch.cuda.Event()
                    next_ev.record(self.h2d_stream)

                with torch.cuda.stream(self.comp_streams[0]):
                    y_sub = _run_marlin_expert_subset(
                        x_sub,
                        self.cold_pool.w1_q_banks[cur_bank],
                        self.cold_pool.w1_s_banks[cur_bank],
                        self.cold_pool.w2_q_banks[cur_bank],
                        self.cold_pool.w2_s_banks[cur_bank],
                        slot_sub,
                        w_sub,
                        self.workspaces[0],
                        self.num_slots,
                    )
                    out_total.index_add_(0, idx_sub, y_sub)
                done_ev = torch.cuda.Event()
                done_ev.record(self.comp_streams[0])
                bank_done_ev[cur_bank] = done_ev
                if next_ev is not None:
                    self.comp_streams[0].wait_event(next_ev)

        self.h2d_stream.synchronize()
        self.comp_streams[0].synchronize()
        return out_total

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
