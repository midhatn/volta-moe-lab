"""Idea 7: 1-CTA Compute-Engine expert_ptr_table patching + LFU cold slot retention.

Extrapolated from tobi/dgx-station-autoresearch:
- ds_patch_expert_tables (replaces Copy-Engine table swaps that stalled +0.50-0.70ms/step)
- LFU aging + shadow cold backing so evicted experts stay valid without re-packing
- ExpertHotSwap.tla safety invariants checked explicitly on every state transition
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .native_lib import Sm70ExpertPtrEntryC, Sm70PtrPatchOpC, VoltaPhase2Native


@dataclass
class ExpertSlotMeta:
    expert_id: int
    location: str  # "hbm_resident", "hbm_cache_slot", "host_cold"
    slot_id: int  # HBM slot if resident/cache_slot, else host cold slot
    generation: int
    lfu_score: float = 0.0
    last_step: int = 0
    in_flight_dma: bool = False


class ExpertHotSwapInvariants:
    """Formal state checker mirroring ExpertHotSwap.tla safety properties."""

    @staticmethod
    def verify(
        num_experts: int,
        hbm_slots: int,
        slot_owner: Sequence[int],
        slot_dma_writing: Sequence[bool],
        ptr_loc: Sequence[str],
        ptr_slot: Sequence[int],
        hbm_mask: Sequence[bool],
        host_backing: Sequence[int],
    ) -> None:
        assert len(slot_owner) == hbm_slots
        assert len(slot_dma_writing) == hbm_slots
        assert len(ptr_loc) == num_experts
        assert len(ptr_slot) == num_experts
        assert len(hbm_mask) == num_experts
        assert len(host_backing) == num_experts

        # 1. EveryExpertAlwaysValidPtr: compute NEVER points to a slot actively overwritten by DMA.
        for e in range(num_experts):
            loc = ptr_loc[e]
            assert loc in ("hbm", "host"), f"Invalid ptr_loc[{e}]={loc}"
            assert hbm_mask[e] == (loc == "hbm"), (
                f"HbmMaskMatchesTable violated for expert {e}: mask={hbm_mask[e]}, loc={loc}"
            )
            if loc == "hbm":
                s = ptr_slot[e]
                assert 0 <= s < hbm_slots, f"Expert {e} out-of-range HBM slot {s}"
                assert slot_owner[s] == e, f"HBM slot {s} owner={slot_owner[s]} != {e}"
                assert not slot_dma_writing[s], (
                    f"Data race: compute pointer for expert {e} points into HBM slot {s} mid-DMA!"
                )
            else:
                assert host_backing[e] >= 0, (
                    f"EvictedExpertAlwaysBacked violated: expert {e} points to host without backing!"
                )

        # 2. Unique HBM slot ownership across clean slots
        seen = set()
        for s, owner in enumerate(slot_owner):
            if owner >= 0:
                assert owner not in seen or slot_dma_writing[s], (
                    f"Duplicate owner {owner} across HBM slots"
                )
                seen.add(owner)


@dataclass
class PendingSwapOp:
    cold_expert: int
    evicted_expert: int
    hbm_slot: int
    event: object  # torch.cuda.Event or None in CPU mode
    op: Sm70PtrPatchOpC


class LfuColdSlotCache:
    """LFU-aged dynamic cold-expert HBM staging cache with TLA+-checked 2-phase commits.

    Unlike FIFO/stateless cold staging (where every decode/prefill step re-copies the same
    high-frequency Zipf misses over PCIe), retaining cold misses in persistent GPU cache
    slots using exponential LFU aging drops steady-state PCIe traffic sharply.
    """

    def __init__(
        self,
        num_experts: int,
        resident_hot_ids: Sequence[int],
        num_cache_slots: int,
        decay: float = 0.875,
        promote_min_hits: float = 1.5,
    ) -> None:
        self.num_experts = num_experts
        self.resident_hot_set = set(int(e) for e in resident_hot_ids)
        self.num_cache_slots = max(0, int(num_cache_slots))
        self.decay = decay
        self.promote_min_hits = promote_min_hits
        self.step = 0

        self.lfu_hits: List[float] = [0.0] * num_experts
        self.last_seen: List[int] = [0] * num_experts

        # Host immutable shadow slot (-1 for hot experts until lazily backed, >=0 for initially cold)
        self.host_backing: List[int] = [-1] * num_experts
        next_cold = 0
        for e in range(num_experts):
            if e not in self.resident_hot_set:
                self.host_backing[e] = next_cold
                next_cold += 1

        # Swappable HBM cache slots track cold experts temporarily promoted to HBM
        self.cache_slot_owner: List[int] = [-1] * self.num_cache_slots
        self.cache_slot_dma: List[bool] = [False] * self.num_cache_slots
        self.expert_to_cache_slot: Dict[int, int] = {}
        self.generation: List[int] = [0] * num_experts

        self.total_cold_requests = 0
        self.cache_hits = 0
        self.dma_copies_issued = 0
        self.patches_committed = 0

    def step_decay(self) -> None:
        self.step += 1
        d = self.decay
        for e in range(self.num_experts):
            if e not in self.resident_hot_set:
                self.lfu_hits[e] *= d

    def observe_cold_batch(self, cold_expert_ids: Sequence[int]) -> Tuple[List[int], List[int]]:
        """Record accesses for cold experts routed in this step.

        Returns `(hits_already_in_cache_slot, misses_needing_staging)`.
        """
        hits: List[int] = []
        misses: List[int] = []
        seen_misses = set()
        for raw_e in cold_expert_ids:
            e = int(raw_e)
            if e in self.resident_hot_set:
                continue
            self.total_cold_requests += 1
            self.lfu_hits[e] += 1.0
            self.last_seen[e] = self.step
            slot = self.expert_to_cache_slot.get(e)
            if slot is not None and not self.cache_slot_dma[slot]:
                self.cache_hits += 1
                hits.append(e)
            elif e not in seen_misses:
                seen_misses.add(e)
                misses.append(e)
        return hits, misses

    def _select_victim_cache_slot(self, protected: set[int]) -> Optional[int]:
        if self.num_cache_slots == 0:
            return None
        for s in range(self.num_cache_slots):
            if not self.cache_slot_dma[s] and self.cache_slot_owner[s] < 0:
                return s
        best_slot: Optional[int] = None
        best_score = float("inf")
        for s in range(self.num_cache_slots):
            if self.cache_slot_dma[s]:
                continue
            owner = self.cache_slot_owner[s]
            if owner in protected:
                continue
            score = self.lfu_hits[owner] + 1e-6 * self.last_seen[owner]
            if score < best_score:
                best_score = score
                best_slot = s
        return best_slot

    def begin_promote(
        self,
        cold_expert: int,
        protected: Optional[set[int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """Phase 1 of swap: choose victim slot, clear old compute pointer BEFORE DMA starts.

        Returns `(cache_slot, evicted_expert_or_minus_1)` or None if no clean slot exists.
        """
        if cold_expert in self.resident_hot_set or cold_expert in self.expert_to_cache_slot:
            return None
        if self.lfu_hits[cold_expert] < self.promote_min_hits and -1 not in self.cache_slot_owner:
            return None
        slot = self._select_victim_cache_slot(protected or set())
        if slot is None:
            return None

        evicted = self.cache_slot_owner[slot]
        if evicted >= 0:
            # Must patch evicted -> host BEFORE DMA overwrites slot!
            assert self.host_backing[evicted] >= 0
            del self.expert_to_cache_slot[evicted]
            self.generation[evicted] += 1
        self.cache_slot_owner[slot] = cold_expert
        self.cache_slot_dma[slot] = True
        self.dma_copies_issued += 1
        return slot, evicted

    def finish_promote(self, cold_expert: int, cache_slot: int) -> None:
        """Phase 2 of swap (after DMA event completion): expose slot to compute pointer table."""
        assert self.cache_slot_owner[cache_slot] == cold_expert
        self.cache_slot_dma[cache_slot] = False
        self.expert_to_cache_slot[cold_expert] = cache_slot
        self.generation[cold_expert] += 1
        self.patches_committed += 1

    def check_invariants(self) -> None:
        """Assert ExpertHotSwap.tla invariants across the cache subset."""
        for s, owner in enumerate(self.cache_slot_owner):
            if self.cache_slot_dma[s]:
                assert owner not in self.expert_to_cache_slot, (
                    f"DMA slot {s} exposed prematurely in expert_to_cache_slot"
                )
        for e, s in self.expert_to_cache_slot.items():
            assert 0 <= s < self.num_cache_slots
            assert self.cache_slot_owner[s] == e
            assert not self.cache_slot_dma[s]
            assert self.host_backing[e] >= 0

    @property
    def hit_rate(self) -> float:
        return self.cache_hits / max(self.total_cold_requests, 1)


class Sm70ExpertPtrTable:
    """Device-side expert pointer table & residency mask patched on compute stream."""

    def __init__(
        self,
        num_experts: int,
        device: str = "cuda:0",
        native: Optional[VoltaPhase2Native] = None,
    ) -> None:
        import torch

        self.num_experts = num_experts
        self.device = torch.device(device)
        self.mask_words = max(1, (num_experts + 63) // 64)
        self.entry_bytes = 64  # sizeof(Sm70ExpertPtrEntry)
        self.table = torch.zeros(
            (num_experts * (self.entry_bytes // 8),),
            dtype=torch.int64,
            device=self.device,
        )
        self.hbm_mask = torch.zeros((self.mask_words,), dtype=torch.int64, device=self.device)
        self.native = native if native is not None else VoltaPhase2Native.try_load()

    def apply_patches(self, ops: Sequence[Sm70PtrPatchOpC], stream: object = None) -> int:
        if not ops:
            return 0
        if self.native is not None:
            self.native.patch_expert_ptr_table(
                table_ptr=self.table.data_ptr(),
                mask_ptr=self.hbm_mask.data_ptr(),
                num_experts=self.num_experts,
                mask_words=self.mask_words,
                ops=list(ops),
                stream=stream,
            )
            return len(ops)

        # Pure-PyTorch fallback when libvolta_phase2.so is not yet compiled
        tbl = self.table.view(-1, 8)
        mask_host = [int(x) for x in self.hbm_mask.cpu().tolist()]
        for op in ops:
            e = int(op.expert_id)
            tbl[e, 0] = int(op.w1_ptr)
            tbl[e, 1] = int(op.w1_scale_ptr)
            tbl[e, 2] = int(op.w2_ptr)
            tbl[e, 3] = int(op.w2_scale_ptr)
            tbl[e, 4] = int(op.w1_zp_ptr)
            tbl[e, 5] = int(op.w2_zp_ptr)
            packed_meta = (int(op.new_is_hbm) & 0xFFFFFFFF) | ((int(op.slot_id) & 0xFFFFFFFF) << 32)
            tbl[e, 6] = packed_meta
            tbl[e, 7] = int(op.generation)
            w = e >> 6
            bit = 1 << (e & 63)
            if op.new_is_hbm:
                mask_host[w] |= bit
            else:
                mask_host[w] &= ~bit
        self.hbm_mask.copy_(
            self.hbm_mask.new_tensor(mask_host), non_blocking=False
        )
        return len(ops)


@dataclass
class HybridOffloadV2Runner:
    """High-level Idea-7 runner combining LfuColdSlotCache + Sm70ExpertPtrTable."""

    cache: LfuColdSlotCache
    ptr_table: Optional[Sm70ExpertPtrTable] = None
    in_flight: List[Tuple[int, int, int, int]] = field(default_factory=list)  # (cold_e, slot, gen, step_done)

    def simulate_step(self, routed_cold: Sequence[int], max_swaps: int = 8) -> dict[str, int | float]:
        self.cache.step_decay()
        # Drain ready async swaps (modelled with 1-step DMA latency in dry simulation)
        remaining = []
        for cold_e, slot, _gen, ready_step in self.in_flight:
            if self.cache.step >= ready_step:
                self.cache.finish_promote(cold_e, slot)
            else:
                remaining.append((cold_e, slot, _gen, ready_step))
        self.in_flight = remaining

        hits, misses = self.cache.observe_cold_batch(routed_cold)
        protected = set(int(e) for e in routed_cold)
        started = 0
        for m in misses:
            if started >= max_swaps:
                break
            res = self.cache.begin_promote(m, protected=protected)
            if res is None:
                continue
            slot, _evicted = res
            self.in_flight.append((m, slot, self.cache.generation[m], self.cache.step + 1))
            started += 1

        self.cache.check_invariants()
        return {
            "hits": len(hits),
            "misses": len(misses),
            "swaps_started": started,
            "cumulative_hit_rate": self.cache.hit_rate,
        }
