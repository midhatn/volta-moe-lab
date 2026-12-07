#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for disjoint peer-NVLink multi-GPU expert caching and
physical-block layer splitting for looped / weight-tied models.

Zero GPU or third-party packages required; runs cleanly under both
``python -B -W error -m unittest -v`` and ``pytest``.
"""

from __future__ import annotations

import bisect
import math
import random
import re
import sys
import unittest
from pathlib import Path
from typing import List, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from volta_moe_lab.disjoint_peer_cache import (
    DEFAULT_NVLINK6_UNIDIR_GBPS,
    DEFAULT_PCIE_GEN3_X8_GBPS,
    DEFAULT_PCIE_GEN3_X16_GBPS,
    PROFILE_NVLINK6_MEASURED_X8,
    PROFILE_NVLINK6_PCIE_GEN3_X8,
    PROFILE_NVLINK6_PCIE_GEN3_X16,
    DisjointPeerExpertCache,
    InterconnectProfile,
    PhysicalBlockSpec,
    compare_cache_policies,
    plan_physical_block_split,
    recommend_replicate_top_k,
)

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024


def _zipf_probs(num_experts: int, alpha: float) -> List[float]:
    weights = [(i + 1) ** (-alpha) for i in range(num_experts)]
    total = sum(weights)
    return [w / total for w in weights]


def _sample_trace(
    *,
    num_steps: int,
    num_gpus: int,
    num_experts: int,
    top_k: int,
    probs: List[float],
    correlated: bool = False,
    seed: int = 123,
) -> List[List[List[int]]]:
    rng = random.Random(seed)
    cdf: List[float] = []
    acc = 0.0
    for p in probs:
        acc += p
        cdf.append(acc)
    cdf[-1] = 1.0

    def _draw_unique() -> List[int]:
        picked = set()
        while len(picked) < top_k:
            idx = bisect.bisect_left(cdf, rng.random())
            picked.add(min(idx, num_experts - 1))
        return sorted(picked)

    trace: List[List[List[int]]] = []
    for _ in range(num_steps):
        if correlated:
            shared = _draw_unique()
            trace.append([list(shared) for _ in range(num_gpus)])
        else:
            trace.append([_draw_unique() for _ in range(num_gpus)])
    return trace


class TestInterconnectProfile(unittest.TestCase):
    def test_transfer_time_and_ratios(self) -> None:
        self.assertAlmostEqual(
            PROFILE_NVLINK6_PCIE_GEN3_X8.bandwidth_ratio, 150.0 / 6.5, places=9
        )
        self.assertAlmostEqual(
            PROFILE_NVLINK6_PCIE_GEN3_X16.bandwidth_ratio, 150.0 / 12.5, places=9
        )
        # 15 MB = 15,000,000 B at 150 GB/s = 100.0 us
        self.assertAlmostEqual(
            PROFILE_NVLINK6_PCIE_GEN3_X8.transfer_time_us(15_000_000, "peer_nvlink"),
            100.0,
            places=9,
        )
        # 6.5 MB at 6.5 GB/s = 1000.0 us
        self.assertAlmostEqual(
            PROFILE_NVLINK6_PCIE_GEN3_X8.transfer_time_us(6_500_000, "host_pcie"),
            1000.0,
            places=9,
        )
        self.assertEqual(
            PROFILE_NVLINK6_PCIE_GEN3_X8.transfer_time_us(18 * MIB, "local"), 0.0
        )
        self.assertEqual(
            PROFILE_NVLINK6_PCIE_GEN3_X8.transfer_time_us(0, "host_pcie"), 0.0
        )

        # Fixed per-transfer latency adds cleanly
        prof = InterconnectProfile("lat", 100.0, 10.0, nvlink_latency_us=2.5, pcie_latency_us=12.0)
        self.assertAlmostEqual(prof.transfer_time_us(1_000_000, "peer_nvlink"), 12.5, places=9)
        self.assertAlmostEqual(prof.transfer_time_us(1_000_000, "host_pcie"), 112.0, places=9)

        # Replication break-even ratio G * (bw_nv / bw_pcie) - (G - 1)
        self.assertAlmostEqual(
            PROFILE_NVLINK6_PCIE_GEN3_X8.replication_breakeven_ratio(2),
            2.0 * (150.0 / 6.5) - 1.0,
            places=9,
        )
        self.assertAlmostEqual(
            PROFILE_NVLINK6_PCIE_GEN3_X16.replication_breakeven_ratio(2), 23.0, places=9
        )
        self.assertGreater(
            PROFILE_NVLINK6_MEASURED_X8.replication_breakeven_ratio(4),
            PROFILE_NVLINK6_MEASURED_X8.replication_breakeven_ratio(2),
        )

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            InterconnectProfile("bad", nvlink_unidir_gbps=0.0, pcie_h2d_gbps=6.5)
        with self.assertRaises(ValueError):
            InterconnectProfile("bad", nvlink_unidir_gbps=float("nan"), pcie_h2d_gbps=6.5)
        with self.assertRaises(ValueError):
            InterconnectProfile("bad", nvlink_unidir_gbps=150.0, pcie_latency_us=-1.0)
        with self.assertRaises(ValueError):
            PROFILE_NVLINK6_PCIE_GEN3_X8.transfer_time_us(100, "unknown")
        with self.assertRaises(ValueError):
            PROFILE_NVLINK6_PCIE_GEN3_X8.transfer_time_us(-1, "local")
        with self.assertRaises(ValueError):
            PROFILE_NVLINK6_PCIE_GEN3_X8.replication_breakeven_ratio(1)
        with self.assertRaises(ValueError):
            PROFILE_NVLINK6_PCIE_GEN3_X8.replication_breakeven_ratio(9)


class TestDisjointPeerExpertCache(unittest.TestCase):
    def test_strict_disjointness_doubles_unique_capacity(self) -> None:
        exp_b = 17 * MIB
        cache = DisjointPeerExpertCache(
            num_gpus=2,
            slots_per_gpu=4,
            num_experts=16,
            expert_bytes=exp_b,
            replicate_top_k=0,
        )
        cache.begin_step()
        # GPU 0 loads experts 0..3 -> 4 host misses
        for e in range(4):
            dec = cache.access(0, e)
            self.assertEqual(dec.location, "host_pcie")
            self.assertIsNone(dec.source_gpu)
            self.assertTrue(dec.cached_after)
            self.assertEqual(dec.slot_index, e)
            self.assertEqual(dec.transfer_bytes, exp_b)

        # GPU 1 reads experts 0..3 -> 4 peer_nvlink hits, zero duplication!
        for e in range(4):
            self.assertEqual(cache.peer_holds(e, exclude_gpu=1), (0,))
            dec = cache.access(1, e)
            self.assertEqual(dec.location, "peer_nvlink")
            self.assertEqual(dec.source_gpu, 0)
            self.assertFalse(dec.cached_after)
            self.assertFalse(dec.replicated_copy)
            self.assertEqual(cache.holders(e), frozenset({0}))

        # GPU 1 still has all 4 slots free for experts 4..7 -> 8 unique cached!
        for e in range(4, 8):
            dec = cache.access(1, e)
            self.assertEqual(dec.location, "host_pcie")
            self.assertTrue(dec.cached_after)

        self.assertEqual(cache.unique_cached_experts(), 8)
        self.assertEqual(cache.duplicate_slot_count(), 0)
        self.assertEqual(cache.total_used_slots(), 8)
        self.assertEqual(cache.total_capacity(), 8)
        cache.verify_invariants()

        # Cross-GPU local and peer verification
        d_loc = cache.access(0, 2)
        self.assertEqual((d_loc.location, d_loc.source_gpu, d_loc.transfer_bytes), ("local", 0, 0))
        d_peer = cache.access(0, 6)
        self.assertEqual((d_peer.location, d_peer.source_gpu, d_peer.transfer_bytes), ("peer_nvlink", 1, exp_b))

        st = cache.stats()
        self.assertEqual(st.total_accesses, 14)
        self.assertEqual(st.local_hits, 1)
        self.assertEqual(st.peer_nvlink_hits, 5)
        self.assertEqual(st.host_pcie_misses, 8)
        self.assertEqual(st.nvlink_bytes, 5 * exp_b)
        self.assertEqual(st.pcie_bytes, 8 * exp_b)
        self.assertEqual(sum(st.per_gpu_nvlink_rx_bytes), st.nvlink_bytes)
        self.assertEqual(sum(st.per_gpu_nvlink_tx_bytes), st.nvlink_bytes)
        self.assertEqual(st.per_gpu_nvlink_tx_bytes, (4 * exp_b, 1 * exp_b))
        self.assertEqual(st.per_gpu_nvlink_rx_bytes, (1 * exp_b, 4 * exp_b))
        cache.verify_invariants()

    def test_capacity_conservation_and_invariants_multi_gpu_fuzz(self) -> None:
        rng = random.Random(99)
        for num_gpus, caps, rk, pol, admit in [
            (2, 6, 0, "lfu", "lfu_gate"),
            (2, 6, 2, "lfu", "lfu_gate"),
            (4, (4, 8, 2, 6), 1, "lfu", "always"),
            (8, 3, 0, "lru", "always"),
            (3, (5, 0, 4), 0, "lfu", "lfu_gate"),
        ]:
            cache = DisjointPeerExpertCache(
                num_gpus=num_gpus,
                slots_per_gpu=caps,
                num_experts=32,
                expert_bytes=1024,
                replicate_top_k=rk,
                eviction_policy=pol,
                admit_policy=admit,
            )
            for s in range(60):
                reqs = [rng.sample(range(32), k=4) for _ in range(num_gpus)]
                cache.access_step(reqs, coalesce_same_step=(s % 2 == 0))
                cache.verify_invariants()
                self.assertLessEqual(cache.total_used_slots(), cache.total_capacity())
                self.assertEqual(
                    cache.unique_cached_experts() + cache.duplicate_slot_count(),
                    cache.total_used_slots(),
                )
            st = cache.stats()
            self.assertEqual(
                st.local_hits + st.peer_nvlink_hits + st.host_pcie_misses,
                st.total_accesses,
            )
            self.assertEqual(
                st.evictions_duplicate + st.evictions_unique,
                st.evictions_total,
            )
            self.assertEqual(sum(st.per_gpu_nvlink_rx_bytes), st.nvlink_bytes)
            self.assertEqual(sum(st.per_gpu_nvlink_tx_bytes), st.nvlink_bytes)
            self.assertEqual(sum(st.per_gpu_pcie_bytes), st.pcie_bytes)

    def test_eviction_prefers_duplicate_strictly_before_unique(self) -> None:
        cache = DisjointPeerExpertCache(
            num_gpus=2,
            slots_per_gpu=2,
            num_experts=8,
            expert_bytes=4096,
            replicate_top_k=0,
            eviction_policy="lfu",
            admit_policy="lfu_gate",
        )
        # Seed GPU 0 with unique expert 0 (low score 1.0) and duplicated expert 1 (HIGH score 100.0!).
        cache.seed_resident(0, [0], initial_score=1.0)
        cache.seed_resident(1, [1, 2], initial_score=100.0)
        cache.seed_resident(0, [1], initial_score=100.0, allow_duplicates=True)
        self.assertEqual(cache.duplicate_slot_count(), 1)
        cache.verify_invariants(check_disjoint=False)

        # New cold expert 3 has score 1.0 (<< 100.0), yet GPU 0 MUST evict stale duplicate 1
        # so zero cluster-wide coverage is lost!
        dec = cache.access(0, 3)
        self.assertEqual(dec.location, "host_pcie")
        self.assertTrue(dec.cached_after)
        self.assertEqual(dec.evicted_expert, 1)
        self.assertTrue(dec.evicted_was_duplicate)
        self.assertEqual(cache.unique_cached_experts(), 4)
        self.assertEqual(cache.duplicate_slot_count(), 0)
        self.assertEqual(cache.holders(1), frozenset({1}))
        self.assertEqual(cache.holders(0), frozenset({0}))
        self.assertEqual(cache.stats().evictions_duplicate, 1)
        self.assertEqual(cache.stats().evictions_unique, 0)

    def test_hybrid_replication_and_demoted_stale_duplicate_eviction(self) -> None:
        cache = DisjointPeerExpertCache(
            num_gpus=2,
            slots_per_gpu=3,
            num_experts=12,
            expert_bytes=2048,
            replicate_top_k=1,
            eviction_policy="lfu",
            decay=0.5,
            admit_policy="lfu_gate",
        )
        # Make expert 0 decisively hottest (top-1).
        cache.begin_step()
        for _ in range(5):
            cache.access(0, 0)
        cache.begin_step()
        self.assertEqual(cache.active_replicated_set(), frozenset({0}))

        # Fill GPU 1 with experts 1, 2, 3.
        for e in (1, 2, 3):
            cache.access(1, e)

        # GPU 1 accesses ultra-hot expert 0 -> peer_nvlink hit AND replicates onto GPU 1!
        d_rep = cache.access(1, 0)
        self.assertEqual(d_rep.location, "peer_nvlink")
        self.assertEqual(d_rep.source_gpu, 0)
        self.assertTrue(d_rep.replicated_copy)
        self.assertTrue(d_rep.cached_after)
        self.assertEqual(cache.holders(0), frozenset({0, 1}))
        self.assertEqual(cache.stats().replications_performed, 1)

        # Next access on GPU 1 is a free local hit!
        d_loc = cache.access(1, 0)
        self.assertEqual((d_loc.location, d_loc.transfer_bytes), ("local", 0))

        # Domain shift: decay old scores and make expert 5 the new top-1.
        for _ in range(8):
            cache.begin_step()
        for _ in range(10):
            cache.access(0, 5)
        cache.begin_step()
        self.assertEqual(cache.active_replicated_set(), frozenset({5}))

        # Expert 0 is now a STALE duplicate on {0, 1}; GPU 1 missing expert 7 must evict 0 first!
        cache.verify_invariants()
        d_shift = cache.access(1, 7)
        self.assertEqual(d_shift.evicted_expert, 0)
        self.assertTrue(d_shift.evicted_was_duplicate)
        self.assertEqual(cache.holders(0), frozenset({0}))
        cache.verify_invariants()

    def test_deterministic_tie_free_eviction(self) -> None:
        def _run() -> Tuple[List[int], Tuple[int, ...]]:
            c = DisjointPeerExpertCache(
                num_gpus=2,
                slots_per_gpu=3,
                num_experts=10,
                expert_bytes=1024,
                replicate_top_k=0,
                eviction_policy="lfu",
                decay=1.0,
                admit_policy="always",
            )
            # Equal scores & equal last_seen; newly inserted experts have newer last_seen,
            # so [5, 2, 8] must be evicted strictly in ascending expert_id order: 2, 5, 8.
            c.seed_resident(0, [5, 2, 8], initial_score=1.0)
            c._last_seen[5] = c._last_seen[2] = c._last_seen[8] = 1
            evicted = []
            for e in (9, 7, 6):
                evicted.append(c.access(0, e).evicted_expert)
            return evicted, c.gpu_slot_table(0)

        ev1, tbl1 = _run()
        ev2, tbl2 = _run()
        # Tie-break strictly by lowest expert_id: 2 < 5 < 8
        self.assertEqual(ev1, [2, 5, 8])
        self.assertEqual((ev1, tbl1), (ev2, tbl2))

    def test_correlated_step_coalesced_vs_snapshot(self) -> None:
        # Coalesced: identical batch across 2 GPUs fetches each cold expert over PCIe ONCE.
        c_coal = DisjointPeerExpertCache(
            num_gpus=2, slots_per_gpu=4, num_experts=16, expert_bytes=1000
        )
        c_coal.access_step([[1, 2], [1, 2]], coalesce_same_step=True, balance_gpu_order=True)
        st_c = c_coal.stats()
        self.assertEqual(st_c.host_pcie_misses, 2)
        self.assertEqual(st_c.peer_nvlink_hits, 2)
        self.assertEqual(st_c.local_hits, 0)
        c_coal.verify_invariants()

        # Next step flips starting GPU -> balances PCIe load 50/50 across GPU 0 and GPU 1!
        c_coal.access_step([[3, 4], [3, 4]], coalesce_same_step=True, balance_gpu_order=True)
        self.assertEqual(c_coal.stats().per_gpu_pcie_misses, (2, 2))
        self.assertEqual(c_coal.unique_cached_experts(), 4)

        # Snapshot (coalesce_same_step=False): both GPUs miss on uncached step 1,
        # yet strict disjointness is preserved on deferred admission!
        c_snap = DisjointPeerExpertCache(
            num_gpus=2, slots_per_gpu=4, num_experts=16, expert_bytes=1000
        )
        c_snap.access_step([[1, 2], [1, 2]], coalesce_same_step=False)
        st_s = c_snap.stats()
        self.assertEqual(st_s.host_pcie_misses, 4)
        self.assertEqual(st_s.peer_nvlink_hits, 0)
        self.assertEqual(c_snap.unique_cached_experts(), 2)
        self.assertEqual(c_snap.duplicate_slot_count(), 0)
        c_snap.verify_invariants()

        # Step 2 now hits 2 local + 2 peer_nvlink with 0 PCIe misses!
        c_snap.reset_stats()
        c_snap.access_step([[1, 2], [1, 2]], coalesce_same_step=False)
        st_s2 = c_snap.stats()
        self.assertEqual((st_s2.local_hits, st_s2.peer_nvlink_hits, st_s2.host_pcie_misses), (2, 2, 0))

    def test_partial_adjacency_and_balanced_peer_tx_selection(self) -> None:
        # 4-GPU ring: 0-1-2-3-0 (0 is NOT directly connected to 2)
        ring = {0: [1, 3], 1: [0, 2], 2: [1, 3], 3: [2, 0]}
        cache = DisjointPeerExpertCache(
            num_gpus=4,
            slots_per_gpu=2,
            num_experts=10,
            expert_bytes=512,
            replicate_top_k=1,
            adjacency=ring,
        )
        cache.seed_resident(2, [4])
        self.assertEqual(cache.peer_holds(4, exclude_gpu=0, direct_only=True), ())
        self.assertEqual(cache.peer_holds(4, exclude_gpu=0, direct_only=False), (2,))
        d_miss = cache.access(0, 4)
        self.assertEqual(d_miss.location, "host_pcie")

        # Seed expert 5 on both direct neighbors 1 and 3 of GPU 0 -> alternates TX load!
        cache.seed_resident(1, [5])
        cache.seed_resident(3, [5])
        d1 = cache.access(0, 5, allow_admission=False)
        d2 = cache.access(0, 5, allow_admission=False)
        self.assertEqual((d1.location, d2.location), ("peer_nvlink", "peer_nvlink"))
        self.assertEqual({d1.source_gpu, d2.source_gpu}, {1, 3})
        self.assertEqual(cache.stats().per_gpu_nvlink_tx_bytes[1], 512)
        self.assertEqual(cache.stats().per_gpu_nvlink_tx_bytes[3], 512)

    def test_recommend_replicate_top_k_and_policy_comparison(self) -> None:
        # Mild Zipf (alpha=0.62, matching 384-expert flat-ish profile): pure disjoint optimal (h=0)
        mild = _zipf_probs(384, 0.62)
        h_mild, _ = recommend_replicate_top_k(
            mild, slots_per_gpu=19, num_gpus=2, interconnect=PROFILE_NVLINK6_PCIE_GEN3_X8
        )
        self.assertEqual(h_mild, 0)

        # Extreme single-expert hotspot (98.4% on expert 0): h=1 avoids NVLink thrash!
        hotspot = [24000.0] + [1.0] * 383
        h_hot, cost_hot = recommend_replicate_top_k(
            hotspot, slots_per_gpu=19, num_gpus=2, interconnect=PROFILE_NVLINK6_PCIE_GEN3_X8
        )
        self.assertEqual(h_hot, 1)
        # Verify h=1 strictly beats pure disjoint h=0 on hotspot
        p_tot = sum(hotspot)
        p0 = hotspot[0] / p_tot
        p_tail = 37.0 / p_tot
        cost_dis0 = (
            0.5 * (p0 + p_tail) * PROFILE_NVLINK6_PCIE_GEN3_X8.transfer_time_us(1, "peer_nvlink")
            + (1.0 - p0 - p_tail) * PROFILE_NVLINK6_PCIE_GEN3_X8.transfer_time_us(1, "host_pcie")
        )
        self.assertLess(cost_hot, cost_dis0)

        # Dynamic comparison on skewed Zipf trace proves clear net win on both x8 and x16
        probs = _zipf_probs(128, 1.15)
        trace = _sample_trace(
            num_steps=140, num_gpus=2, num_experts=128, top_k=4, probs=probs, seed=7
        )
        rep = compare_cache_policies(
            trace,
            num_experts=128,
            slots_per_gpu=24,
            expert_bytes=16 * MIB,
            replicate_top_k=0,
            warmup_steps=30,
        )
        self.assertTrue(rep.invariants_ok)
        self.assertGreater(rep.unique_experts_coordinated, rep.unique_experts_baseline)
        self.assertGreater(rep.pcie_bytes_saved, 0)
        self.assertGreater(rep.speedup_pcie_x8, 1.15)
        self.assertGreater(rep.speedup_pcie_x16, 1.10)
        sd = rep.coordinated.summary_dict()
        self.assertAlmostEqual(
            sd["time_us_nv6_pcie_x8"],
            rep.coordinated.estimated_time_us(
                nvlink_unidir_gbps=DEFAULT_NVLINK6_UNIDIR_GBPS,
                pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X8_GBPS,
            ),
            places=2,
        )
        self.assertLess(sd["time_us_nv6_pcie_x16"], sd["time_us_nv6_pcie_x8"])

        # Non-coalesced comparison also beats independent baseline
        rep_nc = compare_cache_policies(
            trace,
            num_experts=128,
            slots_per_gpu=24,
            expert_bytes=16 * MIB,
            replicate_top_k=2,
            warmup_steps=30,
            coalesce_same_step=False,
        )
        self.assertGreater(rep_nc.speedup_pcie_x8, 1.15)

        # On single-expert (top_k=1) hotspot correlated traffic, hybrid h=1 beats pure disjoint!
        hot_trace = _sample_trace(
            num_steps=120,
            num_gpus=2,
            num_experts=64,
            top_k=1,
            probs=[500.0 / 563.0] + [1.0 / 563.0] * 63,
            correlated=True,
            seed=11,
        )
        r_dis = compare_cache_policies(
            hot_trace, num_experts=64, slots_per_gpu=8, expert_bytes=16 * MIB,
            replicate_top_k=0, warmup_steps=20,
        )
        r_hyb = compare_cache_policies(
            hot_trace, num_experts=64, slots_per_gpu=8, expert_bytes=16 * MIB,
            replicate_top_k=1, warmup_steps=20,
        )
        self.assertGreater(r_hyb.coordinated.local_hits, r_dis.coordinated.local_hits)
        self.assertLess(r_hyb.coordinated.total_time_us, r_dis.coordinated.total_time_us)

    def test_reset_stats_preserves_cache_and_validation_errors(self) -> None:
        c = DisjointPeerExpertCache(num_gpus=2, slots_per_gpu=2, num_experts=4, expert_bytes=64)
        c.access(0, 1)
        c.reset_stats()
        self.assertEqual(c.stats().total_accesses, 0)
        self.assertEqual(c.holders(1), frozenset({0}))
        self.assertEqual(c.access(0, 1).location, "local")

        with self.assertRaises(ValueError):
            DisjointPeerExpertCache(num_gpus=1, slots_per_gpu=2, num_experts=4, expert_bytes=64)
        with self.assertRaises(ValueError):
            DisjointPeerExpertCache(num_gpus=9, slots_per_gpu=2, num_experts=4, expert_bytes=64)
        with self.assertRaises(ValueError):
            DisjointPeerExpertCache(num_gpus=2, slots_per_gpu=(2,), num_experts=4, expert_bytes=64)
        with self.assertRaises(ValueError):
            DisjointPeerExpertCache(
                num_gpus=2, slots_per_gpu=2, num_experts=4, expert_bytes=64, replicate_top_k=3
            )
        with self.assertRaises(ValueError):
            DisjointPeerExpertCache(
                num_gpus=2, slots_per_gpu=2, num_experts=4, expert_bytes=64, decay=0.0
            )
        with self.assertRaises(ValueError):
            c.seed_resident(1, [1])  # duplicate rejected in strict disjoint mode


class TestPlanPhysicalBlockSplit(unittest.TestCase):
    def test_looped_weight_tied_model_avoids_naive_oom_and_duplication(self) -> None:
        # 8 prelude + 16 tied core (executed T=3 times = 48 logical) + 8 coda = 64 logical layers
        w_blk = 400 * MIB
        kv_exec = 32 * MIB
        prelude = [PhysicalBlockSpec(f"pre_{i}", w_blk, kv_exec) for i in range(8)]
        core = [PhysicalBlockSpec(f"core_{i}", w_blk, kv_exec) for i in range(16)]
        coda = [PhysicalBlockSpec(f"coda_{i}", w_blk, kv_exec) for i in range(8)]
        blocks = prelude + core + coda
        exec_order = (
            [b.block_id for b in prelude]
            + [b.block_id for b in core] * 3
            + [b.block_id for b in coda]
        )
        self.assertEqual(len(blocks), 32)
        self.assertEqual(len(exec_order), 64)

        # Total physical weights = 32 * 400 MiB = 12,800 MiB; total KV = 64 * 32 MiB = 2,048 MiB.
        # Reserved embed (1,200 MiB on GPU 0) + lm_head (1,200 MiB on GPU 1) = 2,400 MiB.
        # Per-GPU optimal = 1,200 + 6,400 + 1,024 = 8,624 MiB -> fits easily inside 10,240 MiB!
        # Naive logical split (32/32) touches ALL 16 core blocks on BOTH GPUs -> 11,824 MiB -> OOM!
        budgets = [10 * GIB, 10 * GIB]
        reserved = [1200 * MIB, 1200 * MIB]
        plan = plan_physical_block_split(
            blocks,
            budgets,
            execution_order=exec_order,
            reserved_bytes_per_gpu=reserved,
            contiguous=True,
            strict=True,
        )

        self.assertTrue(plan.fits)
        self.assertEqual(plan.overflow_gpus, ())
        self.assertEqual(plan.unique_block_count, 32)
        self.assertEqual(plan.logical_layer_count, 64)
        self.assertEqual(plan.total_unique_weight_bytes, 32 * w_blk)
        self.assertEqual(plan.total_kv_bytes, 64 * kv_exec)

        # Exact conservation: every unique physical block appears on exactly one GPU.
        all_assigned = [bid for a in plan.assignments for bid in a.block_ids]
        self.assertEqual(len(all_assigned), 32)
        self.assertEqual(len(set(all_assigned)), 32)
        self.assertEqual(sum(a.weight_bytes for a in plan.assignments), 32 * w_blk)
        self.assertEqual(sum(a.kv_bytes for a in plan.assignments), 64 * kv_exec)
        self.assertEqual(sum(a.logical_exec_count for a in plan.assignments), 64)

        # Equal symmetric split: pre_0..7 + core_0..7 on GPU 0, core_8..15 + coda_0..7 on GPU 1.
        self.assertEqual(plan.assignments[0].weight_bytes, 16 * w_blk)
        self.assertEqual(plan.assignments[1].weight_bytes, 16 * w_blk)
        self.assertEqual(plan.assignments[0].total_used_bytes, 1200 * MIB + 16 * w_blk + 32 * kv_exec)
        self.assertEqual(plan.assignments[1].total_used_bytes, 1200 * MIB + 16 * w_blk + 32 * kv_exec)

        # Naive logical baseline duplicates ALL 16 tied core blocks and OOMs BOTH GPUs!
        self.assertTrue(plan.naive_logical.would_oom)
        self.assertEqual(plan.naive_logical.oom_gpus, (0, 1))
        self.assertEqual(plan.naive_logical.duplicated_weight_bytes, 16 * w_blk)
        self.assertEqual(plan.weight_bytes_saved_vs_naive, 16 * w_blk)

        # Transitions: iter0 (0->1), loopback (1->0), iter1 (0->1), loopback (1->0), iter2 (0->1) = 5.
        self.assertEqual(plan.cross_gpu_transitions, 5)

    def test_heterogeneous_budgets_and_asymmetric_reserved_overhead(self) -> None:
        # 2x 16 GiB GPUs where GPU 0 carries 5 GiB extra embed+workspace, OR 12+24 GiB mixed pair
        blocks = [PhysicalBlockSpec(f"L{i}", 1 * GIB, 128 * MIB) for i in range(18)]
        plan = plan_physical_block_split(
            blocks,
            [12 * GIB, 24 * GIB],
            reserved_bytes_per_gpu=[2 * GIB, 1 * GIB],
            contiguous=True,
            strict=True,
        )
        self.assertTrue(plan.fits)
        # GPU 1 should hold strictly more blocks than GPU 0
        self.assertGreater(len(plan.assignments[1].block_ids), len(plan.assignments[0].block_ids))
        self.assertLess(plan.max_utilization, 0.90)
        self.assertEqual(plan.cross_gpu_transitions, 1)

    def test_dp_minimizes_loop_transitions_on_equal_utilization_tie(self) -> None:
        # Tied core fits entirely on GPU 1 if weights allow same max utilization.
        blocks = [
            PhysicalBlockSpec("p0", 2 * GIB),
            PhysicalBlockSpec("p1", 2 * GIB),
            PhysicalBlockSpec("c0", 2 * GIB),
            PhysicalBlockSpec("c1", 2 * GIB),
        ]
        exec_order = ["p0", "p1", "c0", "c1", "c0", "c1", "c0", "c1"]
        plan = plan_physical_block_split(blocks, [8 * GIB, 8 * GIB], execution_order=exec_order)
        self.assertEqual(plan.assignments[0].block_ids, ("p0", "p1"))
        self.assertEqual(plan.assignments[1].block_ids, ("c0", "c1"))
        # Entire loop stays on GPU 1 -> only 1 cross-GPU transition total!
        self.assertEqual(plan.cross_gpu_transitions, 1)

    def test_non_contiguous_fits_tight_heterogeneous_case(self) -> None:
        # Alternating heavy/light blocks: [6, 2, 6, 2] on [8, 8] cannot fit contiguously
        # (any contiguous split puts [6, 2, 6]=14 on one side, wait [6,2]|[6,2] DOES fit!).
        # Use [5, 5, 2, 2] on [7, 7]: contiguous [5]|[5,2,2]=9 overflows, [5,5]=10 overflows;
        # non-contiguous LPT packs [5, 2] | [5, 2] = 7 | 7 cleanly!
        blocks = [
            PhysicalBlockSpec("b0", 5 * GIB),
            PhysicalBlockSpec("b1", 5 * GIB),
            PhysicalBlockSpec("b2", 2 * GIB),
            PhysicalBlockSpec("b3", 2 * GIB),
        ]
        p_contig = plan_physical_block_split(blocks, [7 * GIB, 7 * GIB], contiguous=True)
        self.assertFalse(p_contig.fits)
        p_lpt = plan_physical_block_split(blocks, [7 * GIB, 7 * GIB], contiguous=False, strict=True)
        self.assertTrue(p_lpt.fits)
        self.assertEqual(p_lpt.assignments[0].weight_bytes, 7 * GIB)
        self.assertEqual(p_lpt.assignments[1].weight_bytes, 7 * GIB)

    def test_edge_cases_and_validation(self) -> None:
        # More GPUs than blocks + unexecuted block + kv_follows_owner=False
        blocks = [
            PhysicalBlockSpec("a", 100, kv_bytes_per_exec=50, activation_bytes=20),
            PhysicalBlockSpec("b", 100, kv_bytes_per_exec=50, activation_bytes=10),
        ]
        plan = plan_physical_block_split(
            blocks, [500, 500, 500], execution_order=["a", "a"], kv_follows_owner=False
        )
        self.assertTrue(plan.fits)
        self.assertEqual(plan.total_kv_bytes, 0)
        self.assertEqual(set(plan.block_to_gpu.keys()), {"a", "b"})

        # Strict overflow raises ValueError
        with self.assertRaises(ValueError):
            plan_physical_block_split(blocks, [50, 50], strict=True)

        # Bad specs
        with self.assertRaises(ValueError):
            plan_physical_block_split([blocks[0], blocks[0]], [500])
        with self.assertRaises(ValueError):
            plan_physical_block_split(blocks, [500], execution_order=["missing"])
        with self.assertRaises(ValueError):
            plan_physical_block_split(blocks, [])
        with self.assertRaises(ValueError):
            plan_physical_block_split(blocks, [0])
        with self.assertRaises(ValueError):
            plan_physical_block_split(blocks, [500], reserved_bytes_per_gpu=[0, 0])
        with self.assertRaises(ValueError):
            PhysicalBlockSpec("", 10)
        with self.assertRaises(ValueError):
            PhysicalBlockSpec("x", -1)


class TestStaticModuleHygiene(unittest.TestCase):
    def test_spdx_lf_and_clean_room_terms(self) -> None:
        mod_path = _PY_ROOT / "volta_moe_lab" / "disjoint_peer_cache.py"
        raw = mod_path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "Module must use pure LF line endings")
        text = raw.decode("utf-8")
        self.assertTrue(text.startswith("# SPDX-License-Identifier: Apache-2.0\n"))
        # Verify no private IP literals or host-local path markers leaked into the module.
        for marker in ("192." + "168.", "/home/" + "ai", "C:\\" + "Users", "sm_" + "90", "sm_" + "100"):
            self.assertNotIn(marker.lower(), text.lower())
        self.assertIsNone(re.search(r"\bW[34]-[A-Za-z0-9]+", text))


if __name__ == "__main__":
    unittest.main()
