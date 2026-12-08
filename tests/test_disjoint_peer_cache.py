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
    DEFAULT_OFFLOAD_PROFILE_X8,
    DEFAULT_OFFLOAD_PROFILE_X16,
    DEFAULT_PCIE_GEN3_X8_GBPS,
    DEFAULT_PCIE_GEN3_X16_GBPS,
    PROFILE_NVLINK6_MEASURED_X8,
    PROFILE_NVLINK6_PCIE_GEN3_X8,
    PROFILE_NVLINK6_PCIE_GEN3_X16,
    DisjointPeerExpertCache,
    HybridLayerSpec,
    InterconnectProfile,
    OffloadLatencyProfile,
    PhysicalBlockSpec,
    _solve_exact_knapsack_per_layer,
    compare_cache_policies,
    evaluate_physical_block_split,
    plan_hybrid_expert_offload,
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


def _iter_contiguous_partitions(n_blocks: int, num_gpus: int):
    """Yield all non-decreasing split-end tuples ``(s_1, ..., s_{G-1}, n)``."""
    if num_gpus == 1:
        yield (n_blocks,)
        return
    def _rec(lo: int, rem_g: int, acc: Tuple[int, ...]):
        if rem_g == 1:
            yield acc + (n_blocks,)
            return
        for hi in range(lo, n_blocks + 1):
            yield from _rec(hi, rem_g - 1, acc + (hi,))
    yield from _rec(0, num_gpus, ())


def _build_skewed_looped_24_layers() -> List[HybridLayerSpec]:
    """24 physical / 48 logical layer looped MoE (~21.29 GiB, loop=6..17 x3):
    early/core experts 547 MiB, late single-pass tail experts 1,944 MiB,
    dense/attn base 12 MiB per block (total 21,798 MiB = 21.287 GiB)."""
    layers: List[HybridLayerSpec] = []
    for i in range(24):
        in_loop = 6 <= i <= 17
        is_tail = i >= 18
        exp_mib = 1944 if is_tail else 547
        # Typical top-2 / 8 or top-4 / 32 active fraction (~12.5% active bytes/token).
        act_mib = 243 if is_tail else 68
        layers.append(
            HybridLayerSpec(
                layer_id=f"blk.{i}",
                weight_bytes=12 * MIB,
                expert_bytes=exp_mib * MIB,
                exec_count=3 if in_loop else 1,
                hit_mass=1.0,
                is_loop_core=in_loop,
                kv_bytes_per_exec=32 * MIB,
                active_expert_bytes=act_mib * MIB,
            )
        )
    return layers


class TestLoopAwarePhysicalBlockSplit(unittest.TestCase):
    def test_backward_compat_defaults_zero_compute_and_exec_count_one(self) -> None:
        blocks = [PhysicalBlockSpec(f"b{i}", 512 * MIB, kv_bytes_per_exec=16 * MIB) for i in range(8)]
        plan = plan_physical_block_split(blocks, [4 * GIB, 4 * GIB], strict=True)
        self.assertTrue(plan.fits)
        self.assertEqual(plan.total_compute_bytes, 0)
        self.assertEqual(plan.per_gpu_compute_bytes, (0, 0))
        self.assertEqual(plan.physical_splits, 1)
        self.assertEqual(plan.logical_splits, 1)
        self.assertEqual(plan.weighted_crossings, 1)
        self.assertEqual(plan.graph_segments, 2)
        self.assertEqual(plan.per_gpu_boundary_splits, (1, 1))
        for a in plan.assignments:
            self.assertEqual(a.compute_bytes, 0)
            self.assertEqual(a.total_bytes, a.total_used_bytes)
            self.assertEqual(a.weight_bytes + a.kv_bytes + a.reserved_bytes, a.total_bytes)
            self.assertEqual(a.budget_bytes - a.total_bytes, a.headroom_bytes)
            self.assertEqual(a.logical_segments, 1)

    def test_exec_counts_forms_and_loop_crossing_multiplicity(self) -> None:
        # 24 physical blocks, loop=6..17 executed 3 times -> 48 logical layers.
        base_blocks = [PhysicalBlockSpec(f"blk.{i}", 500 * MIB, kv_bytes_per_exec=16 * MIB) for i in range(24)]
        counts_seq = [1] * 6 + [3] * 12 + [1] * 6
        counts_map = {f"blk.{i}": 3 for i in range(6, 18)}
        spec_blocks = [
            PhysicalBlockSpec(
                f"blk.{i}", 500 * MIB, kv_bytes_per_exec=16 * MIB, exec_count=counts_seq[i]
            )
            for i in range(24)
        ]
        unrolled = (
            [f"blk.{i}" for i in range(6)]
            + [f"blk.{i}" for i in range(6, 18)] * 3
            + [f"blk.{i}" for i in range(18, 24)]
        )

        p_seq = plan_physical_block_split(base_blocks, [16 * GIB, 16 * GIB], exec_counts=counts_seq)
        p_map = plan_physical_block_split(base_blocks, [16 * GIB, 16 * GIB], exec_counts=counts_map)
        p_spec = plan_physical_block_split(spec_blocks, [16 * GIB, 16 * GIB])
        p_unr = plan_physical_block_split(base_blocks, [16 * GIB, 16 * GIB], execution_order=unrolled)
        p_both = plan_physical_block_split(
            base_blocks, [16 * GIB, 16 * GIB], execution_order=unrolled, exec_counts=counts_seq
        )
        p_uniq = plan_physical_block_split(
            base_blocks,
            [16 * GIB, 16 * GIB],
            execution_order=[f"blk.{i}" for i in range(24)],
            exec_counts=counts_seq,
        )

        for p in (p_seq, p_map, p_spec, p_unr, p_both, p_uniq):
            self.assertEqual(p.logical_layer_count, 48)
            self.assertEqual(p.unique_block_count, 24)
            # Symmetric utilization cuts inside the 3-pass loop: 3 forward + 2 loopback = 5!
            self.assertEqual(p.cross_gpu_transitions, 5)
            self.assertEqual(p.weighted_crossings, 5)
            self.assertEqual(p.logical_splits, 5)
            self.assertEqual(p.physical_splits, 1)
            self.assertEqual(p.graph_segments, 6)
            self.assertEqual(sum(p.per_gpu_boundary_splits), 2 * p.weighted_crossings)
            self.assertEqual(p.assignments[0].block_ids, tuple(f"blk.{i}" for i in range(12)))
            self.assertEqual(p.assignments[1].block_ids, tuple(f"blk.{i}" for i in range(12, 24)))
            self.assertEqual(p.assignments[0].logical_segments, 3)
            self.assertEqual(p.assignments[1].logical_segments, 3)

        # With minimize_crossings=True on 2x 16 GiB, the whole 12.47 GiB model fits on 1 GPU (0 crossings).
        p_min_1g = plan_physical_block_split(
            base_blocks, [16 * GIB, 16 * GIB], exec_counts=counts_seq, minimize_crossings=True, strict=True
        )
        self.assertEqual(p_min_1g.weighted_crossings, 0)

        # On 2x 12 GiB (cannot fit on 1 GPU), keeping the entire 3-pass loop core unbroken
        # (blk.0..5 | blk.6..23 or blk.0..17 | blk.18..23) slashes crossings 5 -> 1!
        p_min_x = plan_physical_block_split(
            base_blocks, [12 * GIB, 12 * GIB], exec_counts=counts_seq, minimize_crossings=True, strict=True
        )
        self.assertEqual(p_min_x.weighted_crossings, 1)
        self.assertEqual(p_min_x.logical_splits, 1)
        self.assertEqual(p_min_x.graph_segments, 2)
        self.assertEqual(p_min_x.per_gpu_boundary_splits, (1, 1))
        self.assertEqual(len({p_min_x.block_to_gpu[f"blk.{i}"] for i in range(6, 18)}), 1)

    def test_nested_and_non_divisible_exec_counts_preserve_frequencies(self) -> None:
        # Nested divisible loop: [1, 2, 4, 4, 2, 1] -> total 14 logical executions.
        blocks = [PhysicalBlockSpec(f"n{i}", 100 * MIB) for i in range(6)]
        p_nest = plan_physical_block_split(blocks, [1 * GIB, 1 * GIB], exec_counts=[1, 2, 4, 4, 2, 1])
        self.assertEqual(p_nest.logical_layer_count, 14)
        self.assertEqual(sum(a.logical_exec_count for a in p_nest.assignments), 14)
        # Cut at n2|n3 breaks inner 4-pass loop (4 fwd + 2 inner loopback + 1 outer loopback = 7).
        self.assertEqual(p_nest.weighted_crossings, 7)

        # Non-divisible heterogeneous loop: [1, 2, 3, 1] -> total 7 logical executions.
        blocks4 = [PhysicalBlockSpec(f"h{i}", 100 * MIB) for i in range(4)]
        p_het = plan_physical_block_split(blocks4, [1 * GIB, 1 * GIB], exec_counts=[1, 2, 3, 1])
        self.assertEqual(p_het.logical_layer_count, 7)
        self.assertEqual(sum(a.logical_exec_count for a in p_het.assignments), 7)
        # Split h0,h1 | h2,h3 crosses h1->h2 (2x) and h2->h1 (1x) = 3 crossings!
        self.assertEqual(p_het.weighted_crossings, 3)

    def test_compute_buffer_oom_cliff_avoidance_2x16gib_symmetric_and_asymmetric(self) -> None:
        # Realistic 20.86 GiB looped MoE (24 physical / 48 logical, loop=6..17 x3):
        # Naive equal-weight split looks balanced (10.59 / 10.27 GiB) yet cuts inside
        # blk.6..17 -> 5 incident boundaries -> 549 + 5*920 = 5,149 MiB compute buffer -> OOM!
        blocks = (
            [PhysicalBlockSpec(f"blk.{i}", 900 * MIB, kv_bytes_per_exec=16 * MIB) for i in range(6)]
            + [PhysicalBlockSpec(f"blk.{i}", 680 * MIB, kv_bytes_per_exec=16 * MIB, exec_count=3, is_loop_core=True) for i in range(6, 18)]
            + [PhysicalBlockSpec(f"blk.{i}", 1300 * MIB, kv_bytes_per_exec=16 * MIB) for i in range(18, 24)]
        )
        budgets = [16 * GIB, 16 * GIB]
        reserved = [450 * MIB, 450 * MIB]
        base_comp = 549 * MIB
        split_comp = 920 * MIB

        # Step 1: Naive weight-only split (ignoring dynamic compute buffer).
        naive_w = plan_physical_block_split(blocks, budgets, reserved_bytes_per_gpu=reserved)
        self.assertEqual(naive_w.weighted_crossings, 5)
        # Re-account naive placement under real dynamic compute-buffer budget -> OOM!
        naive_reacct = evaluate_physical_block_split(
            blocks,
            budgets,
            naive_w.block_to_gpu,
            reserved_bytes_per_gpu=reserved,
            base_compute_bytes=base_comp,
            split_compute_bytes=split_comp,
        )
        self.assertFalse(naive_reacct.fits)
        self.assertEqual(naive_reacct.per_gpu_compute_bytes, (5149 * MIB, 5149 * MIB))
        self.assertEqual(naive_reacct.overflow_gpus, (0, 1))

        # Step 2: Compute-aware DP picks safe asymmetric cut at blk.0..17 | blk.18..23!
        aware = plan_physical_block_split(
            blocks,
            budgets,
            reserved_bytes_per_gpu=reserved,
            base_compute_bytes=base_comp,
            split_compute_bytes=split_comp,
            strict=True,
        )
        self.assertTrue(aware.fits)
        self.assertEqual(aware.weighted_crossings, 1)
        self.assertEqual(aware.logical_splits, 1)
        self.assertEqual(aware.per_gpu_compute_bytes, (1469 * MIB, 1469 * MIB))
        self.assertEqual(aware.assignments[0].block_ids[-1], "blk.17")
        self.assertEqual(aware.assignments[1].block_ids[0], "blk.18")
        self.assertGreater(min(aware.per_gpu_headroom_bytes), 0)

        # Step 3: Asymmetric GPU pair (12 GiB + 24 GiB) + asymmetric base compute +
        # per-block loop_compute_factor amplification.
        amp_blocks = [
            PhysicalBlockSpec(
                f"blk.{i}",
                559 * MIB if i < 18 else 1956 * MIB,
                kv_bytes_per_exec=16 * MIB,
                compute_bytes=64 * MIB,
                exec_count=3 if 6 <= i <= 17 else 1,
                is_loop_core=(6 <= i <= 17),
            )
            for i in range(24)
        ]
        asym = plan_physical_block_split(
            amp_blocks,
            [12 * GIB, 24 * GIB],
            reserved_bytes_per_gpu=[512 * MIB, 256 * MIB],
            base_compute_bytes=[1024 * MIB, 512 * MIB],
            split_compute_bytes=256 * MIB,
            loop_compute_factor=3.0,
            loop_core_compute_bytes=256 * MIB,
            strict=True,
        )
        self.assertTrue(asym.fits)
        # Re-evaluating the chosen assignment reproduces every metric bit-for-bit.
        check = evaluate_physical_block_split(
            amp_blocks,
            [12 * GIB, 24 * GIB],
            asym.block_to_gpu,
            reserved_bytes_per_gpu=[512 * MIB, 256 * MIB],
            base_compute_bytes=[1024 * MIB, 512 * MIB],
            split_compute_bytes=256 * MIB,
            loop_compute_factor=3.0,
            loop_core_compute_bytes=256 * MIB,
        )
        self.assertEqual(asym.per_gpu_total_bytes, check.per_gpu_total_bytes)
        self.assertEqual(asym.per_gpu_compute_bytes, check.per_gpu_compute_bytes)
        self.assertEqual(asym.weighted_crossings, check.weighted_crossings)

    def test_exact_dp_matches_brute_force_enumeration_small_instances(self) -> None:
        # Deliberate 3-GPU bottleneck-tie regression case: GPU 2 dominates max_util (0.85).
        # On prefix [p0, c0, c1], [p0,c0]=60 | [c1]=50 beats [p0]=40 | [c0,c1]=70 on prefix
        # max_util (0.60 < 0.70), trapping naive 1-pass DP into cutting the loop (6 crossings).
        # Exact 2-pass DP picks p0 (40) | c0,c1 (70) | d0 (85) -> same max_util=0.85, 2 crossings!
        tie_blocks = [
            PhysicalBlockSpec("p0", 40),
            PhysicalBlockSpec("c0", 20, exec_count=3),
            PhysicalBlockSpec("c1", 50, exec_count=3),
            PhysicalBlockSpec("d0", 85),
        ]
        tie_plan = plan_physical_block_split(tie_blocks, [100, 100, 100], strict=True)
        self.assertAlmostEqual(tie_plan.max_utilization, 0.85, places=12)
        self.assertEqual(tie_plan.weighted_crossings, 2)
        self.assertEqual(tie_plan.assignments[1].block_ids, ("c0", "c1"))

        # Randomized brute-force check across G in {2, 3, 4}, N in {4..8}, both objectives.
        rng = random.Random(20261208)
        for trial in range(40):
            num_gpus = rng.choice([2, 3, 4])
            n_blocks = rng.randint(4, 7 if num_gpus == 4 else 8)
            loop_lo = rng.randint(0, n_blocks - 2)
            loop_hi = rng.randint(loop_lo + 1, min(n_blocks, loop_lo + 4))
            loop_mult = rng.choice([1, 2, 3, 4])
            blocks = [
                PhysicalBlockSpec(
                    f"b{i}",
                    weight_bytes=rng.randint(10, 80),
                    kv_bytes_per_exec=rng.randint(0, 15),
                    activation_bytes=rng.randint(0, 20),
                    compute_bytes=rng.randint(0, 12),
                    exec_count=loop_mult if (loop_lo <= i < loop_hi) else 1,
                )
                for i in range(n_blocks)
            ]
            avg = sum(b.weight_bytes + b.exec_count * b.kv_bytes_per_exec for b in blocks) / num_gpus
            budgets = [max(40, int(avg * rng.uniform(0.95, 1.8))) for _ in range(num_gpus)]
            reserved = [rng.randint(0, 20) for _ in range(num_gpus)]
            base_comp = [rng.randint(0, 15) for _ in range(num_gpus)]
            split_comp = rng.choice([0, 5, 12, 25])
            loop_fac = rng.choice([1.0, 1.5, 2.5])
            loop_core_comp = rng.choice([0, 10])
            min_cross = bool(trial % 2)

            got = plan_physical_block_split(
                blocks,
                budgets,
                reserved_bytes_per_gpu=reserved,
                base_compute_bytes=base_comp,
                split_compute_bytes=split_comp,
                loop_compute_factor=loop_fac,
                loop_core_compute_bytes=loop_core_comp,
                minimize_crossings=min_cross,
            )

            best_bf_key = None
            for sp in _iter_contiguous_partitions(n_blocks, num_gpus):
                mapping = {}
                lo = 0
                for g_idx, hi in enumerate(sp):
                    for k in range(lo, hi):
                        mapping[f"b{k}"] = g_idx
                    lo = hi
                ev = evaluate_physical_block_split(
                    blocks,
                    budgets,
                    mapping,
                    reserved_bytes_per_gpu=reserved,
                    base_compute_bytes=base_comp,
                    split_compute_bytes=split_comp,
                    loop_compute_factor=loop_fac,
                    loop_core_compute_bytes=loop_core_comp,
                )
                ovf = 0 if ev.fits else 1
                max_used = max(ev.per_gpu_total_bytes)
                if min_cross:
                    key = (ovf, ev.weighted_crossings, round(ev.max_utilization, 12), ev.max_utilization, max_used, sp)
                else:
                    key = (ovf, round(ev.max_utilization, 12), ev.max_utilization, ev.weighted_crossings, max_used, sp)
                if best_bf_key is None or key < best_bf_key:
                    best_bf_key = key

            got_ovf = 0 if got.fits else 1
            got_used = max(got.per_gpu_total_bytes)
            assert best_bf_key is not None
            if min_cross:
                self.assertEqual(
                    (got_ovf, got.weighted_crossings, round(got.max_utilization, 12)),
                    best_bf_key[:3],
                    f"Trial {trial} (minimize_crossings=True) diverged",
                )
            else:
                self.assertEqual(
                    (got_ovf, round(got.max_utilization, 12), got.weighted_crossings),
                    (best_bf_key[0], best_bf_key[1], best_bf_key[3]),
                    f"Trial {trial} (minimize_crossings=False) diverged",
                )
            self.assertEqual(got_used, best_bf_key[4], f"Trial {trial} max_used tie-break")

    def test_single_gpu_four_v100_topology_and_non_contiguous_compute(self) -> None:
        # Single GPU: 0 splits, 0 crossings, still enforces dynamic base + loop compute.
        blocks_1g = [PhysicalBlockSpec(f"L{i}", 2 * GIB, compute_bytes=128 * MIB, exec_count=2) for i in range(4)]
        p1 = plan_physical_block_split(
            blocks_1g, [12 * GIB], base_compute_bytes=512 * MIB, loop_compute_factor=2.0, strict=True
        )
        self.assertEqual(p1.weighted_crossings, 0)
        self.assertEqual(p1.physical_splits, 0)
        self.assertEqual(p1.logical_splits, 0)
        self.assertEqual(p1.graph_segments, 1)
        self.assertEqual(p1.total_compute_bytes, 512 * MIB + 4 * 256 * MIB)
        with self.assertRaises(ValueError):
            plan_physical_block_split(blocks_1g, [9 * GIB], base_compute_bytes=512 * MIB, loop_compute_factor=2.0, strict=True)

        # 4x 16 GiB V100 topology on a 48-layer looped MoE (~43.6 GiB physical weights).
        blocks_4g = [
            PhysicalBlockSpec(
                f"blk.{i}",
                900 * MIB if i < 36 else 1000 * MIB,
                kv_bytes_per_exec=24 * MIB,
                exec_count=3 if 12 <= i < 24 else 1,
                is_loop_core=(12 <= i < 24),
            )
            for i in range(48)
        ]
        p4 = plan_physical_block_split(
            blocks_4g,
            [16 * GIB] * 4,
            reserved_bytes_per_gpu=[512 * MIB, 256 * MIB, 256 * MIB, 512 * MIB],
            base_compute_bytes=512 * MIB,
            split_compute_bytes=320 * MIB,
            minimize_crossings=True,
            strict=True,
        )
        self.assertTrue(p4.fits)
        self.assertEqual(len(p4.assignments), 4)
        self.assertEqual(sum(p4.per_gpu_boundary_splits), 2 * p4.weighted_crossings)
        # Entire 12-block loop core (10.8 GiB + KV) fits intact on a single V100 -> only 3 crossings!
        self.assertEqual(p4.weighted_crossings, 3)

        # Uniform non-looped 16-layer model on 4x 16 GiB -> exact 4/4/4/4 split, 3 crossings.
        unif = [PhysicalBlockSpec(f"u{i}", 1 * GIB, kv_bytes_per_exec=64 * MIB) for i in range(16)]
        pu = plan_physical_block_split(unif, [16 * GIB] * 4, base_compute_bytes=256 * MIB, split_compute_bytes=128 * MIB, strict=True)
        self.assertEqual([len(a.block_ids) for a in pu.assignments], [4, 4, 4, 4])
        self.assertEqual(pu.weighted_crossings, 3)
        self.assertEqual(pu.per_gpu_boundary_splits, (1, 2, 2, 1))

        # Non-contiguous LPT accounting matches evaluate_physical_block_split bit-for-bit.
        p_nc = plan_physical_block_split(
            blocks_1g,
            [6 * GIB, 6 * GIB],
            contiguous=False,
            base_compute_bytes=128 * MIB,
            split_compute_bytes=64 * MIB,
            strict=True,
        )
        ev_nc = evaluate_physical_block_split(
            blocks_1g,
            [6 * GIB, 6 * GIB],
            p_nc.block_to_gpu,
            base_compute_bytes=128 * MIB,
            split_compute_bytes=64 * MIB,
        )
        self.assertEqual(p_nc.per_gpu_total_bytes, ev_nc.per_gpu_total_bytes)
        self.assertEqual(p_nc.per_gpu_compute_bytes, ev_nc.per_gpu_compute_bytes)

    def test_loop_split_validation_rejects_zero_exec_count_and_bad_args(self) -> None:
        b = [PhysicalBlockSpec("a", 100), PhysicalBlockSpec("b", 100)]
        with self.assertRaises(ValueError):
            PhysicalBlockSpec("bad", 100, exec_count=0)
        with self.assertRaises(ValueError):
            PhysicalBlockSpec("bad", 100, exec_count=-2)
        with self.assertRaises(ValueError):
            PhysicalBlockSpec("bad", 100, exec_count=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            PhysicalBlockSpec("bad", 100, compute_bytes=-1)
        with self.assertRaises(ValueError):
            plan_physical_block_split(b, [500], exec_counts=[1, 0])
        with self.assertRaises(ValueError):
            plan_physical_block_split(b, [500], exec_counts={"a": 0})
        with self.assertRaises(ValueError):
            plan_physical_block_split(b, [500], exec_counts={"unknown": 2})
        with self.assertRaises(ValueError):
            plan_physical_block_split(b, [500], exec_counts=[1])
        with self.assertRaises(ValueError):
            plan_physical_block_split(b, [500], execution_order=["a", "a", "b"], exec_counts=[1, 1])
        with self.assertRaises(ValueError):
            plan_physical_block_split(b, [500], execution_order=["a"], exec_counts=[2, 1])
        with self.assertRaises(ValueError):
            plan_physical_block_split(b, [500], base_compute_bytes=-1)
        with self.assertRaises(ValueError):
            plan_physical_block_split(b, [500, 500], base_compute_bytes=[10])
        with self.assertRaises(ValueError):
            plan_physical_block_split(b, [500], split_compute_bytes=-1)
        with self.assertRaises(ValueError):
            plan_physical_block_split(b, [500], loop_compute_factor=0.0)
        with self.assertRaises(ValueError):
            plan_physical_block_split(b, [500], loop_compute_factor=float("nan"))


class TestPlanHybridExpertOffload(unittest.TestCase):
    def test_skewed_looped_24_block_16gib_pins_entire_loop_core(self) -> None:
        # 24 physical / 48 logical layer looped MoE: 21,798 MiB (21.29 GiB) on 1x 16 GiB GPU.
        layers = _build_skewed_looped_24_layers()
        total_w = sum(lyr.total_weight_bytes for lyr in layers)
        self.assertEqual(total_w, 21798 * MIB)
        self.assertAlmostEqual(total_w / GIB, 21.287, places=3)

        # 541 + 96 * 48 = 5,149 MiB compute bloat under naive all_exps=CPU!
        plan = plan_hybrid_expert_offload(
            layers,
            16 * GIB,
            reserved_bytes_per_gpu=1800 * MIB,
            base_compute_bytes=541 * MIB,
            split_compute_bytes=48 * MIB,
            latency_profile=DEFAULT_OFFLOAD_PROFILE_X8,
            strict=True,
        )
        self.assertTrue(plan.fits)
        self.assertTrue(plan.is_exact)
        self.assertEqual(plan.strategy, "exact_knapsack_dp")

        # Baselines: all_gpu OOMs severely; all_exps=CPU blows 96 splits (72 in loop core) & 5,149 MiB compute!
        self.assertFalse(plan.all_gpu_baseline.fits)
        self.assertEqual(plan.all_cpu_baseline.boundary_crossings, 96)
        self.assertEqual(plan.all_cpu_baseline.loop_core_crossings, 72)
        self.assertEqual(plan.all_cpu_baseline.compute_bytes, 5149 * MIB)
        self.assertEqual(plan.all_cpu_baseline.loop_core_layers_on_gpu, 0)

        # Exact DP keeps ALL 6 prelude + ALL 12 3-pass loop-core layers (blk.0..17) on GPU,
        # offloading ONLY the 6 giant single-pass tail layers (blk.18..23)!
        self.assertEqual(plan.gpu_expert_layer_ids, tuple(f"blk.{i}" for i in range(18)))
        self.assertEqual(plan.cpu_expert_layer_ids, tuple(f"blk.{i}" for i in range(18, 24)))
        self.assertEqual(plan.loop_core_layers_on_gpu, 12)
        self.assertEqual(plan.loop_core_layers_total, 12)
        self.assertEqual(plan.loop_core_crossings, 0)
        self.assertEqual(plan.boundary_crossings, 12)
        self.assertEqual(plan.crossings_saved_vs_all_cpu, 84)  # 96 -> 12 (8.0x reduction!)
        self.assertEqual(plan.compute_bytes, 1117 * MIB)
        self.assertEqual(plan.compute_bytes_saved_vs_all_cpu, 4032 * MIB)
        self.assertEqual(plan.total_gpu_bytes, 14587 * MIB)
        self.assertEqual(plan.headroom_bytes, (16384 - 14587) * MIB)
        self.assertAlmostEqual(plan.gpu_benefit, 42.0, places=9)
        self.assertAlmostEqual(plan.total_benefit, 48.0, places=9)
        self.assertAlmostEqual(plan.gpu_benefit_fraction, 42.0 / 48.0, places=9)
        self.assertLess(
            plan.estimated_offload_latency_us,
            plan.all_cpu_baseline.estimated_offload_latency_us,
        )

        # Exact conservation: gpu_weight + gpu_expert + cpu_expert == total_w
        self.assertEqual(
            plan.gpu_weight_bytes + plan.gpu_expert_bytes + plan.cpu_expert_bytes, total_w
        )
        self.assertEqual(
            plan.reserved_bytes + plan.gpu_weight_bytes + plan.gpu_expert_bytes + plan.kv_bytes + plan.compute_bytes,
            plan.total_gpu_bytes,
        )

        # PCIe stream mode: Gen3 x16 strictly faster than Gen3 x8.
        p_x8 = plan_hybrid_expert_offload(
            layers,
            16 * GIB,
            reserved_bytes_per_gpu=1800 * MIB,
            base_compute_bytes=541 * MIB,
            split_compute_bytes=48 * MIB,
            latency_profile=OffloadLatencyProfile(
                name="stream_x8",
                pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X8_GBPS,
                offload_mode="pcie_stream",
            ),
        )
        p_x16 = plan_hybrid_expert_offload(
            layers,
            16 * GIB,
            reserved_bytes_per_gpu=1800 * MIB,
            base_compute_bytes=541 * MIB,
            split_compute_bytes=48 * MIB,
            latency_profile=OffloadLatencyProfile(
                name="stream_x16",
                pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X16_GBPS,
                offload_mode="pcie_stream",
            ),
        )
        self.assertLess(p_x16.estimated_offload_latency_us, p_x8.estimated_offload_latency_us)

    def test_exact_dp_strictly_beats_greedy_density_knapsack(self) -> None:
        # Classic 0-1 knapsack trap: greedy picks A (density 1.10, value 66), leaving 40 free;
        # exact DP picks {B, C} (density 1.00 each, value 100 > 66)!
        layers = [
            HybridLayerSpec("A", weight_bytes=0, expert_bytes=60 * MIB, hit_mass=66.0),
            HybridLayerSpec("B", weight_bytes=0, expert_bytes=50 * MIB, hit_mass=50.0),
            HybridLayerSpec("C", weight_bytes=0, expert_bytes=50 * MIB, hit_mass=50.0),
        ]
        plan = plan_hybrid_expert_offload(layers, 100 * MIB, strict=True)
        self.assertTrue(plan.is_exact)
        self.assertEqual(plan.greedy_baseline.gpu_expert_layer_ids, ("A",))
        self.assertAlmostEqual(plan.greedy_baseline.gpu_benefit, 66.0, places=9)
        self.assertEqual(plan.gpu_expert_layer_ids, ("B", "C"))
        self.assertAlmostEqual(plan.gpu_benefit, 100.0, places=9)
        self.assertAlmostEqual(plan.benefit_gain_vs_greedy, 34.0, places=9)

    def test_negative_net_vram_loop_layer_recovers_when_all_cpu_ooms(self) -> None:
        # Offloading a 200 MiB 3-pass loop layer with split_compute=50 MiB adds 6*50 = 300 MiB
        # of compute buffer -> net +100 MiB VRAM penalty! all_exps=CPU OOMs, exact DP FITS!
        layers = [
            HybridLayerSpec("loop0", weight_bytes=0, expert_bytes=200 * MIB, exec_count=3, is_loop_core=True),
            HybridLayerSpec("loop1", weight_bytes=0, expert_bytes=200 * MIB, exec_count=3, is_loop_core=True),
            HybridLayerSpec("tail0", weight_bytes=0, expert_bytes=900 * MIB, exec_count=1),
        ]
        # all_exps=CPU uses (6+6+2)*50 = 700 MiB -> OOM inside 550 MiB!
        # Keeping loop0+loop1 on GPU uses 200+200 + 2*50 = 500 MiB -> FITS inside 550 MiB!
        plan = plan_hybrid_expert_offload(
            layers, 550 * MIB, split_compute_bytes=50 * MIB, strict=True
        )
        self.assertFalse(plan.all_cpu_baseline.fits)
        self.assertTrue(plan.fits)
        self.assertEqual(plan.gpu_expert_layer_ids, ("loop0", "loop1"))
        self.assertEqual(plan.total_gpu_bytes, 500 * MIB)

    def test_exact_dp_matches_brute_force_both_boundary_models(self) -> None:
        rng = random.Random(55123)
        for trial in range(40):
            n = rng.randint(4, 9)
            b_model = "per_layer_expert" if trial % 2 == 0 else "contiguous_fused"
            contig = (trial % 5 == 0)
            pin_lp = (trial % 7 == 0)
            l_lo = rng.randint(0, n - 2)
            l_hi = rng.randint(l_lo + 1, min(n, l_lo + 4))
            l_cnt = rng.choice([1, 2, 3])
            layers: List[HybridLayerSpec] = []
            for i in range(n):
                is_dense = (i == 0 and trial % 4 == 0)
                in_l = l_lo <= i < l_hi
                layers.append(
                    HybridLayerSpec(
                        layer_id=f"L{i}",
                        weight_bytes=rng.randint(2, 12),
                        expert_bytes=0 if is_dense else rng.randint(15, 90),
                        exec_count=l_cnt if in_l else 1,
                        hit_mass=round(rng.uniform(0.1, 2.0), 3),
                        is_loop_core=(in_l and l_cnt > 1),
                        kv_bytes_per_exec=rng.randint(0, 5),
                    )
                )
            split_comp = rng.choice([0, 4, 12, 20])
            total_all_gpu = sum(lyr.total_weight_bytes + lyr.exec_count * lyr.kv_bytes_per_exec for lyr in layers)
            budget = max(20, int(total_all_gpu * rng.uniform(0.35, 0.95)))

            plan = plan_hybrid_expert_offload(
                layers,
                budget,
                base_compute_bytes=10,
                split_compute_bytes=split_comp,
                boundary_model=b_model,
                contiguous_gpu=contig,
                pin_loop_core=pin_lp,
                latency_profile=DEFAULT_OFFLOAD_PROFILE_X16,
            )
            self.assertTrue(plan.is_exact)

            # Brute force over all valid bitmasks.
            req_mask = sum(
                (1 << i)
                for i, lyr in enumerate(layers)
                if lyr.expert_bytes == 0 or (pin_lp and (lyr.is_loop_core or lyr.exec_count > 1))
            )
            if contig:
                valid_masks = {req_mask}
                for lo in range(n):
                    w = req_mask
                    for hi in range(lo, n):
                        w |= 1 << hi
                        valid_masks.add(w)
            else:
                valid_masks = {m for m in range(1 << n) if (m & req_mask) == req_mask}

            # Unroll simple flat loop.
            order: List[int] = []
            i = 0
            while i < n:
                if layers[i].exec_count == 1:
                    order.append(i)
                    i += 1
                else:
                    j = i
                    while j < n and layers[j].exec_count == layers[i].exec_count:
                        j += 1
                    order.extend(list(range(i, j)) * layers[i].exec_count)
                    i = j

            best_key = None
            for m in valid_masks:
                if b_model == "per_layer_expert":
                    cross = sum(
                        2 * layers[k].exec_count
                        for k in range(n)
                        if layers[k].expert_bytes > 0 and not ((m >> k) & 1)
                    )
                else:
                    pg = True
                    cross = 0
                    for idx in order:
                        cg = bool((m >> idx) & 1)
                        if cg != pg:
                            cross += 1
                        pg = cg
                    if not pg:
                        cross += 1
                used = (
                    10
                    + cross * split_comp
                    + sum(layers[k].weight_bytes + layers[k].exec_count * layers[k].kv_bytes_per_exec for k in range(n))
                    + sum(layers[k].expert_bytes for k in range(n) if (m >> k) & 1)
                )
                if used <= budget:
                    ben = sum(layers[k].gpu_benefit for k in range(n) if (m >> k) & 1)
                    key = (round(ben, 12), -cross, -used)
                    if best_key is None or key > best_key:
                        best_key = key

            if best_key is None:
                self.assertFalse(plan.fits, f"Trial {trial} ({b_model}) falsely claimed fit")
            else:
                self.assertTrue(plan.fits, f"Trial {trial} ({b_model}) missed feasible optimum")
                self.assertEqual(
                    (round(plan.gpu_benefit, 12), -plan.boundary_crossings, -plan.total_gpu_bytes),
                    best_key,
                    f"Trial {trial} ({b_model}, contig={contig}, pin={pin_lp}) suboptimal",
                )
                # Optimal non-contiguous DP is always >= greedy density benefit.
                if not contig and plan.greedy_baseline.fits:
                    self.assertGreaterEqual(plan.gpu_benefit + 1e-12, plan.greedy_baseline.gpu_benefit)

    def test_ds41_style_non_looped_skewed_hotspot_and_multi_gpu_offload(self) -> None:
        # 43-layer non-looped MoE profile inspired by DeepSeek-V4.1-Flash layer-skew metrics:
        # 40 mild-skew core layers + 2 warm late layers + Layer-42 extreme hotspot (top-19 ~95%).
        layers: List[HybridLayerSpec] = []
        for i in range(43):
            if i == 42:
                exp_mib, hm = 331, 0.95  # 19 * 17.4 MiB hotspot bundle
            elif i in (40, 41):
                exp_mib, hm = 450, 0.62
            else:
                exp_mib = 661 if (i % 3 == 0) else 500
                hm = 0.215 + 0.005 * (i % 8)
            layers.append(
                HybridLayerSpec(
                    layer_id=f"L{i}",
                    weight_bytes=48 * MIB,
                    expert_bytes=exp_mib * MIB,
                    exec_count=1,
                    hit_mass=hm,
                    is_loop_core=False,
                    kv_bytes_per_exec=16 * MIB,
                    active_expert_bytes=104 * MIB,  # 6 active * ~17.4 MiB
                )
            )
        p1 = plan_hybrid_expert_offload(
            layers,
            16 * GIB,
            reserved_bytes_per_gpu=1024 * MIB,
            base_compute_bytes=512 * MIB,
            split_compute_bytes=16 * MIB,
            strict=True,
        )
        self.assertTrue(p1.fits)
        self.assertIn("L42", p1.gpu_expert_layer_ids)
        self.assertIn("L40", p1.gpu_expert_layer_ids)
        self.assertIn("L41", p1.gpu_expert_layer_ids)
        self.assertGreaterEqual(p1.gpu_benefit, p1.greedy_baseline.gpu_benefit - 1e-12)

        # Multi-GPU (2x 16 GiB) offload verifies concrete per-GPU placement & fragmentation trim.
        loop_layers = _build_skewed_looped_24_layers()
        p2 = plan_hybrid_expert_offload(
            loop_layers,
            [14 * GIB, 14 * GIB],
            reserved_bytes_per_gpu=[800 * MIB, 600 * MIB],
            base_compute_bytes=512 * MIB,
            split_compute_bytes=48 * MIB,
            inter_gpu_split_compute_bytes=512 * MIB,
            strict=True,
        )
        self.assertTrue(p2.fits)
        assert p2.gpu_split_plan is not None
        self.assertTrue(p2.gpu_split_plan.fits)
        self.assertEqual(p2.loop_core_layers_on_gpu, 12)
        self.assertEqual(
            p2.reserved_bytes + p2.gpu_weight_bytes + p2.gpu_expert_bytes + p2.kv_bytes + p2.compute_bytes,
            p2.total_gpu_bytes,
        )

    def test_hybrid_validation_infeasible_and_bucket_fallback(self) -> None:
        with self.assertRaises(ValueError):
            HybridLayerSpec("", 10, 10)
        with self.assertRaises(ValueError):
            HybridLayerSpec("x", 10, 10, exec_count=0)
        with self.assertRaises(ValueError):
            HybridLayerSpec("x", 10, 10, exec_count=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            HybridLayerSpec("x", -1, 10)
        with self.assertRaises(ValueError):
            HybridLayerSpec("x", 10, 10, hit_mass=-0.1)
        with self.assertRaises(ValueError):
            OffloadLatencyProfile(offload_mode="invalid")

        lyr = HybridLayerSpec("a", 500 * MIB, 500 * MIB, exec_count=1)
        with self.assertRaises(ValueError):
            plan_hybrid_expert_offload([], 1 * GIB)
        with self.assertRaises(ValueError):
            plan_hybrid_expert_offload([lyr, lyr], 2 * GIB)
        with self.assertRaises(ValueError):
            plan_hybrid_expert_offload([lyr], 1 * GIB, boundary_model="bad")
        with self.assertRaises(ValueError):
            plan_hybrid_expert_offload([lyr], 100 * MIB, strict=True)
        infeas = plan_hybrid_expert_offload([lyr], 100 * MIB, strict=False)
        self.assertFalse(infeas.fits)
        self.assertLess(infeas.headroom_bytes, 0)

        # Force bucketed fallback with tiny max_states -> remains strictly feasible & marks is_exact=False.
        items = [(i, 100 + i * 17, 1.0 + i * 0.13, -2) for i in range(12)]
        mask_fb, is_ex = _solve_exact_knapsack_per_layer(items, 800, 24, max_states=4)
        self.assertFalse(is_ex)
        used_fb = sum(cost for idx, cost, _, _ in items if (mask_fb >> idx) & 1)
        self.assertLessEqual(used_fb, 800)
        self.assertGreater(used_fb, 0)


class TestStaticModuleHygiene(unittest.TestCase):
    def test_spdx_lf_and_clean_room_terms(self) -> None:
        for path in (
            _PY_ROOT / "volta_moe_lab" / "disjoint_peer_cache.py",
            Path(__file__).resolve(),
        ):
            raw = path.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"{path.name} must use pure LF line endings")
            text = raw.decode("utf-8")
            self.assertIn("SPDX-License-Identifier: Apache-2.0", text.splitlines()[:2] and "\n".join(text.splitlines()[:2]))
            # Verify no private IP literals, host-local path markers, or post-FP8 arch terms.
            for marker in (
                "192." + "168.",
                "/home/" + "ai",
                "C:\\" + "Users",
                "sm_" + "90",
                "sm_" + "100",
                "sm_" + "120",
            ):
                self.assertNotIn(marker.lower(), text.lower(), f"{marker!r} leaked in {path.name}")
            self.assertIsNone(re.search(r"\bW[34]-[A-Za-z0-9]+", text))


if __name__ == "__main__":
    unittest.main()
