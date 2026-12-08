# SPDX-License-Identifier: Apache-2.0
"""Disjoint peer-NVLink multi-GPU expert cache & physical-block split helper.

Clean-room coordinator targeting multi-GPU offloaded Mixture-of-Experts (MoE)
and weight-tied / looped-depth models on Volta/Turing/Ampere (`sm_70`/`sm_75`/
`sm_80`/`sm_86`) nodes without requiring third-party runtime dependencies:

1. :class:`DisjointPeerExpertCache`:
   Maintains a cluster-wide ownership directory across ``2..8`` GPUs so
   per-GPU persistent cold-expert caches avoid duplicating the same warm
   experts. On a local miss, an expert cached on a directly connected peer
   is satisfied via peer NVLink read (for example, 6-link NVLink 2.0 at
   ``150 GB/s`` unidirectional theoretical, ``~120 GB/s`` measured W4A16
   P2P) instead of paying a host PCIe H2D miss (``6.5 GB/s`` PCIe Gen3 x8
   or ``12.5 GB/s`` PCIe Gen3 x16).

   For extreme Zipfian skew or single-expert hotspots (where a pure disjoint
   cache forces non-owner GPUs to repeatedly fetch the same ultra-hot expert
   over NVLink), ``replicate_top_k`` enables a hybrid policy keeping up to
   ``h`` ultra-hot experts replicated across GPUs and the remaining
   ``sum(C_g) - G * h`` slots disjoint. Eviction follows a strict, tie-free
   deterministic total order that always reclaims stale duplicate copies
   before evicting any unique cluster-wide expert.

   Scope note: static TP-sharded hot tiers already shard each expert across
   GPUs without weight duplication. This coordinator targets unsharded
   full-expert per-GPU dynamic cold caches (data-parallel, expert-parallel,
   or per-GPU persistent LFU/LRU slot pools).

2. :func:`plan_physical_block_split`:
   Partitions standard or looped / weight-tied models across homogeneous or
   heterogeneous GPUs by *unique physical block footprint* (counting tied
   weight blocks once, while charging per-execution dynamic KV/recurrence
   state to the owning GPU). Supports explicit per-block loop multiplicity
   (``exec_counts`` / ``PhysicalBlockSpec.exec_count``), weighted loop-crossing
   accounting, and a per-GPU dynamic compute-buffer budget model
   (``base_compute_bytes + split_compute_bytes * boundary_splits`` plus
   per-block ``compute_bytes`` with ``loop_compute_factor`` amplification) to
   avoid loop-core compute-buffer OOM cliffs on tight ``16 GiB`` GPUs.

3. :func:`plan_hybrid_expert_offload`:
   Clean-room single- and multi-GPU hybrid GPU+CPU expert offload planner
   solving exact 0-1 knapsack / Pareto-frontier DP maximizing GPU-resident
   ``exec_count * hit_mass`` subject to
   ``weight_bytes + dynamic_compute_bytes(splits) <= budget_bytes``, with
   PCIe/DDR4 offload latency modeling and apples-to-apples greedy density,
   naive ``all_exps=CPU``, and ``all_gpu`` baselines.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple, Union

MIN_GPUS = 2
MAX_GPUS = 8

# Interconnect reference bandwidths in SI decimal GB/s (1 GB/s = 1e9 bytes/s).
DEFAULT_NVLINK6_UNIDIR_GBPS = 150.0
DEFAULT_PCIE_GEN3_X8_GBPS = 6.5
DEFAULT_PCIE_GEN3_X16_GBPS = 12.5
DEFAULT_NVLINK6_MEASURED_GBPS = 120.2
DEFAULT_PCIE_GEN3_X8_MEASURED_GBPS = 6.1

VALID_LOCATIONS: Tuple[str, ...] = ("local", "peer_nvlink", "host_pcie")
VALID_EVICTION_POLICIES: Tuple[str, ...] = ("lfu", "lru")
VALID_ADMIT_POLICIES: Tuple[str, ...] = ("lfu_gate", "always")


def _check_positive_finite(name: str, value: float) -> float:
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return fval


def _check_nonneg_finite(name: str, value: float) -> float:
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return fval


def _check_strict_int(name: str, value: object, *, min_value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer >= {min_value}, got {value!r}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value!r}")
    return int(value)


@dataclass(frozen=True)
class InterconnectProfile:
    """Bandwidth and fixed per-transfer latency model (SI decimal GB/s)."""

    name: str
    nvlink_unidir_gbps: float = DEFAULT_NVLINK6_UNIDIR_GBPS
    pcie_h2d_gbps: float = DEFAULT_PCIE_GEN3_X8_GBPS
    nvlink_latency_us: float = 0.0
    pcie_latency_us: float = 0.0

    def __post_init__(self) -> None:
        _check_positive_finite("nvlink_unidir_gbps", self.nvlink_unidir_gbps)
        _check_positive_finite("pcie_h2d_gbps", self.pcie_h2d_gbps)
        _check_nonneg_finite("nvlink_latency_us", self.nvlink_latency_us)
        _check_nonneg_finite("pcie_latency_us", self.pcie_latency_us)

    @property
    def bandwidth_ratio(self) -> float:
        """Ratio ``nvlink_unidir_gbps / pcie_h2d_gbps``."""
        return self.nvlink_unidir_gbps / self.pcie_h2d_gbps

    def transfer_time_us(self, num_bytes: int, location: str) -> float:
        """Estimated transfer time in microseconds for ``num_bytes`` from ``location``."""
        nb = int(num_bytes)
        if nb < 0:
            raise ValueError(f"num_bytes must be >= 0, got {num_bytes!r}")
        if location == "local":
            return 0.0
        if location == "peer_nvlink":
            if nb == 0:
                return 0.0
            return self.nvlink_latency_us + (nb / (self.nvlink_unidir_gbps * 1e3))
        if location == "host_pcie":
            if nb == 0:
                return 0.0
            return self.pcie_latency_us + (nb / (self.pcie_h2d_gbps * 1e3))
        raise ValueError(
            f"Unsupported location={location!r}; expected one of {VALID_LOCATIONS}"
        )

    def replication_breakeven_ratio(self, num_gpus: int = 2) -> float:
        """Minimum ``p_hot / p_warm`` ratio where replicating a hot expert beats
        retaining a disjoint warm expert across ``num_gpus`` GPUs.

        Derived by equating the NVLink read time saved on non-owner GPUs
        (``p_hot / bw_nv``) to the net PCIe penalty incurred when displacing
        one disjoint warm expert (``p_warm * (G / bw_pcie - (G - 1) / bw_nv)``).
        """
        g = int(num_gpus)
        if not (MIN_GPUS <= g <= MAX_GPUS):
            raise ValueError(
                f"num_gpus must be in [{MIN_GPUS}, {MAX_GPUS}], got {num_gpus!r}"
            )
        return g * self.bandwidth_ratio - (g - 1)


PROFILE_NVLINK6_PCIE_GEN3_X8 = InterconnectProfile(
    name="nvlink6_150_pcie_gen3_x8_6p5",
    nvlink_unidir_gbps=DEFAULT_NVLINK6_UNIDIR_GBPS,
    pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X8_GBPS,
)
PROFILE_NVLINK6_PCIE_GEN3_X16 = InterconnectProfile(
    name="nvlink6_150_pcie_gen3_x16_12p5",
    nvlink_unidir_gbps=DEFAULT_NVLINK6_UNIDIR_GBPS,
    pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X16_GBPS,
)
PROFILE_NVLINK6_MEASURED_X8 = InterconnectProfile(
    name="nvlink6_120p2_pcie_gen3_x8_6p1",
    nvlink_unidir_gbps=DEFAULT_NVLINK6_MEASURED_GBPS,
    pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X8_MEASURED_GBPS,
)


@dataclass(frozen=True)
class AccessDecision:
    """Outcome of a single ``(gpu_id, expert_id)`` cache lookup/update."""

    gpu_id: int
    expert_id: int
    location: str  # "local" | "peer_nvlink" | "host_pcie"
    source_gpu: Optional[int]  # gpu_id for local, peer rank for peer_nvlink, None for host
    cached_after: bool
    slot_index: Optional[int]
    evicted_expert: Optional[int]
    evicted_was_duplicate: bool
    replicated_copy: bool
    transfer_bytes: int
    transfer_time_us: float


@dataclass(frozen=True)
class CacheTransferStats:
    """Exact hit/miss, eviction, byte, and latency counters."""

    num_gpus: int
    expert_bytes: int
    interconnect: InterconnectProfile
    total_accesses: int
    local_hits: int
    peer_nvlink_hits: int
    host_pcie_misses: int
    evictions_total: int
    evictions_duplicate: int
    evictions_unique: int
    host_admissions: int
    replications_performed: int
    nvlink_bytes: int
    pcie_bytes: int
    nvlink_time_us: float
    pcie_time_us: float
    per_gpu_local_hits: Tuple[int, ...]
    per_gpu_peer_hits: Tuple[int, ...]
    per_gpu_pcie_misses: Tuple[int, ...]
    per_gpu_nvlink_rx_bytes: Tuple[int, ...]
    per_gpu_nvlink_tx_bytes: Tuple[int, ...]
    per_gpu_pcie_bytes: Tuple[int, ...]

    @property
    def total_time_us(self) -> float:
        return self.nvlink_time_us + self.pcie_time_us

    @property
    def total_transfer_bytes(self) -> int:
        return self.nvlink_bytes + self.pcie_bytes

    @property
    def local_hit_rate(self) -> float:
        return self.local_hits / self.total_accesses if self.total_accesses else 0.0

    @property
    def peer_hit_rate(self) -> float:
        return self.peer_nvlink_hits / self.total_accesses if self.total_accesses else 0.0

    @property
    def gpu_hit_rate(self) -> float:
        return (
            (self.local_hits + self.peer_nvlink_hits) / self.total_accesses
            if self.total_accesses
            else 0.0
        )

    @property
    def pcie_miss_rate(self) -> float:
        return self.host_pcie_misses / self.total_accesses if self.total_accesses else 0.0

    def estimated_time_us(
        self,
        *,
        nvlink_unidir_gbps: float = DEFAULT_NVLINK6_UNIDIR_GBPS,
        pcie_h2d_gbps: float = DEFAULT_PCIE_GEN3_X8_GBPS,
        nvlink_latency_us: float = 0.0,
        pcie_latency_us: float = 0.0,
    ) -> float:
        """Re-price recorded transfer counts/bytes under arbitrary link rates."""
        bwn = _check_positive_finite("nvlink_unidir_gbps", nvlink_unidir_gbps)
        bwp = _check_positive_finite("pcie_h2d_gbps", pcie_h2d_gbps)
        ln = _check_nonneg_finite("nvlink_latency_us", nvlink_latency_us)
        lp = _check_nonneg_finite("pcie_latency_us", pcie_latency_us)
        nv_t = self.peer_nvlink_hits * ln + (self.nvlink_bytes / (bwn * 1e3))
        pc_t = self.host_pcie_misses * lp + (self.pcie_bytes / (bwp * 1e3))
        return nv_t + pc_t

    def summary_dict(self) -> Dict[str, object]:
        """Return a JSON-serializable summary including x8 and x16 time estimates."""
        return {
            "total_accesses": self.total_accesses,
            "local_hits": self.local_hits,
            "peer_nvlink_hits": self.peer_nvlink_hits,
            "host_pcie_misses": self.host_pcie_misses,
            "local_hit_rate": round(self.local_hit_rate, 6),
            "peer_hit_rate": round(self.peer_hit_rate, 6),
            "gpu_hit_rate": round(self.gpu_hit_rate, 6),
            "pcie_miss_rate": round(self.pcie_miss_rate, 6),
            "evictions_total": self.evictions_total,
            "evictions_duplicate": self.evictions_duplicate,
            "evictions_unique": self.evictions_unique,
            "host_admissions": self.host_admissions,
            "replications_performed": self.replications_performed,
            "nvlink_bytes": self.nvlink_bytes,
            "pcie_bytes": self.pcie_bytes,
            "configured_time_us": round(self.total_time_us, 3),
            "time_us_nv6_pcie_x8": round(
                self.estimated_time_us(
                    nvlink_unidir_gbps=DEFAULT_NVLINK6_UNIDIR_GBPS,
                    pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X8_GBPS,
                ),
                3,
            ),
            "time_us_nv6_pcie_x16": round(
                self.estimated_time_us(
                    nvlink_unidir_gbps=DEFAULT_NVLINK6_UNIDIR_GBPS,
                    pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X16_GBPS,
                ),
                3,
            ),
        }


class DisjointPeerExpertCache:
    """Coordinated multi-GPU (``2..8``) disjoint / hybrid peer-NVLink expert cache.

    Tracks exact per-slot ownership (compatible with fixed-address GPU slot
    tables) plus a reverse ownership directory mapping every ``expert_id`` to
    its current resident GPU set.

    Parameters
    ----------
    num_gpus:
        Number of GPUs participating in the NVLink domain (``2 <= num_gpus <= 8``).
    slots_per_gpu:
        Uniform integer slot capacity per GPU, or a sequence of length ``num_gpus``
        for heterogeneous slot budgets. Every GPU capacity must be ``>= 0``.
    num_experts:
        Total logical experts indexed ``0 .. num_experts - 1``.
    expert_bytes:
        Serialized weight slab size in bytes for one expert (must be ``> 0``).
    replicate_top_k:
        Maximum number of globally hottest experts eligible for replication
        across multiple GPUs (``0`` enforces strict disjoint ownership across
        all dynamically admitted experts).
    eviction_policy:
        ``"lfu"`` (exponentially decayed LFU, default) or ``"lru"``.
    decay:
        Multiplicative per-step LFU decay factor in ``(0, 1]``.
    admit_policy:
        ``"lfu_gate"`` (default for LFU: admit a host miss when a free slot or
        stale duplicate exists, or when the candidate's score is at least the
        victim's score) or ``"always"`` (always admit if an unprotected slot
        exists; always used when ``eviction_policy == "lru"``).
    interconnect:
        NVLink and PCIe bandwidth/latency profile for transfer accounting.
    adjacency:
        Optional 1-hop NVLink adjacency mapping ``{gpu_id: [peer_ids...]}``.
        When ``None``, all GPUs are assumed directly connected via NVLink.
    """

    def __init__(
        self,
        *,
        num_gpus: int,
        slots_per_gpu: Union[int, Sequence[int]],
        num_experts: int,
        expert_bytes: int,
        replicate_top_k: int = 0,
        eviction_policy: str = "lfu",
        decay: float = 0.97,
        admit_policy: str = "lfu_gate",
        interconnect: InterconnectProfile = PROFILE_NVLINK6_PCIE_GEN3_X8,
        adjacency: Optional[Mapping[int, Sequence[int]]] = None,
    ) -> None:
        g = int(num_gpus)
        if not (MIN_GPUS <= g <= MAX_GPUS):
            raise ValueError(
                f"num_gpus must be in [{MIN_GPUS}, {MAX_GPUS}], got {num_gpus!r}"
            )
        if isinstance(slots_per_gpu, int):
            if slots_per_gpu < 0:
                raise ValueError(f"slots_per_gpu must be >= 0, got {slots_per_gpu!r}")
            caps = tuple(int(slots_per_gpu) for _ in range(g))
        else:
            caps = tuple(int(c) for c in slots_per_gpu)
            if len(caps) != g:
                raise ValueError(
                    f"slots_per_gpu length ({len(caps)}) must equal num_gpus ({g})"
                )
            if any(c < 0 for c in caps):
                raise ValueError(f"Every slots_per_gpu entry must be >= 0, got {caps!r}")

        ne = int(num_experts)
        if ne <= 0:
            raise ValueError(f"num_experts must be >= 1, got {num_experts!r}")
        eb = int(expert_bytes)
        if eb <= 0:
            raise ValueError(f"expert_bytes must be > 0, got {expert_bytes!r}")

        rk = int(replicate_top_k)
        min_cap = min(caps)
        if rk < 0 or rk > min_cap:
            raise ValueError(
                f"replicate_top_k ({rk}) must be in [0, min(slots_per_gpu)={min_cap}]"
            )

        if eviction_policy not in VALID_EVICTION_POLICIES:
            raise ValueError(
                f"Unsupported eviction_policy={eviction_policy!r}; "
                f"expected one of {VALID_EVICTION_POLICIES}"
            )
        if admit_policy not in VALID_ADMIT_POLICIES:
            raise ValueError(
                f"Unsupported admit_policy={admit_policy!r}; "
                f"expected one of {VALID_ADMIT_POLICIES}"
            )
        d = float(decay)
        if not math.isfinite(d) or not (0.0 < d <= 1.0):
            raise ValueError(f"decay must be in (0, 1], got {decay!r}")

        adj_sets: Tuple[FrozenSet[int], ...]
        if adjacency is None:
            adj_sets = tuple(
                frozenset(p for p in range(g) if p != r) for r in range(g)
            )
        else:
            built: List[FrozenSet[int]] = []
            for r in range(g):
                if r not in adjacency:
                    raise ValueError(f"adjacency mapping missing gpu_id {r}")
                nbrs: Set[int] = set()
                for p_raw in adjacency[r]:
                    p = int(p_raw)
                    if not (0 <= p < g):
                        raise ValueError(
                            f"adjacency[{r}] contains out-of-range peer {p}"
                        )
                    if p != r:
                        nbrs.add(p)
                built.append(frozenset(nbrs))
            adj_sets = tuple(built)

        self.num_gpus: int = g
        self.capacities: Tuple[int, ...] = caps
        self.num_experts: int = ne
        self.expert_bytes: int = eb
        self.replicate_top_k: int = rk
        self.eviction_policy: str = eviction_policy
        self.decay: float = d
        self.admit_policy: str = "always" if eviction_policy == "lru" else admit_policy
        self.interconnect: InterconnectProfile = interconnect
        self.adjacency: Tuple[FrozenSet[int], ...] = adj_sets

        # Per-GPU fixed slot tables and expert -> slot maps.
        self._slot_owners: List[List[int]] = [[-1] * c for c in caps]
        self._gpu_to_slots: List[Dict[int, int]] = [{} for _ in range(g)]
        # Reverse ownership directory: expert_id -> set of resident GPU ranks.
        self._directory: List[Set[int]] = [set() for _ in range(ne)]

        # Frequency & recency tracking (global cluster clock + monotone access seq).
        self._step: int = 0
        self._access_seq: int = 0
        self._scores: List[float] = [0.0] * ne
        self._last_seen: List[int] = [0] * ne
        self._active_top_rep: Set[int] = set()
        self._seeded_duplicates: bool = False

        # Exact transfer & eviction counters.
        self.reset_stats()

    def _validate_gpu(self, gpu_id: int) -> int:
        g = int(gpu_id)
        if not (0 <= g < self.num_gpus):
            raise ValueError(
                f"gpu_id must be in [0, {self.num_gpus - 1}], got {gpu_id!r}"
            )
        return g

    def _validate_expert(self, expert_id: int) -> int:
        e = int(expert_id)
        if not (0 <= e < self.num_experts):
            raise ValueError(
                f"expert_id must be in [0, {self.num_experts - 1}], got {expert_id!r}"
            )
        return e

    @property
    def step(self) -> int:
        return self._step

    def total_capacity(self) -> int:
        return sum(self.capacities)

    def total_used_slots(self) -> int:
        return sum(len(m) for m in self._gpu_to_slots)

    def unique_cached_experts(self) -> int:
        return sum(1 for h in self._directory if h)

    def duplicate_slot_count(self) -> int:
        return sum(len(h) - 1 for h in self._directory if len(h) > 1)

    def holders(self, expert_id: int) -> FrozenSet[int]:
        """Return all GPU ranks currently holding ``expert_id``."""
        e = self._validate_expert(expert_id)
        return frozenset(self._directory[e])

    def peer_holds(
        self,
        expert_id: int,
        exclude_gpu: Optional[int] = None,
        *,
        direct_only: bool = True,
    ) -> Tuple[int, ...]:
        """Return sorted tuple of peer GPU IDs currently holding ``expert_id``.

        When ``exclude_gpu`` is given and ``direct_only=True``, only peers in
        ``adjacency[exclude_gpu]`` are returned.
        """
        e = self._validate_expert(expert_id)
        if exclude_gpu is None:
            return tuple(sorted(self._directory[e]))
        g = self._validate_gpu(exclude_gpu)
        if direct_only:
            allowed = self.adjacency[g]
            return tuple(sorted(p for p in self._directory[e] if p in allowed))
        return tuple(sorted(p for p in self._directory[e] if p != g))

    def gpu_resident_experts(self, gpu_id: int) -> Tuple[int, ...]:
        """Return sorted expert IDs currently resident on ``gpu_id``."""
        g = self._validate_gpu(gpu_id)
        return tuple(sorted(self._gpu_to_slots[g]))

    def gpu_slot_table(self, gpu_id: int) -> Tuple[int, ...]:
        """Return snapshot of ``slot_index -> expert_id`` (``-1`` if empty)."""
        g = self._validate_gpu(gpu_id)
        return tuple(self._slot_owners[g])

    def active_replicated_set(self) -> FrozenSet[int]:
        """Return the current set of globally hot experts eligible for replication."""
        return frozenset(self._active_top_rep)

    def reset_stats(self) -> None:
        """Zero hit/miss/byte/latency counters without clearing cached weights."""
        g = self.num_gpus
        self._total_accesses = 0
        self._local_hits = 0
        self._peer_nvlink_hits = 0
        self._host_pcie_misses = 0
        self._evictions_total = 0
        self._evictions_duplicate = 0
        self._evictions_unique = 0
        self._host_admissions = 0
        self._replications_performed = 0
        self._nvlink_bytes = 0
        self._pcie_bytes = 0
        self._nvlink_time_us = 0.0
        self._pcie_time_us = 0.0
        self._per_gpu_local_hits = [0] * g
        self._per_gpu_peer_hits = [0] * g
        self._per_gpu_pcie_misses = [0] * g
        self._per_gpu_nvlink_rx_bytes = [0] * g
        self._per_gpu_nvlink_tx_bytes = [0] * g
        self._per_gpu_pcie_bytes = [0] * g

    def stats(self) -> CacheTransferStats:
        """Return an immutable snapshot of exact transfer & hit/miss counters."""
        return CacheTransferStats(
            num_gpus=self.num_gpus,
            expert_bytes=self.expert_bytes,
            interconnect=self.interconnect,
            total_accesses=self._total_accesses,
            local_hits=self._local_hits,
            peer_nvlink_hits=self._peer_nvlink_hits,
            host_pcie_misses=self._host_pcie_misses,
            evictions_total=self._evictions_total,
            evictions_duplicate=self._evictions_duplicate,
            evictions_unique=self._evictions_unique,
            host_admissions=self._host_admissions,
            replications_performed=self._replications_performed,
            nvlink_bytes=self._nvlink_bytes,
            pcie_bytes=self._pcie_bytes,
            nvlink_time_us=self._nvlink_time_us,
            pcie_time_us=self._pcie_time_us,
            per_gpu_local_hits=tuple(self._per_gpu_local_hits),
            per_gpu_peer_hits=tuple(self._per_gpu_peer_hits),
            per_gpu_pcie_misses=tuple(self._per_gpu_pcie_misses),
            per_gpu_nvlink_rx_bytes=tuple(self._per_gpu_nvlink_rx_bytes),
            per_gpu_nvlink_tx_bytes=tuple(self._per_gpu_nvlink_tx_bytes),
            per_gpu_pcie_bytes=tuple(self._per_gpu_pcie_bytes),
        )

    def seed_resident(
        self,
        gpu_id: int,
        expert_ids: Sequence[int],
        *,
        initial_score: float = 1.0,
        allow_duplicates: bool = False,
    ) -> List[int]:
        """Pre-load initial resident experts onto ``gpu_id`` into free slots.

        Raises ``ValueError`` if ``gpu_id`` lacks free slots or if inserting a
        duplicate expert when ``replicate_top_k == 0`` and ``allow_duplicates``
        is ``False``.
        """
        g = self._validate_gpu(gpu_id)
        sc = _check_nonneg_finite("initial_score", initial_score)
        assigned_slots: List[int] = []
        for raw_e in expert_ids:
            e = self._validate_expert(raw_e)
            if e in self._gpu_to_slots[g]:
                assigned_slots.append(self._gpu_to_slots[g][e])
                continue
            if self._directory[e] and self.replicate_top_k == 0 and not allow_duplicates:
                raise ValueError(
                    f"Expert {e} already resident on {sorted(self._directory[e])}; "
                    "pass allow_duplicates=True or set replicate_top_k > 0"
                )
            free_slot = self._find_free_slot(g)
            if free_slot is None:
                raise ValueError(
                    f"GPU {g} capacity ({self.capacities[g]}) exceeded while seeding expert {e}"
                )
            if self._directory[e] and self.replicate_top_k == 0:
                self._seeded_duplicates = True
            self._slot_owners[g][free_slot] = e
            self._gpu_to_slots[g][e] = free_slot
            self._directory[e].add(g)
            self._scores[e] = max(self._scores[e], sc)
            self._access_seq += 1
            self._last_seen[e] = self._access_seq
            assigned_slots.append(free_slot)
        self._refresh_top_rep()
        return assigned_slots

    def _refresh_top_rep(self) -> None:
        if self.replicate_top_k <= 0:
            self._active_top_rep.clear()
            return
        candidates = [e for e in range(self.num_experts) if self._scores[e] > 0.0]
        candidates.sort(key=lambda e: (-self._scores[e], -self._last_seen[e], e))
        self._active_top_rep = set(candidates[: self.replicate_top_k])

    def begin_step(self) -> int:
        """Advance step counter, apply exponential LFU decay, and refresh top-k set."""
        self._step += 1
        d = self.decay
        if d < 1.0:
            scores = self._scores
            for e in range(self.num_experts):
                if scores[e] > 0.0:
                    v = scores[e] * d
                    # Flush denormals cleanly to zero for strict reproducibility.
                    scores[e] = 0.0 if v < 1e-12 else v
        self._refresh_top_rep()
        return self._step

    def _find_free_slot(self, gpu_id: int) -> Optional[int]:
        owners = self._slot_owners[gpu_id]
        for idx, owner in enumerate(owners):
            if owner < 0:
                return idx
        return None

    def _eviction_key(self, expert_id: int, slot_index: int) -> Tuple[int, float, int, int, int]:
        """Strict, tie-free deterministic total order (smallest key evicted first).

        Tier priority protects unique experts and active hot replicas:
          0: stale duplicate copy (``len(holders) > 1`` and not in ``top_rep``)
          1: unique non-``top_rep`` expert
          2: active ``top_rep`` duplicate copy
          3: sole cluster-wide copy of an active ``top_rep`` expert
        """
        is_dup = len(self._directory[expert_id]) > 1
        is_top = expert_id in self._active_top_rep
        if is_dup and not is_top:
            tier = 0
        elif not is_dup and not is_top:
            tier = 1
        elif is_dup and is_top:
            tier = 2
        else:
            tier = 3

        metric = 0.0 if self.eviction_policy == "lru" else self._scores[expert_id]
        return (tier, metric, self._last_seen[expert_id], expert_id, slot_index)

    def _select_victim(
        self,
        gpu_id: int,
        protected: Set[int],
        *,
        exclude_top_rep: bool = False,
    ) -> Optional[Tuple[int, int, bool]]:
        """Return ``(slot_index, expert_id, is_duplicate)`` or ``None``."""
        best_key: Optional[Tuple[int, float, int, int, int]] = None
        best_info: Optional[Tuple[int, int, bool]] = None
        for exp_id, slot_idx in self._gpu_to_slots[gpu_id].items():
            if exp_id in protected:
                continue
            if exclude_top_rep and exp_id in self._active_top_rep:
                continue
            key = self._eviction_key(exp_id, slot_idx)
            if best_key is None or key < best_key:
                best_key = key
                best_info = (slot_idx, exp_id, len(self._directory[exp_id]) > 1)
        return best_info

    def _choose_peer(self, gpu_id: int, peers: Tuple[int, ...]) -> int:
        """Select a 1-hop peer with lowest cumulative NVLink TX bytes, tie-broken by rank."""
        return min(peers, key=lambda p: (self._per_gpu_nvlink_tx_bytes[p], p))

    def _install_into_slot(
        self,
        gpu_id: int,
        expert_id: int,
        slot_index: int,
        evicted_expert: Optional[int],
        evicted_is_dup: bool,
        *,
        count_stats: bool,
    ) -> None:
        if evicted_expert is not None:
            del self._gpu_to_slots[gpu_id][evicted_expert]
            self._directory[evicted_expert].remove(gpu_id)
            if count_stats:
                self._evictions_total += 1
                if evicted_is_dup:
                    self._evictions_duplicate += 1
                else:
                    self._evictions_unique += 1
        self._slot_owners[gpu_id][slot_index] = expert_id
        self._gpu_to_slots[gpu_id][expert_id] = slot_index
        self._directory[expert_id].add(gpu_id)

    def _try_admit(
        self,
        gpu_id: int,
        expert_id: int,
        protected: Set[int],
        *,
        is_replication: bool,
        count_stats: bool,
    ) -> Tuple[bool, Optional[int], Optional[int], bool]:
        """Try admitting ``expert_id`` into ``gpu_id``.

        Returns ``(admitted, slot_index, evicted_expert, evicted_was_duplicate)``.
        """
        if self.capacities[gpu_id] == 0:
            return (False, None, None, False)
        if expert_id in self._gpu_to_slots[gpu_id]:
            return (True, self._gpu_to_slots[gpu_id][expert_id], None, False)

        free_slot = self._find_free_slot(gpu_id)
        if free_slot is not None:
            self._install_into_slot(
                gpu_id, expert_id, free_slot, None, False, count_stats=count_stats
            )
            return (True, free_slot, None, False)

        victim = self._select_victim(
            gpu_id, protected, exclude_top_rep=is_replication
        )
        if victim is None:
            return (False, None, None, False)
        v_slot, v_exp, v_is_dup = victim
        v_stale_dup = v_is_dup and (v_exp not in self._active_top_rep)

        if is_replication:
            # Hot top-k replication displaces either a stale duplicate or a non-top-k slot.
            self._install_into_slot(
                gpu_id, expert_id, v_slot, v_exp, v_is_dup, count_stats=count_stats
            )
            return (True, v_slot, v_exp, v_is_dup)

        if self.admit_policy == "lfu_gate" and not v_stale_dup:
            # Never displace a hot top-k unique slot with a strictly colder candidate.
            if v_exp in self._active_top_rep and self._scores[expert_id] < self._scores[v_exp]:
                return (False, None, None, False)
            if self._scores[expert_id] < self._scores[v_exp]:
                return (False, None, None, False)

        self._install_into_slot(
            gpu_id, expert_id, v_slot, v_exp, v_is_dup, count_stats=count_stats
        )
        return (True, v_slot, v_exp, v_is_dup)

    def access(
        self,
        gpu_id: int,
        expert_id: int,
        *,
        protected: Optional[Sequence[int]] = None,
        count_stats: bool = True,
        allow_admission: bool = True,
        refresh_top_rep: bool = False,
    ) -> AccessDecision:
        """Lookup ``expert_id`` for ``gpu_id``, updating ownership and accounting."""
        g = self._validate_gpu(gpu_id)
        e = self._validate_expert(expert_id)
        prot: Set[int] = {e}
        if protected is not None:
            for pe in protected:
                prot.add(int(pe))

        self._access_seq += 1
        self._scores[e] += 1.0
        self._last_seen[e] = self._access_seq
        if refresh_top_rep and self.replicate_top_k > 0:
            self._refresh_top_rep()

        if count_stats:
            self._total_accesses += 1

        # 1. Local HBM hit (zero wire transfer).
        local_slot = self._gpu_to_slots[g].get(e)
        if local_slot is not None:
            if count_stats:
                self._local_hits += 1
                self._per_gpu_local_hits[g] += 1
            return AccessDecision(
                gpu_id=g,
                expert_id=e,
                location="local",
                source_gpu=g,
                cached_after=True,
                slot_index=local_slot,
                evicted_expert=None,
                evicted_was_duplicate=False,
                replicated_copy=False,
                transfer_bytes=0,
                transfer_time_us=0.0,
            )

        # 2. Direct NVLink peer hit (disjoint peer read; replicate ONLY if in top-k).
        peers = self.peer_holds(e, exclude_gpu=g, direct_only=True)
        if peers:
            src = self._choose_peer(g, peers)
            t_us = self.interconnect.transfer_time_us(self.expert_bytes, "peer_nvlink")
            if count_stats:
                self._peer_nvlink_hits += 1
                self._per_gpu_peer_hits[g] += 1
                self._nvlink_bytes += self.expert_bytes
                self._nvlink_time_us += t_us
                self._per_gpu_nvlink_rx_bytes[g] += self.expert_bytes
                self._per_gpu_nvlink_tx_bytes[src] += self.expert_bytes

            admitted = False
            slot_idx: Optional[int] = None
            ev_exp: Optional[int] = None
            ev_dup = False
            if allow_admission and self.replicate_top_k > 0 and e in self._active_top_rep:
                admitted, slot_idx, ev_exp, ev_dup = self._try_admit(
                    g, e, prot, is_replication=True, count_stats=count_stats
                )
                if admitted and count_stats:
                    self._replications_performed += 1

            return AccessDecision(
                gpu_id=g,
                expert_id=e,
                location="peer_nvlink",
                source_gpu=src,
                cached_after=admitted,
                slot_index=slot_idx,
                evicted_expert=ev_exp,
                evicted_was_duplicate=ev_dup,
                replicated_copy=admitted,
                transfer_bytes=self.expert_bytes,
                transfer_time_us=t_us,
            )

        # 3. Host PCIe miss.
        t_us = self.interconnect.transfer_time_us(self.expert_bytes, "host_pcie")
        if count_stats:
            self._host_pcie_misses += 1
            self._per_gpu_pcie_misses[g] += 1
            self._pcie_bytes += self.expert_bytes
            self._pcie_time_us += t_us
            self._per_gpu_pcie_bytes[g] += self.expert_bytes

        admitted = False
        slot_idx = None
        ev_exp = None
        ev_dup = False
        # In strict disjoint mode with partial adjacency (e.g. 8-GPU cube-mesh),
        # refuse duplicating an expert already cached on a non-adjacent rank
        # unless replicate_top_k > 0.
        can_admit = allow_admission and (
            self.replicate_top_k > 0 or not self._directory[e]
        )
        if can_admit:
            admitted, slot_idx, ev_exp, ev_dup = self._try_admit(
                g, e, prot, is_replication=False, count_stats=count_stats
            )
            if admitted and count_stats:
                self._host_admissions += 1

        return AccessDecision(
            gpu_id=g,
            expert_id=e,
            location="host_pcie",
            source_gpu=None,
            cached_after=admitted,
            slot_index=slot_idx,
            evicted_expert=ev_exp,
            evicted_was_duplicate=ev_dup,
            replicated_copy=False,
            transfer_bytes=self.expert_bytes,
            transfer_time_us=t_us,
        )

    def access_step(
        self,
        per_gpu_experts: Sequence[Sequence[int]],
        *,
        coalesce_same_step: bool = True,
        balance_gpu_order: bool = True,
        deduplicate_per_gpu: bool = True,
        count_stats: bool = True,
        advance_step: bool = True,
    ) -> List[AccessDecision]:
        """Process one forward step across all ``num_gpus`` GPUs.

        Parameters
        ----------
        per_gpu_experts:
            Sequence of length ``num_gpus`` listing expert IDs requested on
            each GPU during this step/layer.
        coalesce_same_step:
            When ``True`` (default), GPUs are processed sequentially in a
            rotated order so when two GPUs request the same uncached expert in
            one step, the first GPU performs a single host PCIe H2D fetch and
            the peer reads it over NVLink instead of duplicating PCIe traffic.
            When ``False``, lookup tiers are resolved against the pre-step
            residency snapshot (modeling independent async workers), while
            still enforcing disjointness on newly admitted misses when
            ``replicate_top_k == 0``.
        balance_gpu_order:
            When ``True``, rotates the starting GPU by ``(step % num_gpus)`` so
            correlated-batch PCIe misses distribute evenly across all GPUs.
        deduplicate_per_gpu:
            When ``True`` (default), deduplicates each GPU's request list in
            sorted order (an expert weight slab is fetched at most once per
            GPU per layer step).
        """
        if len(per_gpu_experts) != self.num_gpus:
            raise ValueError(
                f"per_gpu_experts length ({len(per_gpu_experts)}) must equal "
                f"num_gpus ({self.num_gpus})"
            )
        if advance_step:
            self.begin_step()

        norm_reqs: List[List[int]] = []
        for req in per_gpu_experts:
            if deduplicate_per_gpu:
                norm_reqs.append(sorted({self._validate_expert(e) for e in req}))
            else:
                norm_reqs.append([self._validate_expert(e) for e in req])

        start_g = (self._step % self.num_gpus) if balance_gpu_order else 0
        gpu_order = [(start_g + i) % self.num_gpus for i in range(self.num_gpus)]
        decisions: List[AccessDecision] = []

        if coalesce_same_step:
            for g in gpu_order:
                req = norm_reqs[g]
                for e in req:
                    decisions.append(
                        self.access(g, e, protected=req, count_stats=count_stats)
                    )
            return decisions

        # Non-coalesced simultaneous snapshot lookup mode.
        snap_gpu = [set(self._gpu_to_slots[g]) for g in range(self.num_gpus)]
        snap_dir = [set(self._directory[e]) for e in range(self.num_experts)]

        pending_admits: List[Tuple[int, int, bool, List[int]]] = []
        for g in gpu_order:
            req = norm_reqs[g]
            for e in req:
                self._access_seq += 1
                self._scores[e] += 1.0
                self._last_seen[e] = self._access_seq
                if count_stats:
                    self._total_accesses += 1

                if e in snap_gpu[g]:
                    if count_stats:
                        self._local_hits += 1
                        self._per_gpu_local_hits[g] += 1
                    decisions.append(
                        AccessDecision(
                            gpu_id=g,
                            expert_id=e,
                            location="local",
                            source_gpu=g,
                            cached_after=True,
                            slot_index=self._gpu_to_slots[g][e],
                            evicted_expert=None,
                            evicted_was_duplicate=False,
                            replicated_copy=False,
                            transfer_bytes=0,
                            transfer_time_us=0.0,
                        )
                    )
                else:
                    peers = tuple(sorted(p for p in snap_dir[e] if p in self.adjacency[g]))
                    if peers:
                        src = self._choose_peer(g, peers)
                        t_us = self.interconnect.transfer_time_us(
                            self.expert_bytes, "peer_nvlink"
                        )
                        if count_stats:
                            self._peer_nvlink_hits += 1
                            self._per_gpu_peer_hits[g] += 1
                            self._nvlink_bytes += self.expert_bytes
                            self._nvlink_time_us += t_us
                            self._per_gpu_nvlink_rx_bytes[g] += self.expert_bytes
                            self._per_gpu_nvlink_tx_bytes[src] += self.expert_bytes
                        want_rep = self.replicate_top_k > 0 and e in self._active_top_rep
                        if want_rep:
                            pending_admits.append((g, e, True, req))
                        decisions.append(
                            AccessDecision(
                                gpu_id=g,
                                expert_id=e,
                                location="peer_nvlink",
                                source_gpu=src,
                                cached_after=False,
                                slot_index=None,
                                evicted_expert=None,
                                evicted_was_duplicate=False,
                                replicated_copy=False,
                                transfer_bytes=self.expert_bytes,
                                transfer_time_us=t_us,
                            )
                        )
                    else:
                        t_us = self.interconnect.transfer_time_us(
                            self.expert_bytes, "host_pcie"
                        )
                        if count_stats:
                            self._host_pcie_misses += 1
                            self._per_gpu_pcie_misses[g] += 1
                            self._pcie_bytes += self.expert_bytes
                            self._pcie_time_us += t_us
                            self._per_gpu_pcie_bytes[g] += self.expert_bytes
                        pending_admits.append((g, e, False, req))
                        decisions.append(
                            AccessDecision(
                                gpu_id=g,
                                expert_id=e,
                                location="host_pcie",
                                source_gpu=None,
                                cached_after=False,
                                slot_index=None,
                                evicted_expert=None,
                                evicted_was_duplicate=False,
                                replicated_copy=False,
                                transfer_bytes=self.expert_bytes,
                                transfer_time_us=t_us,
                            )
                        )

        # Apply deferred admissions while respecting strict disjointness.
        admit_results: Dict[Tuple[int, int], Tuple[bool, Optional[int], Optional[int], bool, bool]] = {}
        for g, e, is_rep, req in pending_admits:
            if (g, e) in admit_results:
                continue
            if not is_rep and self.replicate_top_k == 0 and self._directory[e]:
                continue
            ok, s_idx, ev_e, ev_d = self._try_admit(
                g, e, set(req), is_replication=is_rep, count_stats=count_stats
            )
            if ok and count_stats:
                if is_rep:
                    self._replications_performed += 1
                else:
                    self._host_admissions += 1
            admit_results[(g, e)] = (ok, s_idx, ev_e, ev_d, is_rep and ok)

        if admit_results:
            updated: List[AccessDecision] = []
            applied: Set[Tuple[int, int]] = set()
            for dec in decisions:
                key = (dec.gpu_id, dec.expert_id)
                if dec.location != "local" and key in admit_results and key not in applied:
                    applied.add(key)
                    ok, s_idx, ev_e, ev_d, rep_ok = admit_results[key]
                    updated.append(
                        AccessDecision(
                            gpu_id=dec.gpu_id,
                            expert_id=dec.expert_id,
                            location=dec.location,
                            source_gpu=dec.source_gpu,
                            cached_after=ok,
                            slot_index=s_idx,
                            evicted_expert=ev_e,
                            evicted_was_duplicate=ev_d,
                            replicated_copy=rep_ok,
                            transfer_bytes=dec.transfer_bytes,
                            transfer_time_us=dec.transfer_time_us,
                        )
                    )
                else:
                    updated.append(dec)
            decisions = updated

        return decisions

    def verify_invariants(self, *, check_disjoint: bool = True) -> None:
        """Assert capacity conservation, directory bijections, and disjointness."""
        total_slots = 0
        for g in range(self.num_gpus):
            cap = self.capacities[g]
            owners = self._slot_owners[g]
            mapping = self._gpu_to_slots[g]
            assert len(owners) == cap, f"GPU {g}: slot table len {len(owners)} != {cap}"
            assert len(mapping) <= cap, f"GPU {g}: used {len(mapping)} > cap {cap}"

            seen_in_table: Set[int] = set()
            for s_idx, owner in enumerate(owners):
                if owner >= 0:
                    assert 0 <= owner < self.num_experts, f"Invalid expert {owner}"
                    assert owner not in seen_in_table, (
                        f"GPU {g}: duplicate expert {owner} in local slot table"
                    )
                    seen_in_table.add(owner)
                    assert mapping.get(owner) == s_idx, (
                        f"GPU {g}: slot table mismatch for expert {owner}"
                    )
                    assert g in self._directory[owner], (
                        f"Directory missing GPU {g} for resident expert {owner}"
                    )
            assert len(seen_in_table) == len(mapping), (
                f"GPU {g}: mapping len {len(mapping)} != table occupied {len(seen_in_table)}"
            )
            total_slots += len(mapping)

        dir_total = 0
        for e in range(self.num_experts):
            holders = self._directory[e]
            dir_total += len(holders)
            for g in holders:
                assert 0 <= g < self.num_gpus, f"Directory invalid GPU {g}"
                assert e in self._gpu_to_slots[g], (
                    f"Stale directory entry: expert {e} not in GPU {g}"
                )
            if check_disjoint and self.replicate_top_k == 0 and not self._seeded_duplicates:
                assert len(holders) <= 1, (
                    f"Disjointness violated: expert {e} cached on {sorted(holders)}"
                )

        assert dir_total == total_slots, (
            f"Directory total {dir_total} != sum(gpu used slots) {total_slots}"
        )
        assert (
            self.unique_cached_experts() + self.duplicate_slot_count() == total_slots
        ), "unique + duplicate != total_used_slots"
        assert total_slots <= self.total_capacity(), "Total capacity exceeded"


def recommend_replicate_top_k(
    expert_weights: Sequence[float],
    *,
    slots_per_gpu: int,
    num_gpus: int = 2,
    interconnect: InterconnectProfile = PROFILE_NVLINK6_PCIE_GEN3_X8,
    expert_bytes: int = 1,
) -> Tuple[int, float]:
    """Analytically select optimal ``replicate_top_k`` in ``[0, slots_per_gpu]``.

    Given non-negative per-expert routing weights/probabilities, evaluates the
    exact expected per-access wire latency (in microseconds) under equal-VRAM
    hybrid placement (``h`` replicated across all ``G`` GPUs + ``G*(C - h)``
    disjoint across GPUs) and returns ``(best_h, best_time_us)``.
    """
    g = int(num_gpus)
    if not (MIN_GPUS <= g <= MAX_GPUS):
        raise ValueError(f"num_gpus must be in [{MIN_GPUS}, {MAX_GPUS}], got {num_gpus!r}")
    c = int(slots_per_gpu)
    if c < 0:
        raise ValueError(f"slots_per_gpu must be >= 0, got {slots_per_gpu!r}")
    if not expert_weights:
        raise ValueError("expert_weights must be non-empty")

    vals = [float(w) for w in expert_weights]
    if any(not math.isfinite(v) or v < 0.0 for v in vals):
        raise ValueError("expert_weights must be finite and non-negative")
    total_w = sum(vals)
    if total_w <= 0.0:
        return (0, interconnect.transfer_time_us(expert_bytes, "host_pcie"))

    probs = sorted((v / total_w for v in vals), reverse=True)
    n_exp = len(probs)
    prefix = [0.0] * (n_exp + 1)
    for i, p in enumerate(probs):
        prefix[i + 1] = prefix[i] + p

    t_nv = interconnect.transfer_time_us(expert_bytes, "peer_nvlink")
    t_pc = interconnect.transfer_time_us(expert_bytes, "host_pcie")
    peer_frac = (g - 1) / float(g)

    best_h = 0
    best_cost = float("inf")
    max_h = min(c, n_exp)
    for h in range(max_h + 1):
        unique_cnt = min(n_exp, h + g * (c - h))
        p_rep = prefix[h]
        p_dis = prefix[unique_cnt] - p_rep
        p_miss = max(0.0, 1.0 - p_rep - p_dis)
        cost = (peer_frac * p_dis) * t_nv + p_miss * t_pc
        if cost < best_cost - 1e-15:
            best_cost = cost
            best_h = h
    return (best_h, best_cost)


@dataclass(frozen=True)
class PolicyComparisonReport:
    """Equal-VRAM A/B comparison of independent per-GPU cache vs disjoint/hybrid cache."""

    num_gpus: int
    capacities: Tuple[int, ...]
    replicate_top_k: int
    steps_evaluated: int
    warmup_steps: int
    baseline: CacheTransferStats
    coordinated: CacheTransferStats
    unique_experts_baseline: int
    unique_experts_coordinated: int
    pcie_bytes_saved: int
    pcie_reduction_pct: float
    speedup_configured: float
    speedup_pcie_x8: float
    speedup_pcie_x16: float
    invariants_ok: bool


def compare_cache_policies(
    trace: Sequence[Sequence[Sequence[int]]],
    *,
    num_experts: int,
    slots_per_gpu: Union[int, Sequence[int]],
    expert_bytes: int,
    replicate_top_k: int = 0,
    warmup_steps: int = 0,
    eviction_policy: str = "lfu",
    decay: float = 0.97,
    admit_policy: str = "lfu_gate",
    interconnect: InterconnectProfile = PROFILE_NVLINK6_PCIE_GEN3_X8,
    coalesce_same_step: bool = True,
    adjacency: Optional[Mapping[int, Sequence[int]]] = None,
) -> PolicyComparisonReport:
    """Replay ``trace`` (``[steps][num_gpus][expert_ids]``) on equal-VRAM baseline
    (independent uncoordinated per-GPU caches with zero peer sharing) versus
    :class:`DisjointPeerExpertCache`.
    """
    if not trace:
        raise ValueError("trace must be non-empty")
    num_gpus = len(trace[0])
    if not (MIN_GPUS <= num_gpus <= MAX_GPUS):
        raise ValueError(f"num_gpus must be in [{MIN_GPUS}, {MAX_GPUS}], got {num_gpus}")
    if warmup_steps < 0 or warmup_steps >= len(trace):
        raise ValueError(
            f"warmup_steps ({warmup_steps}) must be in [0, {len(trace) - 1}]"
        )

    caps = (
        tuple(int(slots_per_gpu) for _ in range(num_gpus))
        if isinstance(slots_per_gpu, int)
        else tuple(int(c) for c in slots_per_gpu)
    )

    # Independent per-GPU baseline modeled with empty NVLink adjacency and independent
    # admission (zero peer hits, full independent replication across GPUs).
    base_caches = [
        DisjointPeerExpertCache(
            num_gpus=2,
            slots_per_gpu=(caps[g], 0),
            num_experts=num_experts,
            expert_bytes=expert_bytes,
            replicate_top_k=0,
            eviction_policy=eviction_policy,
            decay=decay,
            admit_policy=admit_policy,
            interconnect=interconnect,
            adjacency={0: (), 1: ()},
        )
        for g in range(num_gpus)
    ]

    coord = DisjointPeerExpertCache(
        num_gpus=num_gpus,
        slots_per_gpu=caps,
        num_experts=num_experts,
        expert_bytes=expert_bytes,
        replicate_top_k=replicate_top_k,
        eviction_policy=eviction_policy,
        decay=decay,
        admit_policy=admit_policy,
        interconnect=interconnect,
        adjacency=adjacency,
    )

    for s_idx, step_reqs in enumerate(trace):
        if len(step_reqs) != num_gpus:
            raise ValueError(f"Step {s_idx}: expected {num_gpus} GPU request lists")
        if s_idx == warmup_steps and warmup_steps > 0:
            for bc in base_caches:
                bc.reset_stats()
            coord.reset_stats()
        count = s_idx >= warmup_steps
        for g in range(num_gpus):
            base_caches[g].begin_step()
            dedup = sorted({int(e) for e in step_reqs[g]})
            for e in dedup:
                base_caches[g].access(0, e, protected=dedup, count_stats=count)
        coord.access_step(
            step_reqs,
            coalesce_same_step=coalesce_same_step,
            count_stats=count,
        )

    coord.verify_invariants()
    for bc in base_caches:
        bc.verify_invariants()

    b_stats_list = [bc.stats() for bc in base_caches]
    b_stats = CacheTransferStats(
        num_gpus=num_gpus,
        expert_bytes=expert_bytes,
        interconnect=interconnect,
        total_accesses=sum(s.total_accesses for s in b_stats_list),
        local_hits=sum(s.local_hits for s in b_stats_list),
        peer_nvlink_hits=0,
        host_pcie_misses=sum(s.host_pcie_misses for s in b_stats_list),
        evictions_total=sum(s.evictions_total for s in b_stats_list),
        evictions_duplicate=0,
        evictions_unique=sum(s.evictions_unique for s in b_stats_list),
        host_admissions=sum(s.host_admissions for s in b_stats_list),
        replications_performed=0,
        nvlink_bytes=0,
        pcie_bytes=sum(s.pcie_bytes for s in b_stats_list),
        nvlink_time_us=0.0,
        pcie_time_us=sum(s.pcie_time_us for s in b_stats_list),
        per_gpu_local_hits=tuple(s.local_hits for s in b_stats_list),
        per_gpu_peer_hits=tuple(0 for _ in range(num_gpus)),
        per_gpu_pcie_misses=tuple(s.host_pcie_misses for s in b_stats_list),
        per_gpu_nvlink_rx_bytes=tuple(0 for _ in range(num_gpus)),
        per_gpu_nvlink_tx_bytes=tuple(0 for _ in range(num_gpus)),
        per_gpu_pcie_bytes=tuple(s.pcie_bytes for s in b_stats_list),
    )
    c_stats = coord.stats()

    base_unique: Set[int] = set()
    for bc in base_caches:
        base_unique.update(bc.gpu_resident_experts(0))

    saved_bytes = b_stats.pcie_bytes - c_stats.pcie_bytes
    red_pct = (100.0 * saved_bytes / b_stats.pcie_bytes) if b_stats.pcie_bytes else 0.0

    def _ratio(a: float, b: float) -> float:
        if b <= 0.0:
            return 1.0 if a <= 0.0 else float("inf")
        return a / b

    b_x8 = b_stats.estimated_time_us(
        nvlink_unidir_gbps=DEFAULT_NVLINK6_UNIDIR_GBPS,
        pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X8_GBPS,
    )
    c_x8 = c_stats.estimated_time_us(
        nvlink_unidir_gbps=DEFAULT_NVLINK6_UNIDIR_GBPS,
        pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X8_GBPS,
    )
    b_x16 = b_stats.estimated_time_us(
        nvlink_unidir_gbps=DEFAULT_NVLINK6_UNIDIR_GBPS,
        pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X16_GBPS,
    )
    c_x16 = c_stats.estimated_time_us(
        nvlink_unidir_gbps=DEFAULT_NVLINK6_UNIDIR_GBPS,
        pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X16_GBPS,
    )

    return PolicyComparisonReport(
        num_gpus=num_gpus,
        capacities=caps,
        replicate_top_k=replicate_top_k,
        steps_evaluated=len(trace) - warmup_steps,
        warmup_steps=warmup_steps,
        baseline=b_stats,
        coordinated=c_stats,
        unique_experts_baseline=len(base_unique),
        unique_experts_coordinated=coord.unique_cached_experts(),
        pcie_bytes_saved=saved_bytes,
        pcie_reduction_pct=red_pct,
        speedup_configured=_ratio(b_stats.total_time_us, c_stats.total_time_us),
        speedup_pcie_x8=_ratio(b_x8, c_x8),
        speedup_pcie_x16=_ratio(b_x16, c_x16),
        invariants_ok=True,
    )


# ---------------------------------------------------------------------------
# Physical-Block Layer Splitting Helper for Looped / Weight-Tied Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicalBlockSpec:
    """Unique physical weight block (may execute multiple times when weight-tied)."""

    block_id: str
    weight_bytes: int
    kv_bytes_per_exec: int = 0
    activation_bytes: int = 0
    label: str = ""
    compute_bytes: int = 0
    exec_count: int = 1
    is_loop_core: bool = False

    def __post_init__(self) -> None:
        if not self.block_id:
            raise ValueError("block_id must be a non-empty string")
        if int(self.weight_bytes) < 0:
            raise ValueError(f"weight_bytes must be >= 0, got {self.weight_bytes!r}")
        if int(self.kv_bytes_per_exec) < 0:
            raise ValueError(
                f"kv_bytes_per_exec must be >= 0, got {self.kv_bytes_per_exec!r}"
            )
        if int(self.activation_bytes) < 0:
            raise ValueError(
                f"activation_bytes must be >= 0, got {self.activation_bytes!r}"
            )
        _check_strict_int("compute_bytes", self.compute_bytes, min_value=0)
        _check_strict_int("exec_count", self.exec_count, min_value=1)


@dataclass(frozen=True)
class GpuBlockAssignment:
    """Memory-accounted physical block assignment for one GPU."""

    gpu_id: int
    budget_bytes: int
    reserved_bytes: int
    block_ids: Tuple[str, ...]
    logical_exec_count: int
    weight_bytes: int
    kv_bytes: int
    peak_activation_bytes: int
    total_used_bytes: int
    headroom_bytes: int
    utilization: float
    compute_bytes: int = 0
    boundary_splits: int = 0
    logical_segments: int = 0

    @property
    def total_bytes(self) -> int:
        """Alias for ``total_used_bytes`` (reserved + weight + kv + activation + compute)."""
        return self.total_used_bytes


@dataclass(frozen=True)
class NaiveLogicalSplitBaseline:
    """What a naive equal-logical-layer split would consume on the same model."""

    gpu_logical_counts: Tuple[int, ...]
    gpu_weight_bytes: Tuple[int, ...]
    gpu_kv_bytes: Tuple[int, ...]
    gpu_total_used_bytes: Tuple[int, ...]
    duplicated_weight_bytes: int
    would_oom: bool
    oom_gpus: Tuple[int, ...]
    gpu_compute_bytes: Tuple[int, ...] = ()


@dataclass(frozen=True)
class PhysicalBlockSplitPlan:
    """Full split plan deduplicating looped / weight-tied physical blocks."""

    assignments: Tuple[GpuBlockAssignment, ...]
    block_to_gpu: Dict[str, int]
    logical_layer_gpus: Tuple[int, ...]
    unique_block_count: int
    logical_layer_count: int
    total_unique_weight_bytes: int
    total_kv_bytes: int
    cross_gpu_transitions: int
    max_utilization: float
    fits: bool
    overflow_gpus: Tuple[int, ...]
    naive_logical: NaiveLogicalSplitBaseline
    weight_bytes_saved_vs_naive: int
    total_compute_bytes: int = 0
    physical_splits: int = 0
    logical_splits: int = 0
    weighted_crossings: int = 0
    graph_segments: int = 0

    @property
    def per_gpu_weight_bytes(self) -> Tuple[int, ...]:
        return tuple(a.weight_bytes for a in self.assignments)

    @property
    def per_gpu_compute_bytes(self) -> Tuple[int, ...]:
        return tuple(a.compute_bytes for a in self.assignments)

    @property
    def per_gpu_total_bytes(self) -> Tuple[int, ...]:
        return tuple(a.total_used_bytes for a in self.assignments)

    @property
    def per_gpu_headroom_bytes(self) -> Tuple[int, ...]:
        return tuple(a.headroom_bytes for a in self.assignments)

    @property
    def per_gpu_boundary_splits(self) -> Tuple[int, ...]:
        return tuple(a.boundary_splits for a in self.assignments)


def _count_transitions(seq: Sequence[int]) -> int:
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)


def _count_segments_per_gpu(seq: Sequence[int], num_gpus: int) -> Tuple[int, ...]:
    counts = [0] * num_gpus
    prev: Optional[int] = None
    for g in seq:
        if g != prev:
            counts[g] += 1
            prev = g
    return tuple(counts)


def _synthesize_loop_execution_order(
    block_ids: Sequence[str],
    counts: Sequence[int],
) -> Tuple[str, ...]:
    """Expand physical blocks with per-block ``exec_count >= 1`` into a
    canonical unrolled logical sequence preserving exact execution frequencies
    and contiguous loop-core recurrence edges.

    - A maximal contiguous run where all counts are divisible by ``m = min > 1``
      is expanded recursively and repeated ``m`` times (handling both flat
      ``prelude + core * L + coda`` loops and nested divisible loops).
    - Non-divisible heterogeneous runs peel active passes while preserving
      first-appearance block order and exact per-block counts.
    """
    n = len(block_ids)
    if n == 0:
        return ()

    def _expand(ids_slice: Sequence[str], cnt_slice: Sequence[int]) -> List[str]:
        out: List[str] = []
        i = 0
        m_len = len(ids_slice)
        while i < m_len:
            if cnt_slice[i] == 1:
                out.append(ids_slice[i])
                i += 1
                continue
            j = i
            min_c = cnt_slice[i]
            while j < m_len and cnt_slice[j] > 1:
                if cnt_slice[j] < min_c:
                    min_c = cnt_slice[j]
                j += 1
            sub_ids = ids_slice[i:j]
            sub_cnt = cnt_slice[i:j]
            if all(c % min_c == 0 for c in sub_cnt):
                unit = _expand(sub_ids, [c // min_c for c in sub_cnt])
                out.extend(unit * min_c)
            else:
                rem = list(sub_cnt)
                while True:
                    progressed = False
                    for k, bid in enumerate(sub_ids):
                        if rem[k] > 0:
                            out.append(bid)
                            rem[k] -= 1
                            progressed = True
                    if not progressed:
                        break
            i = j
        return out

    return tuple(_expand(block_ids, counts))


def _resolve_base_compute(
    base_compute_bytes: Union[int, Sequence[int]],
    num_gpus: int,
) -> Tuple[int, ...]:
    if isinstance(base_compute_bytes, (int, bool)):
        val = _check_strict_int("base_compute_bytes", base_compute_bytes, min_value=0)
        return tuple(val for _ in range(num_gpus))
    vals = tuple(
        _check_strict_int("base_compute_bytes element", v, min_value=0)
        for v in base_compute_bytes
    )
    if len(vals) != num_gpus:
        raise ValueError(
            f"base_compute_bytes length ({len(vals)}) != num_gpus ({num_gpus})"
        )
    return vals


def _resolve_exec_order_and_counts(
    blocks: Sequence[PhysicalBlockSpec],
    spec_map: Mapping[str, PhysicalBlockSpec],
    execution_order: Optional[Sequence[str]],
    exec_counts: Optional[Union[Sequence[int], Mapping[str, int]]],
) -> Tuple[Tuple[str, ...], Dict[str, int]]:
    explicit_counts: Optional[Dict[str, int]] = None
    if exec_counts is not None:
        if isinstance(exec_counts, Mapping):
            explicit_counts = {}
            for raw_k, raw_v in exec_counts.items():
                k = str(raw_k)
                if k not in spec_map:
                    raise ValueError(f"exec_counts references unknown block_id={k!r}")
                explicit_counts[k] = _check_strict_int(
                    f"exec_counts[{k!r}]", raw_v, min_value=1
                )
            for b in blocks:
                if b.block_id not in explicit_counts:
                    explicit_counts[b.block_id] = b.exec_count
        else:
            if isinstance(exec_counts, (str, bytes)):
                raise ValueError("exec_counts must be a sequence of ints or mapping")
            seq = list(exec_counts)
            if len(seq) != len(blocks):
                raise ValueError(
                    f"exec_counts length ({len(seq)}) != len(blocks) ({len(blocks)})"
                )
            explicit_counts = {}
            for b, raw_v in zip(blocks, seq):
                explicit_counts[b.block_id] = _check_strict_int(
                    f"exec_counts[{b.block_id!r}]", raw_v, min_value=1
                )

    has_spec_loop = any(b.exec_count > 1 for b in blocks)

    if execution_order is None:
        ids = [b.block_id for b in blocks]
        if explicit_counts is None and not has_spec_loop:
            return tuple(ids), {bid: 1 for bid in ids}
        cnt_map = (
            explicit_counts
            if explicit_counts is not None
            else {b.block_id: b.exec_count for b in blocks}
        )
        unrolled = _synthesize_loop_execution_order(ids, [cnt_map[bid] for bid in ids])
        return unrolled, dict(cnt_map)

    raw_order = tuple(str(bid) for bid in execution_order)
    for bid in raw_order:
        if bid not in spec_map:
            raise ValueError(f"execution_order references unknown block_id={bid!r}")

    occ: Dict[str, int] = {b.block_id: 0 for b in blocks}
    for bid in raw_order:
        occ[bid] += 1

    if explicit_counts is None and not has_spec_loop:
        return raw_order, occ

    target = (
        explicit_counts
        if explicit_counts is not None
        else {b.block_id: b.exec_count for b in blocks}
    )
    order_is_unique = len(raw_order) == len(set(raw_order))
    if order_is_unique and raw_order:
        if explicit_counts is not None:
            missing = [b.block_id for b in blocks if occ[b.block_id] == 0]
            if missing:
                raise ValueError(
                    f"exec_counts supplied for block(s) omitted from execution_order: {missing}"
                )
        unrolled = _synthesize_loop_execution_order(
            raw_order, [target[bid] for bid in raw_order]
        )
        out_counts = {b.block_id: (target[b.block_id] if occ[b.block_id] else 0) for b in blocks}
        return unrolled, out_counts

    # Already unrolled sequence: verify no conflicting counts were passed.
    if explicit_counts is not None:
        mismatches = [
            (b.block_id, occ[b.block_id], explicit_counts[b.block_id])
            for b in blocks
            if occ[b.block_id] != explicit_counts[b.block_id]
        ]
        if mismatches:
            raise ValueError(
                "Conflicting exec_counts passed alongside unrolled execution_order: "
                f"{mismatches[:4]}"
            )
    else:
        mismatches = [
            (b.block_id, occ[b.block_id], b.exec_count)
            for b in blocks
            if occ[b.block_id] > 0 and occ[b.block_id] != b.exec_count
        ]
        if mismatches:
            raise ValueError(
                "PhysicalBlockSpec.exec_count conflicts with unrolled execution_order: "
                f"{mismatches[:4]}"
            )
    return raw_order, occ


def _gpu_compute_bytes(
    *,
    active: bool,
    base_comp: int,
    split_comp: int,
    n_boundaries: int,
    raw_nonloop_comp: int,
    raw_loop_comp: int,
    loop_compute_factor: float,
    has_loop_block: bool,
    loop_core_compute_bytes: int,
) -> int:
    if not active:
        return 0
    if raw_loop_comp == 0:
        loop_blk = 0
    elif loop_compute_factor == 1.0:
        loop_blk = raw_loop_comp
    else:
        loop_blk = int(math.ceil(raw_loop_comp * loop_compute_factor))
    extra_loop = loop_core_compute_bytes if has_loop_block else 0
    return base_comp + split_comp * n_boundaries + raw_nonloop_comp + loop_blk + extra_loop


def _compute_naive_logical_baseline(
    spec_map: Mapping[str, PhysicalBlockSpec],
    exec_order: Sequence[str],
    budgets: Tuple[int, ...],
    reserved: Tuple[int, ...],
    unique_weight_total: int,
    *,
    is_loop_map: Optional[Mapping[str, bool]] = None,
    base_compute: Optional[Tuple[int, ...]] = None,
    split_compute_bytes: int = 0,
    loop_compute_factor: float = 1.0,
    loop_core_compute_bytes: int = 0,
) -> NaiveLogicalSplitBaseline:
    g = len(budgets)
    n_log = len(exec_order)
    base_comp_t = base_compute if base_compute is not None else tuple(0 for _ in range(g))
    loop_m = is_loop_map if is_loop_map is not None else {}

    base_q, rem = divmod(n_log, g)
    slices: List[Sequence[str]] = []
    cursor = 0
    for r in range(g):
        cnt = base_q + (1 if r < rem else 0)
        slices.append(exec_order[cursor : cursor + cnt])
        cursor += cnt

    non_empty_ranks = [r for r, sl in enumerate(slices) if sl]
    first_ne = non_empty_ranks[0] if non_empty_ranks else -1
    last_ne = non_empty_ranks[-1] if non_empty_ranks else -1

    counts: List[int] = []
    w_bytes: List[int] = []
    kv_bytes: List[int] = []
    comp_bytes: List[int] = []
    tot_bytes: List[int] = []
    oom: List[int] = []
    for r, sl in enumerate(slices):
        counts.append(len(sl))
        seen = set(sl)
        wb = sum(spec_map[bid].weight_bytes for bid in seen)
        kv = sum(spec_map[bid].kv_bytes_per_exec for bid in sl)
        act = max((spec_map[bid].activation_bytes for bid in seen), default=0)
        n_bound = 0
        if sl:
            if r > first_ne:
                n_bound += 1
            if r < last_ne:
                n_bound += 1
        raw_nl = sum(spec_map[bid].compute_bytes for bid in seen if not loop_m.get(bid, False))
        raw_lp = sum(spec_map[bid].compute_bytes for bid in seen if loop_m.get(bid, False))
        has_lp = any(loop_m.get(bid, False) for bid in seen)
        comp = _gpu_compute_bytes(
            active=bool(sl),
            base_comp=base_comp_t[r],
            split_comp=split_compute_bytes,
            n_boundaries=n_bound,
            raw_nonloop_comp=raw_nl,
            raw_loop_comp=raw_lp,
            loop_compute_factor=loop_compute_factor,
            has_loop_block=has_lp,
            loop_core_compute_bytes=loop_core_compute_bytes,
        )
        used = reserved[r] + wb + kv + act + comp
        w_bytes.append(wb)
        kv_bytes.append(kv)
        comp_bytes.append(comp)
        tot_bytes.append(used)
        if used > budgets[r]:
            oom.append(r)

    dup_w = sum(w_bytes) - unique_weight_total
    return NaiveLogicalSplitBaseline(
        gpu_logical_counts=tuple(counts),
        gpu_weight_bytes=tuple(w_bytes),
        gpu_kv_bytes=tuple(kv_bytes),
        gpu_total_used_bytes=tuple(tot_bytes),
        duplicated_weight_bytes=dup_w,
        would_oom=bool(oom),
        oom_gpus=tuple(oom),
        gpu_compute_bytes=tuple(comp_bytes),
    )


def _assemble_split_plan(
    *,
    ordered_ids: Sequence[str],
    gpu_blocks: Sequence[Sequence[str]],
    spec_map: Mapping[str, PhysicalBlockSpec],
    exec_order: Sequence[str],
    exec_counts: Mapping[str, int],
    is_loop_map: Mapping[str, bool],
    budgets: Tuple[int, ...],
    reserved: Tuple[int, ...],
    base_comp: Tuple[int, ...],
    split_compute_bytes: int,
    loop_compute_factor: float,
    loop_core_compute_bytes: int,
    kv_follows_owner: bool,
    unique_weight_total: int,
    total_kv: int,
    naive: NaiveLogicalSplitBaseline,
) -> PhysicalBlockSplitPlan:
    num_gpus = len(budgets)
    block_to_gpu: Dict[str, int] = {}
    for r in range(num_gpus):
        for bid in gpu_blocks[r]:
            block_to_gpu[bid] = r

    logical_gpus = tuple(block_to_gpu[bid] for bid in exec_order)
    transitions = _count_transitions(logical_gpus)
    physical_gpus = [block_to_gpu[bid] for bid in ordered_ids]
    physical_splits = _count_transitions(physical_gpus)
    segs_per_gpu = _count_segments_per_gpu(logical_gpus, num_gpus)

    # Exact incident cross-GPU boundary count per GPU along exec_order.
    boundaries_per_gpu = [0] * num_gpus
    for ga, gb in zip(logical_gpus, logical_gpus[1:]):
        if ga != gb:
            boundaries_per_gpu[ga] += 1
            boundaries_per_gpu[gb] += 1

    assignments: List[GpuBlockAssignment] = []
    overflow_gpus: List[int] = []
    max_util = 0.0
    total_comp = 0
    for r in range(num_gpus):
        bids = tuple(gpu_blocks[r])
        wb = sum(spec_map[bid].weight_bytes for bid in bids)
        kv = sum(
            (exec_counts[bid] * spec_map[bid].kv_bytes_per_exec)
            if kv_follows_owner
            else 0
            for bid in bids
        )
        act = max((spec_map[bid].activation_bytes for bid in bids), default=0)
        log_cnt = sum(exec_counts[bid] for bid in bids)
        raw_nl = sum(spec_map[bid].compute_bytes for bid in bids if not is_loop_map[bid])
        raw_lp = sum(spec_map[bid].compute_bytes for bid in bids if is_loop_map[bid])
        has_lp = any(is_loop_map[bid] for bid in bids)
        comp = _gpu_compute_bytes(
            active=bool(bids),
            base_comp=base_comp[r],
            split_comp=split_compute_bytes,
            n_boundaries=boundaries_per_gpu[r],
            raw_nonloop_comp=raw_nl,
            raw_loop_comp=raw_lp,
            loop_compute_factor=loop_compute_factor,
            has_loop_block=has_lp,
            loop_core_compute_bytes=loop_core_compute_bytes,
        )
        total_comp += comp
        used = reserved[r] + wb + kv + act + comp
        headroom = budgets[r] - used
        util = used / float(budgets[r])
        if util > max_util:
            max_util = util
        if headroom < 0:
            overflow_gpus.append(r)
        assignments.append(
            GpuBlockAssignment(
                gpu_id=r,
                budget_bytes=budgets[r],
                reserved_bytes=reserved[r],
                block_ids=bids,
                logical_exec_count=log_cnt,
                weight_bytes=wb,
                kv_bytes=kv,
                peak_activation_bytes=act,
                total_used_bytes=used,
                headroom_bytes=headroom,
                utilization=util,
                compute_bytes=comp,
                boundary_splits=boundaries_per_gpu[r],
                logical_segments=segs_per_gpu[r],
            )
        )

    fits = not overflow_gpus
    return PhysicalBlockSplitPlan(
        assignments=tuple(assignments),
        block_to_gpu=block_to_gpu,
        logical_layer_gpus=logical_gpus,
        unique_block_count=len(ordered_ids),
        logical_layer_count=len(exec_order),
        total_unique_weight_bytes=unique_weight_total,
        total_kv_bytes=total_kv,
        cross_gpu_transitions=transitions,
        max_utilization=max_util,
        fits=fits,
        overflow_gpus=tuple(overflow_gpus),
        naive_logical=naive,
        weight_bytes_saved_vs_naive=naive.duplicated_weight_bytes,
        total_compute_bytes=total_comp,
        physical_splits=physical_splits,
        logical_splits=transitions,
        weighted_crossings=transitions,
        graph_segments=sum(segs_per_gpu),
    )


def evaluate_physical_block_split(
    blocks: Sequence[PhysicalBlockSpec],
    gpu_vram_budgets_bytes: Sequence[int],
    block_to_gpu: Mapping[str, int],
    *,
    execution_order: Optional[Sequence[str]] = None,
    reserved_bytes_per_gpu: Optional[Sequence[int]] = None,
    kv_follows_owner: bool = True,
    exec_counts: Optional[Union[Sequence[int], Mapping[str, int]]] = None,
    base_compute_bytes: Union[int, Sequence[int]] = 0,
    split_compute_bytes: int = 0,
    loop_compute_factor: float = 1.0,
    loop_core_compute_bytes: int = 0,
) -> PhysicalBlockSplitPlan:
    """Re-account an explicit ``block_to_gpu`` mapping under the exact same
    weight, KV, loop-crossing, and dynamic compute-buffer budget model used by
    :func:`plan_physical_block_split` (e.g. to check whether a naive weight-only
    split overflows dynamic compute headroom).
    """
    if not gpu_vram_budgets_bytes:
        raise ValueError("gpu_vram_budgets_bytes must be non-empty")
    budgets = tuple(int(b) for b in gpu_vram_budgets_bytes)
    if any(b <= 0 for b in budgets):
        raise ValueError(f"All GPU budgets must be > 0, got {budgets!r}")
    num_gpus = len(budgets)

    if reserved_bytes_per_gpu is None:
        reserved = tuple(0 for _ in range(num_gpus))
    else:
        reserved = tuple(int(r) for r in reserved_bytes_per_gpu)
        if len(reserved) != num_gpus:
            raise ValueError(
                f"reserved_bytes_per_gpu length ({len(reserved)}) != num_gpus ({num_gpus})"
            )
        if any(r < 0 for r in reserved):
            raise ValueError(f"All reserved bytes must be >= 0, got {reserved!r}")

    base_comp = _resolve_base_compute(base_compute_bytes, num_gpus)
    split_comp = _check_strict_int("split_compute_bytes", split_compute_bytes, min_value=0)
    loop_core_comp = _check_strict_int(
        "loop_core_compute_bytes", loop_core_compute_bytes, min_value=0
    )
    loop_fac = _check_positive_finite("loop_compute_factor", loop_compute_factor)

    spec_map: Dict[str, PhysicalBlockSpec] = {}
    for spec in blocks:
        if spec.block_id in spec_map:
            raise ValueError(f"Duplicate PhysicalBlockSpec block_id={spec.block_id!r}")
        spec_map[spec.block_id] = spec

    exec_order, eff_counts = _resolve_exec_order_and_counts(
        blocks, spec_map, execution_order, exec_counts
    )
    ordered_ids: List[str] = []
    seen_order: Set[str] = set()
    for bid in exec_order:
        if bid not in seen_order:
            seen_order.add(bid)
            ordered_ids.append(bid)
    for b in blocks:
        if b.block_id not in seen_order:
            seen_order.add(b.block_id)
            ordered_ids.append(b.block_id)

    if set(block_to_gpu.keys()) != set(spec_map.keys()):
        raise ValueError("block_to_gpu keys must match PhysicalBlockSpec block_ids exactly")
    gpu_blocks: List[List[str]] = [[] for _ in range(num_gpus)]
    for bid in ordered_ids:
        r = _check_strict_int(f"block_to_gpu[{bid!r}]", block_to_gpu[bid], min_value=0)
        if r >= num_gpus:
            raise ValueError(f"block_to_gpu[{bid!r}]={r} out of range [0, {num_gpus - 1}]")
        gpu_blocks[r].append(bid)

    is_loop_map = {
        bid: (spec_map[bid].is_loop_core or eff_counts[bid] > 1) for bid in ordered_ids
    }
    unique_weight_total = sum(spec_map[bid].weight_bytes for bid in ordered_ids)
    total_kv = sum(
        (eff_counts[bid] * spec_map[bid].kv_bytes_per_exec) if kv_follows_owner else 0
        for bid in ordered_ids
    )
    naive = _compute_naive_logical_baseline(
        spec_map,
        exec_order,
        budgets,
        reserved,
        unique_weight_total,
        is_loop_map=is_loop_map,
        base_compute=base_comp,
        split_compute_bytes=split_comp,
        loop_compute_factor=loop_fac,
        loop_core_compute_bytes=loop_core_comp,
    )
    return _assemble_split_plan(
        ordered_ids=ordered_ids,
        gpu_blocks=gpu_blocks,
        spec_map=spec_map,
        exec_order=exec_order,
        exec_counts=eff_counts,
        is_loop_map=is_loop_map,
        budgets=budgets,
        reserved=reserved,
        base_comp=base_comp,
        split_compute_bytes=split_comp,
        loop_compute_factor=loop_fac,
        loop_core_compute_bytes=loop_core_comp,
        kv_follows_owner=kv_follows_owner,
        unique_weight_total=unique_weight_total,
        total_kv=total_kv,
        naive=naive,
    )


def plan_physical_block_split(
    blocks: Sequence[PhysicalBlockSpec],
    gpu_vram_budgets_bytes: Sequence[int],
    *,
    execution_order: Optional[Sequence[str]] = None,
    reserved_bytes_per_gpu: Optional[Sequence[int]] = None,
    kv_follows_owner: bool = True,
    contiguous: bool = True,
    strict: bool = False,
    exec_counts: Optional[Union[Sequence[int], Mapping[str, int]]] = None,
    base_compute_bytes: Union[int, Sequence[int]] = 0,
    split_compute_bytes: int = 0,
    loop_compute_factor: float = 1.0,
    loop_core_compute_bytes: int = 0,
    minimize_crossings: bool = False,
) -> PhysicalBlockSplitPlan:
    """Split physical weight blocks across homogeneous or heterogeneous GPUs.

    Deduplicates looped / weight-tied layers by ``block_id`` so each physical
    weight block is placed on *exactly one* GPU (``weight_bytes`` counted once),
    while dynamic KV / recurrence state is charged per logical execution
    (``exec_count * kv_bytes_per_exec``) when ``kv_follows_owner=True``.

    All PR #4 positional and keyword arguments preserve exact backward
    compatibility when ``exec_counts`` and dynamic compute-buffer parameters
    are left at their defaults (``None`` / ``0`` / ``1.0``).

    Parameters
    ----------
    blocks:
        Unique physical block definitions.
    gpu_vram_budgets_bytes:
        Per-GPU total VRAM budget in bytes (homogeneous or heterogeneous).
    execution_order:
        Unrolled logical sequence of ``block_id``s (for example,
        ``prelude + core * T + coda`` for a ``T``-iteration looped model), or
        a unique physical ordering combined with ``exec_counts``. Defaults to
        ``[b.block_id for b in blocks]`` expanded by ``exec_counts`` /
        ``PhysicalBlockSpec.exec_count``.
    reserved_bytes_per_gpu:
        Optional fixed per-GPU overhead (embeddings, ``lm_head``, CUDA context,
        static workspaces). Defaults to zeros.
    kv_follows_owner:
        When ``True`` (default), each execution of a tied block stores its
        separate KV cache state on the GPU owning that physical weight block.
    contiguous:
        When ``True`` (default), finds the globally optimal contiguous partition
        of unique blocks (in first-appearance order) via exact two-pass
        ``O(G * N^2)`` DP. When ``False``, uses deterministic min-utilization
        LPT bin packing (accounting for dynamic split-compute buffers) for
        tight heterogeneous fits.
    strict:
        When ``True``, raises ``ValueError`` if the resulting split exceeds any
        GPU's VRAM budget.
    exec_counts:
        Optional per-block execution multiplicities (``int >= 1``; ``0`` is
        rejected), either as a sequence aligned with ``blocks`` or a mapping
        ``{block_id: count}``. Contiguous runs with ``count == L > 1`` generate
        exact loop-core forward (``L``) and loopback (``L - 1``) crossings so a
        single cut inside an ``L``-pass loop charges ``2 * L - 1`` crossings.
    base_compute_bytes:
        Per-GPU dynamic compute workspace charged to each GPU hosting at least
        one block (scalar ``int`` or length-``num_gpus`` sequence). Default ``0``.
    split_compute_bytes:
        Dynamic compute-buffer bytes charged per cross-GPU execution boundary
        incident to a GPU (``boundary_splits`` counts incoming + outgoing edges
        along ``execution_order``). Default ``0``.
    loop_compute_factor:
        Positive amplification factor applied to ``spec.compute_bytes`` for
        loop-core blocks (``spec.is_loop_core`` or ``exec_count > 1``).
        Default ``1.0``.
    loop_core_compute_bytes:
        Optional fixed compute-buffer surcharge charged to any GPU hosting at
        least one loop-core block. Default ``0``.
    minimize_crossings:
        When ``False`` (default), ranks contiguous partitions by
        ``(any_overflow, max_utilization, weighted_crossings, max_used_bytes)``
        using an exact two-pass DP (avoiding bottleneck-tie suboptimality).
        When ``True``, ranks by
        ``(any_overflow, weighted_crossings, max_utilization, max_used_bytes)``
        so loop cores stay unbroken whenever a feasible split exists.
    """
    if not gpu_vram_budgets_bytes:
        raise ValueError("gpu_vram_budgets_bytes must be non-empty")
    budgets = tuple(int(b) for b in gpu_vram_budgets_bytes)
    if any(b <= 0 for b in budgets):
        raise ValueError(f"All GPU budgets must be > 0, got {budgets!r}")
    num_gpus = len(budgets)

    if reserved_bytes_per_gpu is None:
        reserved = tuple(0 for _ in range(num_gpus))
    else:
        reserved = tuple(int(r) for r in reserved_bytes_per_gpu)
        if len(reserved) != num_gpus:
            raise ValueError(
                f"reserved_bytes_per_gpu length ({len(reserved)}) != num_gpus ({num_gpus})"
            )
        if any(r < 0 for r in reserved):
            raise ValueError(f"All reserved bytes must be >= 0, got {reserved!r}")

    base_comp = _resolve_base_compute(base_compute_bytes, num_gpus)
    split_comp = _check_strict_int("split_compute_bytes", split_compute_bytes, min_value=0)
    loop_core_comp = _check_strict_int(
        "loop_core_compute_bytes", loop_core_compute_bytes, min_value=0
    )
    loop_fac = _check_positive_finite("loop_compute_factor", loop_compute_factor)

    spec_map: Dict[str, PhysicalBlockSpec] = {}
    for spec in blocks:
        if spec.block_id in spec_map:
            raise ValueError(f"Duplicate PhysicalBlockSpec block_id={spec.block_id!r}")
        spec_map[spec.block_id] = spec

    exec_order, eff_counts = _resolve_exec_order_and_counts(
        blocks, spec_map, execution_order, exec_counts
    )

    # First-appearance order of unique blocks executed, followed by any unexecuted blocks.
    ordered_ids: List[str] = []
    seen_order: Set[str] = set()
    for bid in exec_order:
        if bid not in seen_order:
            seen_order.add(bid)
            ordered_ids.append(bid)
    for b in blocks:
        if b.block_id not in seen_order:
            seen_order.add(b.block_id)
            ordered_ids.append(b.block_id)

    n_blocks = len(ordered_ids)
    is_loop_arr = [
        (spec_map[bid].is_loop_core or eff_counts[bid] > 1) for bid in ordered_ids
    ]
    is_loop_map = {bid: is_loop_arr[i] for i, bid in enumerate(ordered_ids)}
    w_arr = [spec_map[bid].weight_bytes for bid in ordered_ids]
    kv_arr = [
        (eff_counts[bid] * spec_map[bid].kv_bytes_per_exec) if kv_follows_owner else 0
        for bid in ordered_ids
    ]
    act_arr = [spec_map[bid].activation_bytes for bid in ordered_ids]
    comp_arr = [spec_map[bid].compute_bytes for bid in ordered_ids]
    unique_weight_total = sum(w_arr)
    total_kv = sum(kv_arr)

    naive = _compute_naive_logical_baseline(
        spec_map,
        exec_order,
        budgets,
        reserved,
        unique_weight_total,
        is_loop_map=is_loop_map,
        base_compute=base_comp,
        split_compute_bytes=split_comp,
        loop_compute_factor=loop_fac,
        loop_core_compute_bytes=loop_core_comp,
    )

    id_to_pos = {bid: idx for idx, bid in enumerate(ordered_ids)}
    edge_counts: Dict[Tuple[int, int], int] = {}
    node_deg = [0] * n_blocks
    total_edges = 0
    for a_id, b_id in zip(exec_order, exec_order[1:]):
        if a_id == b_id:
            continue
        u, v = id_to_pos[a_id], id_to_pos[b_id]
        if u > v:
            u, v = v, u
        edge_counts[(u, v)] = edge_counts.get((u, v), 0) + 1
        node_deg[u] += 1
        node_deg[v] += 1
        total_edges += 1

    gpu_blocks: List[List[str]]
    if n_blocks == 0:
        gpu_blocks = [[] for _ in range(num_gpus)]
    elif num_gpus == 1:
        gpu_blocks = [list(ordered_ids)]
    elif contiguous:
        # Prefix sums for O(1) slice weight, KV, degree, and compute lookups.
        pw = [0] * (n_blocks + 1)
        pk = [0] * (n_blocks + 1)
        pdeg = [0] * (n_blocks + 1)
        pnl_c = [0] * (n_blocks + 1)
        plp_c = [0] * (n_blocks + 1)
        ploop = [0] * (n_blocks + 1)
        for i in range(n_blocks):
            pw[i + 1] = pw[i] + w_arr[i]
            pk[i + 1] = pk[i] + kv_arr[i]
            pdeg[i + 1] = pdeg[i] + node_deg[i]
            pnl_c[i + 1] = pnl_c[i] + (0 if is_loop_arr[i] else comp_arr[i])
            plp_c[i + 1] = plp_c[i] + (comp_arr[i] if is_loop_arr[i] else 0)
            ploop[i + 1] = ploop[i] + (1 if is_loop_arr[i] else 0)

        # Precompute range max activation bytes: max_act[i][j] for slice [i, j).
        max_act = [[0] * (n_blocks + 1) for _ in range(n_blocks + 1)]
        for i in range(n_blocks):
            cur = 0
            row = max_act[i]
            for j in range(i + 1, n_blocks + 1):
                if act_arr[j - 1] > cur:
                    cur = act_arr[j - 1]
                row[j] = cur

        # Edges with BOTH endpoints inside slice [lo, hi) are kept local (saved).
        # Incident cross-GPU boundaries for [lo, hi) equal
        # (pdeg[hi] - pdeg[lo]) - 2 * saved_in_slice[lo][hi], independent of how
        # other GPUs partition [0, n_blocks) \ [lo, hi).
        saved_in_slice = [[0] * (n_blocks + 1) for _ in range(n_blocks + 1)]
        for (a, b), cnt in edge_counts.items():
            for lo in range(0, a + 1):
                row = saved_in_slice[lo]
                for hi in range(b + 1, n_blocks + 1):
                    row[hi] += cnt

        def _slice_cost(g_idx: int, lo: int, hi: int) -> Tuple[int, float, int]:
            active = hi > lo
            wb = pw[hi] - pw[lo]
            kv = pk[hi] - pk[lo]
            act = max_act[lo][hi] if active else 0
            n_bound = (pdeg[hi] - pdeg[lo]) - 2 * saved_in_slice[lo][hi] if active else 0
            comp = _gpu_compute_bytes(
                active=active,
                base_comp=base_comp[g_idx],
                split_comp=split_comp,
                n_boundaries=n_bound,
                raw_nonloop_comp=pnl_c[hi] - pnl_c[lo],
                raw_loop_comp=plp_c[hi] - plp_c[lo],
                loop_compute_factor=loop_fac,
                has_loop_block=(ploop[hi] - ploop[lo]) > 0,
                loop_core_compute_bytes=loop_core_comp,
            )
            used = reserved[g_idx] + wb + kv + act + comp
            ovf = 1 if used > budgets[g_idx] else 0
            util = used / float(budgets[g_idx])
            return (ovf, util, used)

        # Precompute per-GPU slice costs once to keep DP inner loops tight.
        slice_ovf = [[[0] * (n_blocks + 1) for _ in range(n_blocks + 1)] for _ in range(num_gpus)]
        slice_util = [[[0.0] * (n_blocks + 1) for _ in range(n_blocks + 1)] for _ in range(num_gpus)]
        slice_used = [[[0] * (n_blocks + 1) for _ in range(n_blocks + 1)] for _ in range(num_gpus)]
        for r in range(num_gpus):
            so, su, sd = slice_ovf[r], slice_util[r], slice_used[r]
            for i in range(n_blocks + 1):
                so_i, su_i, sd_i = so[i], su[i], sd[i]
                for j in range(i, n_blocks + 1):
                    ov, ut, us = _slice_cost(r, i, j)
                    so_i[j] = ov
                    su_i[j] = ut
                    sd_i[j] = us

        if minimize_crossings:
            # Primary: (ovf, weighted_crossings) — both monotonic, crossings strictly additive.
            # Secondary: (round(max_util, 12), max_util, max_used, splits).
            inf_mc = (2, 1 << 60, float("inf"), float("inf"), 1 << 62, ())
            dp_mc: List[List[Tuple[int, int, float, float, int, Tuple[int, ...]]]] = [
                [inf_mc] * (n_blocks + 1) for _ in range(num_gpus + 1)
            ]
            for j in range(n_blocks + 1):
                ov = slice_ovf[0][0][j]
                ut = slice_util[0][0][j]
                us = slice_used[0][0][j]
                cut = total_edges - saved_in_slice[0][j]
                dp_mc[1][j] = (ov, cut, round(ut, 12), ut, us, (j,))
            for g in range(2, num_gpus + 1):
                prev_mc = dp_mc[g - 1]
                cur_mc = dp_mc[g]
                so, su, sd = slice_ovf[g - 1], slice_util[g - 1], slice_used[g - 1]
                for j in range(n_blocks + 1):
                    best_mc = inf_mc
                    for i in range(j + 1):
                        p_ovf, p_cut, _p_ur, p_u, p_used, p_sp = prev_mc[i]
                        if p_ovf == 2:
                            continue
                        c_ovf = 1 if (p_ovf or so[i][j]) else 0
                        c_cut = p_cut - saved_in_slice[i][j]
                        s_u = su[i][j]
                        c_u = p_u if p_u >= s_u else s_u
                        s_used = sd[i][j]
                        c_used = p_used if p_used >= s_used else s_used
                        cand_mc = (c_ovf, c_cut, round(c_u, 12), c_u, c_used, p_sp + (j,))
                        if cand_mc < best_mc:
                            best_mc = cand_mc
                    cur_mc[j] = best_mc
            splits = dp_mc[num_gpus][n_blocks][5]
        else:
            # Exact two-pass DP for (ovf, round(max_util, 12), max_util, weighted_crossings, max_used, splits).
            # Pass 1 finds the globally optimal bottleneck (opt_ovf, opt_ur, opt_u).
            inf_u = (2, float("inf"), float("inf"))
            dp_u: List[List[Tuple[int, float, float]]] = [
                [inf_u] * (n_blocks + 1) for _ in range(num_gpus + 1)
            ]
            for j in range(n_blocks + 1):
                ov = slice_ovf[0][0][j]
                ut = slice_util[0][0][j]
                dp_u[1][j] = (ov, round(ut, 12), ut)
            for g in range(2, num_gpus + 1):
                prev_u = dp_u[g - 1]
                cur_u = dp_u[g]
                so, su = slice_ovf[g - 1], slice_util[g - 1]
                for j in range(n_blocks + 1):
                    best_u = inf_u
                    for i in range(j + 1):
                        p_ovf, _p_ur, p_u = prev_u[i]
                        if p_ovf == 2:
                            continue
                        c_ovf = 1 if (p_ovf or so[i][j]) else 0
                        s_u = su[i][j]
                        c_u = p_u if p_u >= s_u else s_u
                        cand_u = (c_ovf, round(c_u, 12), c_u)
                        if cand_u < best_u:
                            best_u = cand_u
                    cur_u[j] = best_u
            opt_ovf, opt_ur, opt_u = dp_u[num_gpus][n_blocks]

            # Pass 2 minimizes strictly additive weighted_crossings over ALL slices
            # satisfying ovf <= opt_ovf and (round(u, 12), u) <= (opt_ur, opt_u).
            # (Prevents suboptimality when a heavier later GPU ties max_util.)
            inf_p2 = (1 << 60, 1 << 62, ())
            dp_p2: List[List[Tuple[int, int, Tuple[int, ...]]]] = [
                [inf_p2] * (n_blocks + 1) for _ in range(num_gpus + 1)
            ]
            for j in range(n_blocks + 1):
                ov = slice_ovf[0][0][j]
                ut = slice_util[0][0][j]
                if ov <= opt_ovf and (round(ut, 12), ut) <= (opt_ur, opt_u):
                    dp_p2[1][j] = (total_edges - saved_in_slice[0][j], slice_used[0][0][j], (j,))
            for g in range(2, num_gpus + 1):
                prev_p2 = dp_p2[g - 1]
                cur_p2 = dp_p2[g]
                so, su, sd = slice_ovf[g - 1], slice_util[g - 1], slice_used[g - 1]
                for j in range(n_blocks + 1):
                    best_p2 = inf_p2
                    for i in range(j + 1):
                        p_cut, p_used, p_sp = prev_p2[i]
                        if p_cut >= (1 << 60):
                            continue
                        if so[i][j] > opt_ovf:
                            continue
                        ut = su[i][j]
                        if (round(ut, 12), ut) > (opt_ur, opt_u):
                            continue
                        c_cut = p_cut - saved_in_slice[i][j]
                        s_used = sd[i][j]
                        c_used = p_used if p_used >= s_used else s_used
                        cand_p2 = (c_cut, c_used, p_sp + (j,))
                        if cand_p2 < best_p2:
                            best_p2 = cand_p2
                    cur_p2[j] = best_p2
            splits = dp_p2[num_gpus][n_blocks][2]

        gpu_blocks = []
        lo = 0
        for hi in splits:
            gpu_blocks.append(ordered_ids[lo:hi])
            lo = hi
    else:
        # Non-contiguous deterministic LPT bin packing minimizing post-placement utilization
        # (including dynamic split-compute overhead when enabled).
        adj_w: List[Dict[int, int]] = [{} for _ in range(n_blocks)]
        for (u, v), cnt in edge_counts.items():
            adj_w[u][v] = cnt
            adj_w[v][u] = cnt

        gpu_blocks = [[] for _ in range(num_gpus)]
        gpu_pos_sets: List[Set[int]] = [set() for _ in range(num_gpus)]
        g_w = [0] * num_gpus
        g_kv = [0] * num_gpus
        g_act = [0] * num_gpus
        g_deg = [0] * num_gpus
        g_int = [0] * num_gpus
        g_nl_c = [0] * num_gpus
        g_lp_c = [0] * num_gpus
        g_has_lp = [False] * num_gpus

        items = sorted(
            range(n_blocks),
            key=lambda i: (-(w_arr[i] + kv_arr[i]), -act_arr[i], i),
        )
        for idx in items:
            idx_adj = adj_w[idx]
            idx_lp = is_loop_arr[idx]
            idx_c = comp_arr[idx]

            def _place_key(r: int) -> Tuple[int, float, int, int]:
                add_int = sum(w for nb, w in idx_adj.items() if nb in gpu_pos_sets[r])
                new_bound = (g_deg[r] + node_deg[idx]) - 2 * (g_int[r] + add_int)
                new_comp = _gpu_compute_bytes(
                    active=True,
                    base_comp=base_comp[r],
                    split_comp=split_comp,
                    n_boundaries=new_bound,
                    raw_nonloop_comp=g_nl_c[r] + (0 if idx_lp else idx_c),
                    raw_loop_comp=g_lp_c[r] + (idx_c if idx_lp else 0),
                    loop_compute_factor=loop_fac,
                    has_loop_block=g_has_lp[r] or idx_lp,
                    loop_core_compute_bytes=loop_core_comp,
                )
                new_used = (
                    reserved[r]
                    + g_w[r]
                    + w_arr[idx]
                    + g_kv[r]
                    + kv_arr[idx]
                    + max(g_act[r], act_arr[idx])
                    + new_comp
                )
                ovf = 1 if new_used > budgets[r] else 0
                return (ovf, new_used / float(budgets[r]), new_used, r)

            tgt = min(range(num_gpus), key=_place_key)
            add_int_t = sum(w for nb, w in idx_adj.items() if nb in gpu_pos_sets[tgt])
            gpu_blocks[tgt].append(ordered_ids[idx])
            gpu_pos_sets[tgt].add(idx)
            g_w[tgt] += w_arr[idx]
            g_kv[tgt] += kv_arr[idx]
            if act_arr[idx] > g_act[tgt]:
                g_act[tgt] = act_arr[idx]
            g_deg[tgt] += node_deg[idx]
            g_int[tgt] += add_int_t
            if idx_lp:
                g_lp_c[tgt] += idx_c
                g_has_lp[tgt] = True
            else:
                g_nl_c[tgt] += idx_c

        # Keep each GPU's block list in canonical first-appearance order.
        for bl in gpu_blocks:
            bl.sort(key=lambda bid: id_to_pos[bid])

    plan = _assemble_split_plan(
        ordered_ids=ordered_ids,
        gpu_blocks=gpu_blocks,
        spec_map=spec_map,
        exec_order=exec_order,
        exec_counts=eff_counts,
        is_loop_map=is_loop_map,
        budgets=budgets,
        reserved=reserved,
        base_comp=base_comp,
        split_compute_bytes=split_comp,
        loop_compute_factor=loop_fac,
        loop_core_compute_bytes=loop_core_comp,
        kv_follows_owner=kv_follows_owner,
        unique_weight_total=unique_weight_total,
        total_kv=total_kv,
        naive=naive,
    )
    if strict and not plan.fits:
        raise ValueError(
            f"Physical block split overflows GPU(s) {plan.overflow_gpus}: "
            f"used={[a.total_used_bytes for a in plan.assignments]} vs budgets={list(budgets)}"
        )
    return plan


# ---------------------------------------------------------------------------
# Clean-Room Hybrid GPU + CPU Expert Offload Planner
# ---------------------------------------------------------------------------

VALID_OFFLOAD_MODES: Tuple[str, ...] = ("cpu_compute", "pcie_stream")
VALID_BOUNDARY_MODELS: Tuple[str, ...] = ("per_layer_expert", "contiguous_fused")
DEFAULT_DDR4_STREAM_GBPS = 30.81  # Physical non-SMT Dual-Xeon DDR4 reference


@dataclass(frozen=True)
class HybridLayerSpec:
    """Physical transformer/MoE layer split into always-resident GPU weights
    (``weight_bytes``: attention, norms, router, shared expert) and offloadable
    routed-expert weights (``expert_bytes``; ``0`` for dense layers).

    Total physical layer weight footprint is ``weight_bytes + expert_bytes``.
    """

    layer_id: str
    weight_bytes: int
    expert_bytes: int
    exec_count: int = 1
    hit_mass: float = 1.0
    is_loop_core: bool = False
    kv_bytes_per_exec: int = 0
    active_expert_bytes: Optional[int] = None
    compute_bytes: int = 0
    label: str = ""

    def __post_init__(self) -> None:
        if not self.layer_id:
            raise ValueError("layer_id must be a non-empty string")
        _check_strict_int("weight_bytes", self.weight_bytes, min_value=0)
        _check_strict_int("expert_bytes", self.expert_bytes, min_value=0)
        _check_strict_int("exec_count", self.exec_count, min_value=1)
        _check_nonneg_finite("hit_mass", self.hit_mass)
        _check_strict_int("kv_bytes_per_exec", self.kv_bytes_per_exec, min_value=0)
        if self.active_expert_bytes is not None:
            _check_strict_int(
                "active_expert_bytes", self.active_expert_bytes, min_value=0
            )
        _check_strict_int("compute_bytes", self.compute_bytes, min_value=0)

    @property
    def total_weight_bytes(self) -> int:
        return self.weight_bytes + self.expert_bytes

    @property
    def effective_active_bytes(self) -> int:
        return (
            self.expert_bytes
            if self.active_expert_bytes is None
            else self.active_expert_bytes
        )

    @property
    def gpu_benefit(self) -> float:
        """Weighted residency value ``exec_count * hit_mass``."""
        return float(self.exec_count) * float(self.hit_mass)

    @property
    def benefit_per_byte(self) -> float:
        """Density ``(exec_count * hit_mass) / expert_bytes`` for greedy ranking."""
        if self.expert_bytes == 0:
            return float("inf")
        return self.gpu_benefit / float(self.expert_bytes)


@dataclass(frozen=True)
class OffloadLatencyProfile:
    """PCIe / host-DDR4 latency and split-boundary compute-buffer model."""

    name: str = "pcie_gen3_x8_ddr4_30p8"
    pcie_h2d_gbps: float = DEFAULT_PCIE_GEN3_X8_GBPS
    pcie_d2h_gbps: float = DEFAULT_PCIE_GEN3_X8_GBPS
    ddr4_stream_gbps: float = DEFAULT_DDR4_STREAM_GBPS
    activation_bytes_per_boundary: int = 8192
    boundary_sync_us: float = 15.0
    split_compute_bytes: int = 0
    offload_mode: str = "cpu_compute"

    def __post_init__(self) -> None:
        _check_positive_finite("pcie_h2d_gbps", self.pcie_h2d_gbps)
        _check_positive_finite("pcie_d2h_gbps", self.pcie_d2h_gbps)
        _check_positive_finite("ddr4_stream_gbps", self.ddr4_stream_gbps)
        _check_strict_int(
            "activation_bytes_per_boundary",
            self.activation_bytes_per_boundary,
            min_value=0,
        )
        _check_nonneg_finite("boundary_sync_us", self.boundary_sync_us)
        _check_strict_int(
            "split_compute_bytes", self.split_compute_bytes, min_value=0
        )
        if self.offload_mode not in VALID_OFFLOAD_MODES:
            raise ValueError(
                f"Unsupported offload_mode={self.offload_mode!r}; "
                f"expected one of {VALID_OFFLOAD_MODES}"
            )


DEFAULT_OFFLOAD_PROFILE_X8 = OffloadLatencyProfile(
    name="pcie_gen3_x8_ddr4_30p8",
    pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X8_GBPS,
    pcie_d2h_gbps=DEFAULT_PCIE_GEN3_X8_GBPS,
    ddr4_stream_gbps=DEFAULT_DDR4_STREAM_GBPS,
)
DEFAULT_OFFLOAD_PROFILE_X16 = OffloadLatencyProfile(
    name="pcie_gen3_x16_ddr4_30p8",
    pcie_h2d_gbps=DEFAULT_PCIE_GEN3_X16_GBPS,
    pcie_d2h_gbps=DEFAULT_PCIE_GEN3_X16_GBPS,
    ddr4_stream_gbps=DEFAULT_DDR4_STREAM_GBPS,
)


@dataclass(frozen=True)
class HybridLayerDecision:
    """Placement decision for one physical layer's routed experts."""

    layer_id: str
    experts_on_gpu: bool
    exec_count: int
    is_loop_core: bool
    weight_bytes: int
    expert_bytes: int
    kv_bytes: int
    gpu_bytes: int
    cpu_bytes: int
    benefit: float
    benefit_per_byte: float
    boundary_crossings: int


@dataclass(frozen=True)
class HybridOffloadBaseline:
    """Memory, split-boundary, benefit, and latency summary for one offload mask."""

    name: str
    gpu_expert_layer_ids: Tuple[str, ...]
    cpu_expert_layer_ids: Tuple[str, ...]
    gpu_weight_bytes: int
    gpu_expert_bytes: int
    cpu_expert_bytes: int
    kv_bytes: int
    compute_bytes: int
    reserved_bytes: int
    total_gpu_bytes: int
    budget_bytes: int
    headroom_bytes: int
    fits: bool
    boundary_crossings: int
    loop_core_crossings: int
    loop_core_layers_on_gpu: int
    loop_core_layers_total: int
    gpu_benefit: float
    cpu_benefit: float
    total_benefit: float
    gpu_benefit_fraction: float
    estimated_offload_latency_us: float


@dataclass(frozen=True)
class HybridOffloadPlan:
    """Full hybrid GPU+CPU expert offload plan with exact DP & comparison baselines."""

    strategy: str
    boundary_model: str
    is_exact: bool
    gpu_vram_budgets_bytes: Tuple[int, ...]
    total_budget_bytes: int
    decisions: Tuple[HybridLayerDecision, ...]
    gpu_expert_layer_ids: Tuple[str, ...]
    cpu_expert_layer_ids: Tuple[str, ...]
    gpu_weight_bytes: int
    gpu_expert_bytes: int
    cpu_expert_bytes: int
    kv_bytes: int
    compute_bytes: int
    reserved_bytes: int
    total_gpu_bytes: int
    headroom_bytes: int
    fits: bool
    boundary_crossings: int
    loop_core_crossings: int
    loop_core_layers_on_gpu: int
    loop_core_layers_total: int
    gpu_benefit: float
    cpu_benefit: float
    total_benefit: float
    gpu_benefit_fraction: float
    estimated_offload_latency_us: float
    greedy_baseline: HybridOffloadBaseline
    all_cpu_baseline: HybridOffloadBaseline
    all_gpu_baseline: HybridOffloadBaseline
    gpu_split_plan: Optional[PhysicalBlockSplitPlan] = None

    @property
    def benefit_gain_vs_greedy(self) -> float:
        return self.gpu_benefit - self.greedy_baseline.gpu_benefit

    @property
    def crossings_saved_vs_all_cpu(self) -> int:
        return self.all_cpu_baseline.boundary_crossings - self.boundary_crossings

    @property
    def compute_bytes_saved_vs_all_cpu(self) -> int:
        return self.all_cpu_baseline.compute_bytes - self.compute_bytes


def _score_hybrid_mask(
    *,
    name: str,
    on_gpu_mask: int,
    layers: Sequence[HybridLayerSpec],
    exec_order_idx: Sequence[int],
    is_loop_arr: Sequence[bool],
    total_budget: int,
    total_reserved: int,
    total_base_compute: int,
    split_compute_bytes: int,
    loop_compute_factor: float,
    profile: OffloadLatencyProfile,
    boundary_model: str,
) -> Tuple[HybridOffloadBaseline, Tuple[HybridLayerDecision, ...]]:
    n = len(layers)
    eff_on_gpu = [
        (layers[i].expert_bytes == 0) or bool((on_gpu_mask >> i) & 1) for i in range(n)
    ]

    # Count GPU<->CPU boundary crossings and per-layer attribution.
    per_layer_cross = [0] * n
    total_cross = 0
    loop_cross = 0
    if boundary_model == "per_layer_expert":
        for i, lyr in enumerate(layers):
            if lyr.expert_bytes > 0 and not eff_on_gpu[i]:
                c = 2 * lyr.exec_count
                per_layer_cross[i] = c
                total_cross += c
                if is_loop_arr[i]:
                    loop_cross += c
    else:
        # contiguous_fused: graph enters from GPU (embeddings) and exits to GPU (lm_head).
        prev_gpu = True
        prev_idx: Optional[int] = None
        for idx in exec_order_idx:
            cur_gpu = eff_on_gpu[idx]
            if cur_gpu != prev_gpu:
                total_cross += 1
                if not cur_gpu:
                    per_layer_cross[idx] += 1
                    if is_loop_arr[idx]:
                        loop_cross += 1
                elif prev_idx is not None:
                    per_layer_cross[prev_idx] += 1
                    if is_loop_arr[prev_idx]:
                        loop_cross += 1
            prev_gpu = cur_gpu
            prev_idx = idx
        if not prev_gpu and prev_idx is not None:
            total_cross += 1
            per_layer_cross[prev_idx] += 1
            if is_loop_arr[prev_idx]:
                loop_cross += 1

    gpu_base_w = 0
    gpu_exp_w = 0
    cpu_exp_w = 0
    kv_tot = 0
    raw_nl_c = 0
    raw_lp_c = 0
    gpu_ben = 0.0
    cpu_ben = 0.0
    gpu_ids: List[str] = []
    cpu_ids: List[str] = []
    decisions: List[HybridLayerDecision] = []
    loop_total = 0
    loop_on_gpu = 0
    active_offload_bytes_per_tok = 0

    for i, lyr in enumerate(layers):
        kv_i = lyr.exec_count * lyr.kv_bytes_per_exec
        kv_tot += kv_i
        gpu_base_w += lyr.weight_bytes
        if is_loop_arr[i]:
            raw_lp_c += lyr.compute_bytes
            if lyr.expert_bytes > 0:
                loop_total += 1
                if eff_on_gpu[i]:
                    loop_on_gpu += 1
        else:
            raw_nl_c += lyr.compute_bytes

        ben_i = lyr.gpu_benefit
        if eff_on_gpu[i]:
            gpu_exp_w += lyr.expert_bytes
            gpu_ben += ben_i
            if lyr.expert_bytes > 0:
                gpu_ids.append(lyr.layer_id)
            g_b = lyr.weight_bytes + lyr.expert_bytes + kv_i
            c_b = 0
        else:
            cpu_exp_w += lyr.expert_bytes
            cpu_ben += ben_i
            cpu_ids.append(lyr.layer_id)
            g_b = lyr.weight_bytes + kv_i
            c_b = lyr.expert_bytes
            active_offload_bytes_per_tok += lyr.exec_count * lyr.effective_active_bytes

        decisions.append(
            HybridLayerDecision(
                layer_id=lyr.layer_id,
                experts_on_gpu=eff_on_gpu[i],
                exec_count=lyr.exec_count,
                is_loop_core=is_loop_arr[i],
                weight_bytes=lyr.weight_bytes,
                expert_bytes=lyr.expert_bytes,
                kv_bytes=kv_i,
                gpu_bytes=g_b,
                cpu_bytes=c_b,
                benefit=ben_i,
                benefit_per_byte=lyr.benefit_per_byte,
                boundary_crossings=per_layer_cross[i],
            )
        )

    comp = _gpu_compute_bytes(
        active=True,
        base_comp=total_base_compute,
        split_comp=split_compute_bytes,
        n_boundaries=total_cross,
        raw_nonloop_comp=raw_nl_c,
        raw_loop_comp=raw_lp_c,
        loop_compute_factor=loop_compute_factor,
        has_loop_block=any(is_loop_arr),
        loop_core_compute_bytes=0,
    )
    total_gpu = total_reserved + gpu_base_w + gpu_exp_w + kv_tot + comp
    headroom = total_budget - total_gpu
    tot_ben = gpu_ben + cpu_ben
    frac = (gpu_ben / tot_ben) if tot_ben > 0.0 else 1.0

    # Per-token offload latency estimate (microseconds, SI decimal GB/s).
    n_pairs = total_cross // 2
    if profile.offload_mode == "cpu_compute":
        act_b = profile.activation_bytes_per_boundary
        d2h_us = n_pairs * (act_b / (profile.pcie_d2h_gbps * 1e3))
        h2d_us = n_pairs * (act_b / (profile.pcie_h2d_gbps * 1e3))
        ddr_us = active_offload_bytes_per_tok / (profile.ddr4_stream_gbps * 1e3)
        sync_us = total_cross * profile.boundary_sync_us
        lat_us = d2h_us + h2d_us + ddr_us + sync_us
    else:
        h2d_w_us = active_offload_bytes_per_tok / (profile.pcie_h2d_gbps * 1e3)
        sync_us = total_cross * profile.boundary_sync_us
        lat_us = h2d_w_us + sync_us

    baseline = HybridOffloadBaseline(
        name=name,
        gpu_expert_layer_ids=tuple(gpu_ids),
        cpu_expert_layer_ids=tuple(cpu_ids),
        gpu_weight_bytes=gpu_base_w,
        gpu_expert_bytes=gpu_exp_w,
        cpu_expert_bytes=cpu_exp_w,
        kv_bytes=kv_tot,
        compute_bytes=comp,
        reserved_bytes=total_reserved,
        total_gpu_bytes=total_gpu,
        budget_bytes=total_budget,
        headroom_bytes=headroom,
        fits=(headroom >= 0),
        boundary_crossings=total_cross,
        loop_core_crossings=loop_cross,
        loop_core_layers_on_gpu=loop_on_gpu,
        loop_core_layers_total=loop_total,
        gpu_benefit=gpu_ben,
        cpu_benefit=cpu_ben,
        total_benefit=tot_ben,
        gpu_benefit_fraction=frac,
        estimated_offload_latency_us=lat_us,
    )
    return baseline, tuple(decisions)


def _prune_pareto_states(
    states: List[Tuple[int, float, int, int]],
    *,
    rel_tol: float = 1e-12,
) -> List[Tuple[int, float, int, int]]:
    """Prune strictly dominated ``(cost, benefit, crossings, mask)`` states.

    Uses relative floating-point tolerance ``rel_tol`` so both tiny and large
    ``hit_mass`` scales preserve exact optimality without order-dependent noise.
    """
    if len(states) <= 1:
        return states
    states.sort(key=lambda s: (s[0], -s[1], s[2], s[3]))
    pruned: List[Tuple[int, float, int, int]] = []
    best_ben = -1.0
    for st in states:
        cost, ben, cross, _mask = st
        tol = rel_tol * max(abs(ben), abs(best_ben)) if best_ben >= 0.0 else 0.0
        if ben + tol < best_ben:
            continue
        if best_ben < 0.0 or ben > best_ben + tol:
            best_ben = ben
            pruned.append(st)
            continue
        # Within relative tolerance of best_ben: keep only if strictly fewer crossings
        # than every prior state tied with ben (all prior states have cost <= st.cost).
        dominated = False
        for k in range(len(pruned) - 1, -1, -1):
            p_cost, p_ben, p_cross, _p_mask = pruned[k]
            ptol = rel_tol * max(abs(ben), abs(p_ben))
            if p_ben + ptol < ben:
                break
            if p_cross < cross:
                dominated = True
                break
            if p_cross == cross and (p_ben >= ben or p_cost <= cost):
                dominated = True
                break
        if not dominated:
            if ben > best_ben:
                best_ben = ben
            pruned.append(st)
    return pruned


def _solve_exact_knapsack_per_layer(
    items: Sequence[Tuple[int, int, float, int]],
    capacity: int,
    base_crossings: int,
    *,
    max_states: int = 120_000,
) -> Tuple[int, bool]:
    """Exact sparse Pareto-frontier 0-1 knapsack over ``(layer_idx, cost, benefit, cross_delta)``.

    Every item must have ``cost > 0``. Maximizes ``benefit``, then minimizes
    ``crossings``, then minimizes ``cost``, then smallest bitmask. If the sparse
    Pareto frontier exceeds ``max_states`` (adversarial unaligned byte sizes),
    falls back cleanly to a conservative ceil-quantized DP (preserving strict
    feasibility) and returns ``is_exact=False``.
    """
    if capacity <= 0 or not items:
        return (0, True)

    frontier: List[Tuple[int, float, int, int]] = [(0, 0.0, base_crossings, 0)]
    for idx, cost, ben, cross_delta in items:
        if cost > capacity:
            continue
        bit = 1 << idx
        added = [
            (c + cost, b + ben, cr + cross_delta, m | bit)
            for (c, b, cr, m) in frontier
            if c + cost <= capacity
        ]
        if not added:
            continue
        frontier = _prune_pareto_states(frontier + added)
        if len(frontier) > max_states:
            # Conservative ceil-bucket fallback (guaranteed feasible, marks is_exact=False).
            buckets = 16_384
            step = max(1, (capacity + buckets - 1) // buckets)
            cap_q = capacity // step
            # dp_b[w] = (benefit, -crossings, -exact_cost, -mask, exact_cost, mask)
            dp_b: List[Optional[Tuple[float, int, int, int]]] = [None] * (cap_q + 1)
            dp_b[0] = (0.0, base_crossings, 0, 0)
            for i2, c2, b2, cd2 in items:
                wq = (c2 + step - 1) // step
                if wq > cap_q:
                    continue
                bit2 = 1 << i2
                for w in range(cap_q, wq - 1, -1):
                    prev = dp_b[w - wq]
                    if prev is None:
                        continue
                    ec = prev[2] + c2
                    if ec > capacity:
                        continue
                    nb = prev[0] + b2
                    ncr = prev[1] + cd2
                    nm = prev[3] | bit2
                    cur = dp_b[w]
                    if cur is None or (nb, -ncr, -ec, -nm) > (
                        cur[0], -cur[1], -cur[2], -cur[3]
                    ):
                        dp_b[w] = (nb, ncr, ec, nm)
            best_q = max(
                (st for st in dp_b if st is not None),
                key=lambda s: (round(s[0], 12), -s[1], -s[2], -s[3]),
            )
            return (best_q[3], False)

    best = max(
        frontier,
        key=lambda s: (round(s[1], 12), -s[2], -s[0], -s[3]),
    )
    return (best[3], True)


def _is_simple_loop_runs(counts: Sequence[int]) -> Optional[List[Tuple[int, int, int]]]:
    """Return maximal contiguous runs ``[(lo, hi, count), ...]`` if adjacent
    ``count > 1`` runs have uniform count (no nested/mixed adjacent loops)."""
    runs: List[Tuple[int, int, int]] = []
    n = len(counts)
    i = 0
    while i < n:
        c = counts[i]
        j = i + 1
        while j < n and counts[j] == c:
            j += 1
        if c > 1 and runs and runs[-1][2] > 1:
            return None
        runs.append((i, j, c))
        i = j
    return runs


def _solve_contiguous_fused_dp(
    layers: Sequence[HybridLayerSpec],
    exec_order_idx: Sequence[int],
    is_loop_arr: Sequence[bool],
    pinned_gpu: Sequence[bool],
    total_budget: int,
    fixed_vram: int,
    split_compute_bytes: int,
    *,
    max_states: int = 80_000,
) -> Tuple[int, bool, bool]:
    """Exact DP for ``boundary_model='contiguous_fused'`` over sequential &
    disjoint flat-loop runs. Returns ``(mask, fits, is_exact)``."""
    n = len(layers)
    counts = [lyr.exec_count for lyr in layers]
    runs = _is_simple_loop_runs(counts)

    if runs is None:
        if n <= 16:
            # Exact brute force for small non-flat loops.
            best_key: Optional[Tuple[int, float, int, int, int]] = None
            best_mask = 0
            best_fits = False
            min_cost_mask = 0
            min_cost_val = 1 << 62
            offloadable = [i for i in range(n) if layers[i].expert_bytes > 0 and not pinned_gpu[i]]
            base_mask = sum((1 << i) for i in range(n) if layers[i].expert_bytes == 0 or pinned_gpu[i])
            for sub in range(1 << len(offloadable)):
                m = base_mask
                exp_b = 0
                ben = 0.0
                for k, idx in enumerate(offloadable):
                    if (sub >> k) & 1:
                        m |= 1 << idx
                for i in range(n):
                    if (m >> i) & 1:
                        exp_b += layers[i].expert_bytes
                        ben += layers[i].gpu_benefit
                prev_g = True
                cross = 0
                for idx in exec_order_idx:
                    cg = bool((m >> idx) & 1)
                    if cg != prev_g:
                        cross += 1
                    prev_g = cg
                if not prev_g:
                    cross += 1
                used = fixed_vram + exp_b + cross * split_compute_bytes
                if used < min_cost_val:
                    min_cost_val = used
                    min_cost_mask = m
                if used <= total_budget:
                    key = (1, round(ben, 12), -cross, -used, -m)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_mask = m
                        best_fits = True
            return (best_mask if best_fits else min_cost_mask, best_fits, True)
        # Larger non-flat loop: treat each layer sequentially with adjacent edge multiplicity 1.
        runs = [(i, i + 1, 1) for i in range(n)]
        exact_flag = False
    else:
        exact_flag = True

    # State dict keyed by prev_gpu in {0, 1}: list of (cost, benefit, crossings, mask).
    cur: Dict[int, List[Tuple[int, float, int, int]]] = {
        1: [(fixed_vram, 0.0, 0, 0)],
        0: [],
    }
    min_used_cur: Dict[int, Tuple[int, int]] = {1: (fixed_vram, 0)}

    for lo, hi, cnt in runs:
        if cnt == 1 or (hi - lo) == 1:
            # Single-pass run or 1-layer loop (self-loop adds 0 cross-device edges).
            for idx in range(lo, hi):
                lyr = layers[idx]
                choices = (1,) if (lyr.expert_bytes == 0 or pinned_gpu[idx]) else (0, 1)
                nxt: Dict[int, List[Tuple[int, float, int, int]]] = {0: [], 1: []}
                nxt_min: Dict[int, Tuple[int, int]] = {}
                for pg in (0, 1):
                    st_list = cur[pg]
                    for cg in choices:
                        add_cr = 1 if pg != cg else 0
                        add_cost = (lyr.expert_bytes if cg else 0) + add_cr * split_compute_bytes
                        add_ben = lyr.gpu_benefit if cg else 0.0
                        bit = (1 << idx) if cg else 0
                        for c, b, cr, m in st_list:
                            nc = c + add_cost
                            if nc <= total_budget:
                                nxt[cg].append((nc, b + add_ben, cr + add_cr, m | bit))
                        if pg in min_used_cur:
                            mc, mm = min_used_cur[pg]
                            cand_m = (mc + add_cost, mm | bit)
                            if cg not in nxt_min or cand_m < nxt_min[cg]:
                                nxt_min[cg] = cand_m
                for cg in (0, 1):
                    nxt[cg] = _prune_pareto_states(nxt[cg])
                    if len(nxt[cg]) > max_states:
                        exact_flag = False
                        nxt[cg] = nxt[cg][:: max(1, len(nxt[cg]) // max_states)]
                cur = nxt
                min_used_cur = nxt_min
        else:
            # Multi-layer flat loop [lo, hi) executed cnt times.
            # Track (start_gpu, prev_gpu) inside the loop; close loopback (cnt - 1) at hi - 1.
            l_cur: Dict[Tuple[int, int], List[Tuple[int, float, int, int]]] = {}
            l_min: Dict[Tuple[int, int], Tuple[int, int]] = {}
            first = layers[lo]
            f_choices = (1,) if (first.expert_bytes == 0 or pinned_gpu[lo]) else (0, 1)
            for pg in (0, 1):
                for sg in f_choices:
                    add_cr = 1 if pg != sg else 0
                    add_cost = (first.expert_bytes if sg else 0) + add_cr * split_compute_bytes
                    add_ben = first.gpu_benefit if sg else 0.0
                    bit = (1 << lo) if sg else 0
                    dst = l_cur.setdefault((sg, sg), [])
                    for c, b, cr, m in cur[pg]:
                        nc = c + add_cost
                        if nc <= total_budget:
                            dst.append((nc, b + add_ben, cr + add_cr, m | bit))
                    if pg in min_used_cur:
                        mc, mm = min_used_cur[pg]
                        cand_m = (mc + add_cost, mm | bit)
                        if (sg, sg) not in l_min or cand_m < l_min[(sg, sg)]:
                            l_min[(sg, sg)] = cand_m
            for k in list(l_cur):
                l_cur[k] = _prune_pareto_states(l_cur[k])

            for idx in range(lo + 1, hi):
                lyr = layers[idx]
                choices = (1,) if (lyr.expert_bytes == 0 or pinned_gpu[idx]) else (0, 1)
                is_last = idx == (hi - 1)
                l_nxt: Dict[Tuple[int, int], List[Tuple[int, float, int, int]]] = {}
                l_nxt_min: Dict[Tuple[int, int], Tuple[int, int]] = {}
                for (sg, pg), st_list in l_cur.items():
                    for cg in choices:
                        add_cr = cnt if pg != cg else 0
                        if is_last and cg != sg:
                            add_cr += cnt - 1
                        add_cost = (lyr.expert_bytes if cg else 0) + add_cr * split_compute_bytes
                        add_ben = lyr.gpu_benefit if cg else 0.0
                        bit = (1 << idx) if cg else 0
                        dst = l_nxt.setdefault((sg, cg), [])
                        for c, b, cr, m in st_list:
                            nc = c + add_cost
                            if nc <= total_budget:
                                dst.append((nc, b + add_ben, cr + add_cr, m | bit))
                for (sg, pg), (mc, mm) in l_min.items():
                    for cg in choices:
                        add_cr = cnt if pg != cg else 0
                        if is_last and cg != sg:
                            add_cr += cnt - 1
                        add_cost = (lyr.expert_bytes if cg else 0) + add_cr * split_compute_bytes
                        bit = (1 << idx) if cg else 0
                        cand_m = (mc + add_cost, mm | bit)
                        if (sg, cg) not in l_nxt_min or cand_m < l_nxt_min[(sg, cg)]:
                            l_nxt_min[(sg, cg)] = cand_m
                for k in list(l_nxt):
                    l_nxt[k] = _prune_pareto_states(l_nxt[k])
                    if len(l_nxt[k]) > max_states:
                        exact_flag = False
                        l_nxt[k] = l_nxt[k][:: max(1, len(l_nxt[k]) // max_states)]
                l_cur = l_nxt
                l_min = l_nxt_min

            cur = {0: [], 1: []}
            min_used_cur = {}
            for (_sg, pg), st_list in l_cur.items():
                cur[pg].extend(st_list)
            for pg in (0, 1):
                cur[pg] = _prune_pareto_states(cur[pg])
            for (_sg, pg), cm in l_min.items():
                if pg not in min_used_cur or cm < min_used_cur[pg]:
                    min_used_cur[pg] = cm

    # Close graph back to GPU lm_head.
    final_states: List[Tuple[int, float, int, int]] = []
    for pg in (0, 1):
        add_cr = 1 if pg == 0 else 0
        add_cost = add_cr * split_compute_bytes
        for c, b, cr, m in cur[pg]:
            nc = c + add_cost
            if nc <= total_budget:
                final_states.append((nc, b, cr + add_cr, m))

    if final_states:
        best = max(final_states, key=lambda s: (round(s[1], 12), -s[2], -s[0], -s[3]))
        return (best[3], True, exact_flag)

    best_infeas = min(
        ((mc + (split_compute_bytes if pg == 0 else 0), mm) for pg, (mc, mm) in min_used_cur.items()),
        key=lambda x: x,
    )
    return (best_infeas[1], False, exact_flag)


def plan_hybrid_expert_offload(
    layers: Sequence[HybridLayerSpec],
    gpu_vram_budgets_bytes: Union[int, Sequence[int]],
    *,
    reserved_bytes_per_gpu: Optional[Union[int, Sequence[int]]] = None,
    base_compute_bytes: Union[int, Sequence[int]] = 0,
    split_compute_bytes: Optional[int] = None,
    loop_compute_factor: float = 1.0,
    inter_gpu_split_compute_bytes: int = 0,
    latency_profile: OffloadLatencyProfile = DEFAULT_OFFLOAD_PROFILE_X8,
    boundary_model: str = "per_layer_expert",
    contiguous_gpu: bool = False,
    pin_loop_core: bool = False,
    strict: bool = False,
) -> HybridOffloadPlan:
    """Select which physical MoE layers keep routed experts on GPU vs CPU host RAM.

    Maximizes GPU-resident ``sum(exec_count * hit_mass)`` subject to dynamic
    VRAM constraints ``weight_bytes + kv_bytes + compute_bytes(splits) <= budget``,
    explicitly accounting for the GPU<->CPU graph-split compute buffers created
    by offloading layers (especially inside multi-pass looped cores).

    Compares the optimal DP plan against three apples-to-apples baselines:
      - ``greedy_baseline``: density ranking ``(exec_count * hit_mass) / expert_bytes``
      - ``all_cpu_baseline``: naive ``all_exps=CPU`` (maximum loop-core splits & compute bloat)
      - ``all_gpu_baseline``: zero offload (shows exact OOM delta when weights exceed VRAM)

    When multiple GPU budgets are provided (``len(gpu_vram_budgets_bytes) >= 2``),
    also produces and verifies a concrete per-GPU assignment via
    :func:`plan_physical_block_split`, tightening CPU offload if discrete
    inter-GPU partitioning introduces fragmentation or inter-GPU split overhead.
    """
    if not layers:
        raise ValueError("layers must be non-empty")
    seen_ids: Set[str] = set()
    for lyr in layers:
        if lyr.layer_id in seen_ids:
            raise ValueError(f"Duplicate HybridLayerSpec layer_id={lyr.layer_id!r}")
        seen_ids.add(lyr.layer_id)

    if boundary_model not in VALID_BOUNDARY_MODELS:
        raise ValueError(
            f"Unsupported boundary_model={boundary_model!r}; "
            f"expected one of {VALID_BOUNDARY_MODELS}"
        )

    if isinstance(gpu_vram_budgets_bytes, (int, bool)):
        budgets = (_check_strict_int("gpu_vram_budgets_bytes", gpu_vram_budgets_bytes, min_value=1),)
    else:
        budgets = tuple(
            _check_strict_int("gpu_vram_budgets_bytes element", b, min_value=1)
            for b in gpu_vram_budgets_bytes
        )
        if not budgets:
            raise ValueError("gpu_vram_budgets_bytes must be non-empty")
    num_gpus = len(budgets)
    total_budget = sum(budgets)

    if reserved_bytes_per_gpu is None:
        reserved = tuple(0 for _ in range(num_gpus))
    elif isinstance(reserved_bytes_per_gpu, (int, bool)):
        rv = _check_strict_int("reserved_bytes_per_gpu", reserved_bytes_per_gpu, min_value=0)
        reserved = tuple(rv for _ in range(num_gpus))
    else:
        reserved = tuple(
            _check_strict_int("reserved_bytes_per_gpu element", r, min_value=0)
            for r in reserved_bytes_per_gpu
        )
        if len(reserved) != num_gpus:
            raise ValueError(
                f"reserved_bytes_per_gpu length ({len(reserved)}) != num_gpus ({num_gpus})"
            )
    total_reserved = sum(reserved)

    base_comp = _resolve_base_compute(base_compute_bytes, num_gpus)
    total_base_comp = sum(base_comp)
    split_comp = (
        latency_profile.split_compute_bytes
        if split_compute_bytes is None
        else _check_strict_int("split_compute_bytes", split_compute_bytes, min_value=0)
    )
    igpu_split_comp = _check_strict_int(
        "inter_gpu_split_compute_bytes", inter_gpu_split_compute_bytes, min_value=0
    )
    loop_fac = _check_positive_finite("loop_compute_factor", loop_compute_factor)

    n = len(layers)
    ids = [lyr.layer_id for lyr in layers]
    counts = [lyr.exec_count for lyr in layers]
    id_to_idx = {lid: i for i, lid in enumerate(ids)}
    exec_order_str = _synthesize_loop_execution_order(ids, counts)
    exec_order_idx = tuple(id_to_idx[lid] for lid in exec_order_str)
    is_loop_arr = [(lyr.is_loop_core or lyr.exec_count > 1) for lyr in layers]
    pinned_gpu = [
        (lyr.expert_bytes == 0) or (pin_loop_core and is_loop_arr[i])
        for i, lyr in enumerate(layers)
    ]

    dense_mask = sum((1 << i) for i in range(n) if layers[i].expert_bytes == 0)
    all_gpu_mask = (1 << n) - 1

    def _eval(name: str, mask: int) -> Tuple[HybridOffloadBaseline, Tuple[HybridLayerDecision, ...]]:
        return _score_hybrid_mask(
            name=name,
            on_gpu_mask=mask,
            layers=layers,
            exec_order_idx=exec_order_idx,
            is_loop_arr=is_loop_arr,
            total_budget=total_budget,
            total_reserved=total_reserved,
            total_base_compute=total_base_comp,
            split_compute_bytes=split_comp,
            loop_compute_factor=loop_fac,
            profile=latency_profile,
            boundary_model=boundary_model,
        )

    all_cpu_base, _ = _eval("all_exps_cpu", dense_mask)
    all_gpu_base, _ = _eval("all_gpu", all_gpu_mask)

    # Greedy density baseline: rank by benefit_per_byte = (exec_count * hit_mass) / expert_bytes.
    greedy_mask = sum((1 << i) for i in range(n) if pinned_gpu[i])
    greedy_candidates = sorted(
        (i for i in range(n) if not pinned_gpu[i]),
        key=lambda i: (-layers[i].benefit_per_byte, -layers[i].exec_count, -layers[i].gpu_benefit, i),
    )
    for idx in greedy_candidates:
        cand_mask = greedy_mask | (1 << idx)
        cand_b, _ = _eval("greedy_cand", cand_mask)
        cur_b, _ = _eval("greedy_cur", greedy_mask)
        if cand_b.fits or cand_b.total_gpu_bytes < cur_b.total_gpu_bytes:
            greedy_mask = cand_mask
    greedy_base, _ = _eval("greedy_density", greedy_mask)

    raw_nl_c = sum(lyr.compute_bytes for i, lyr in enumerate(layers) if not is_loop_arr[i])
    raw_lp_c = sum(lyr.compute_bytes for i, lyr in enumerate(layers) if is_loop_arr[i])
    fixed_comp_no_split = _gpu_compute_bytes(
        active=True,
        base_comp=total_base_comp,
        split_comp=0,
        n_boundaries=0,
        raw_nonloop_comp=raw_nl_c,
        raw_loop_comp=raw_lp_c,
        loop_compute_factor=loop_fac,
        has_loop_block=any(is_loop_arr),
        loop_core_compute_bytes=0,
    )
    fixed_vram_no_split = (
        total_reserved
        + sum(lyr.weight_bytes + lyr.exec_count * lyr.kv_bytes_per_exec for lyr in layers)
        + fixed_comp_no_split
    )

    is_exact = True
    strategy: str

    if contiguous_gpu:
        strategy = "exact_contiguous_window"
        req_mask = sum((1 << i) for i in range(n) if pinned_gpu[i])
        best_c_key: Optional[Tuple[int, float, int, int, int]] = None
        opt_mask = req_mask
        min_vram = 1 << 62
        min_mask = req_mask
        candidates_masks: Set[int] = {req_mask}
        for lo in range(n):
            win = req_mask
            for hi in range(lo, n):
                win |= 1 << hi
                candidates_masks.add(win)
        for cm in sorted(candidates_masks):
            cb, _ = _eval("win", cm)
            if cb.total_gpu_bytes < min_vram:
                min_vram = cb.total_gpu_bytes
                min_mask = cm
            if cb.fits:
                key = (1, round(cb.gpu_benefit, 12), -cb.boundary_crossings, -cb.total_gpu_bytes, -cm)
                if best_c_key is None or key > best_c_key:
                    best_c_key = key
                    opt_mask = cm
        if best_c_key is None:
            opt_mask = min_mask
    elif boundary_model == "per_layer_expert":
        strategy = "exact_knapsack_dp"
        # Start from pinned layers on GPU and remaining offloadable layers on CPU.
        # Moving layer i from CPU -> GPU changes VRAM by:
        #   delta_i = expert_bytes_i - 2 * exec_count_i * split_compute_bytes.
        # Any item with delta_i <= 0 is strictly VRAM-free (or VRAM-saving!) and
        # reduces boundary crossings while adding >= 0 benefit -> always keep on GPU.
        base_mask = sum((1 << i) for i in range(n) if pinned_gpu[i])
        pos_items: List[Tuple[int, int, float, int]] = []
        for i, lyr in enumerate(layers):
            if pinned_gpu[i]:
                continue
            cross_save = 2 * lyr.exec_count
            delta_b = lyr.expert_bytes - cross_save * split_comp
            if delta_b <= 0:
                base_mask |= 1 << i
            else:
                pos_items.append((i, delta_b, lyr.gpu_benefit, -cross_save))

        base_eval, _ = _eval("base", base_mask)
        if base_eval.fits:
            add_mask, is_exact = _solve_exact_knapsack_per_layer(
                pos_items,
                base_eval.headroom_bytes,
                base_eval.boundary_crossings,
            )
            opt_mask = base_mask | add_mask
            if not is_exact:
                strategy = "bucketed_knapsack_dp"
        else:
            opt_mask = base_mask
    else:
        strategy = "exact_fused_boundary_dp"
        opt_mask, _fits_cf, is_exact = _solve_contiguous_fused_dp(
            layers,
            exec_order_idx,
            is_loop_arr,
            pinned_gpu,
            total_budget,
            fixed_vram_no_split,
            split_comp,
        )
        if not is_exact:
            strategy = "pruned_fused_boundary_dp"

    # For multi-GPU budgets, verify an actual discrete per-GPU placement via
    # plan_physical_block_split(). If fragmentation or inter-GPU split overhead
    # causes a GPU to overflow, conservatively offload the lowest benefit-per-byte
    # unpinned GPU layer until every GPU fits (or no more unpinned layers remain).
    gpu_split_plan: Optional[PhysicalBlockSplitPlan] = None
    if num_gpus >= 2:
        def _build_mgpu_plan(mask: int) -> PhysicalBlockSplitPlan:
            _b_tmp, decs_tmp = _eval("mgpu_tmp", mask)
            # Offload boundary split compute is already unrolled across loop passes;
            # apply loop_compute_factor only to intrinsic lyr.compute_bytes.
            pre_scale_loop = loop_fac != 1.0 and split_comp > 0
            pblocks = [
                PhysicalBlockSpec(
                    block_id=lyr.layer_id,
                    weight_bytes=lyr.weight_bytes + (lyr.expert_bytes if decs_tmp[i].experts_on_gpu else 0),
                    kv_bytes_per_exec=lyr.kv_bytes_per_exec,
                    compute_bytes=(
                        (
                            int(math.ceil(lyr.compute_bytes * loop_fac))
                            if (pre_scale_loop and is_loop_arr[i])
                            else lyr.compute_bytes
                        )
                        + decs_tmp[i].boundary_crossings * split_comp
                    ),
                    exec_count=lyr.exec_count,
                    is_loop_core=is_loop_arr[i],
                )
                for i, lyr in enumerate(layers)
            ]
            return plan_physical_block_split(
                pblocks,
                budgets,
                execution_order=exec_order_str,
                reserved_bytes_per_gpu=reserved,
                kv_follows_owner=True,
                contiguous=True,
                strict=False,
                base_compute_bytes=base_comp,
                split_compute_bytes=igpu_split_comp,
                loop_compute_factor=1.0 if pre_scale_loop else loop_fac,
            )

        gpu_split_plan = _build_mgpu_plan(opt_mask)
        adjusted = False
        while not gpu_split_plan.fits:
            # Pick lowest density unpinned GPU-resident layer whose removal shrinks GPU VRAM.
            removable = [
                i
                for i in range(n)
                if not pinned_gpu[i] and bool((opt_mask >> i) & 1)
            ]
            if not removable:
                break
            if boundary_model == "per_layer_expert":
                removable = [
                    i for i in removable if layers[i].expert_bytes > 2 * layers[i].exec_count * split_comp
                ]
                if not removable:
                    break
            drop_i = min(
                removable,
                key=lambda i: (layers[i].benefit_per_byte, layers[i].exec_count, -layers[i].expert_bytes, -i),
            )
            opt_mask &= ~(1 << drop_i)
            adjusted = True
            gpu_split_plan = _build_mgpu_plan(opt_mask)
        if adjusted:
            is_exact = False
            strategy = f"{strategy}_mgpu_adjusted"

    opt_eval, opt_decisions = _eval("optimal", opt_mask)
    if gpu_split_plan is not None:
        # Match per-GPU split accounting exactly (including inter-GPU split buffers
        # and idle GPUs carrying zero active base_compute_bytes).
        final_comp = gpu_split_plan.total_compute_bytes
        final_total_gpu = sum(a.total_used_bytes for a in gpu_split_plan.assignments)
        final_headroom = min(a.headroom_bytes for a in gpu_split_plan.assignments)
        final_fits = gpu_split_plan.fits
    else:
        final_comp = opt_eval.compute_bytes
        final_total_gpu = opt_eval.total_gpu_bytes
        final_headroom = opt_eval.headroom_bytes
        final_fits = opt_eval.fits

    plan = HybridOffloadPlan(
        strategy=strategy,
        boundary_model=boundary_model,
        is_exact=is_exact,
        gpu_vram_budgets_bytes=budgets,
        total_budget_bytes=total_budget,
        decisions=opt_decisions,
        gpu_expert_layer_ids=opt_eval.gpu_expert_layer_ids,
        cpu_expert_layer_ids=opt_eval.cpu_expert_layer_ids,
        gpu_weight_bytes=opt_eval.gpu_weight_bytes,
        gpu_expert_bytes=opt_eval.gpu_expert_bytes,
        cpu_expert_bytes=opt_eval.cpu_expert_bytes,
        kv_bytes=opt_eval.kv_bytes,
        compute_bytes=final_comp,
        reserved_bytes=opt_eval.reserved_bytes,
        total_gpu_bytes=final_total_gpu,
        headroom_bytes=final_headroom,
        fits=final_fits,
        boundary_crossings=opt_eval.boundary_crossings,
        loop_core_crossings=opt_eval.loop_core_crossings,
        loop_core_layers_on_gpu=opt_eval.loop_core_layers_on_gpu,
        loop_core_layers_total=opt_eval.loop_core_layers_total,
        gpu_benefit=opt_eval.gpu_benefit,
        cpu_benefit=opt_eval.cpu_benefit,
        total_benefit=opt_eval.total_benefit,
        gpu_benefit_fraction=opt_eval.gpu_benefit_fraction,
        estimated_offload_latency_us=opt_eval.estimated_offload_latency_us,
        greedy_baseline=greedy_base,
        all_cpu_baseline=all_cpu_base,
        all_gpu_baseline=all_gpu_base,
        gpu_split_plan=gpu_split_plan,
    )
    if strict and not plan.fits:
        raise ValueError(
            f"Hybrid expert offload infeasible for budget(s) {list(budgets)}: "
            f"min_total_gpu_bytes={plan.total_gpu_bytes}, headroom_bytes={plan.headroom_bytes}"
        )
    return plan
