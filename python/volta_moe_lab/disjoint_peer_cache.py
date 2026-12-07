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
   state to the owning GPU). Avoids GPU-0 OOM and core weight duplication
   caused by naive logical-layer splitting.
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


def _count_transitions(seq: Sequence[int]) -> int:
    return sum(1 for a, b in zip(seq, seq[1:]) if a != b)


def _compute_naive_logical_baseline(
    spec_map: Mapping[str, PhysicalBlockSpec],
    exec_order: Sequence[str],
    budgets: Tuple[int, ...],
    reserved: Tuple[int, ...],
    unique_weight_total: int,
) -> NaiveLogicalSplitBaseline:
    g = len(budgets)
    n_log = len(exec_order)
    base_q, rem = divmod(n_log, g)
    counts: List[int] = []
    w_bytes: List[int] = []
    kv_bytes: List[int] = []
    tot_bytes: List[int] = []
    oom: List[int] = []
    cursor = 0
    for r in range(g):
        cnt = base_q + (1 if r < rem else 0)
        sl = exec_order[cursor : cursor + cnt]
        cursor += cnt
        counts.append(cnt)
        seen = set(sl)
        wb = sum(spec_map[bid].weight_bytes for bid in seen)
        kv = sum(spec_map[bid].kv_bytes_per_exec for bid in sl)
        act = max((spec_map[bid].activation_bytes for bid in seen), default=0)
        used = reserved[r] + wb + kv + act
        w_bytes.append(wb)
        kv_bytes.append(kv)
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
) -> PhysicalBlockSplitPlan:
    """Split physical weight blocks across homogeneous or heterogeneous GPUs.

    Deduplicates looped / weight-tied layers by ``block_id`` so each physical
    weight block is placed on *exactly one* GPU (``weight_bytes`` counted once),
    while dynamic KV / recurrence state is charged per logical execution
    (``exec_count * kv_bytes_per_exec``) when ``kv_follows_owner=True``.

    Parameters
    ----------
    blocks:
        Unique physical block definitions.
    gpu_vram_budgets_bytes:
        Per-GPU total VRAM budget in bytes (homogeneous or heterogeneous).
    execution_order:
        Unrolled logical sequence of ``block_id``s (for example,
        ``prelude + core * T + coda`` for a ``T``-iteration looped model).
        Defaults to ``[b.block_id for b in blocks]``.
    reserved_bytes_per_gpu:
        Optional fixed per-GPU overhead (embeddings, ``lm_head``, CUDA context,
        scratch workspaces). Defaults to zeros.
    kv_follows_owner:
        When ``True`` (default), each execution of a tied block stores its
        separate KV cache state on the GPU owning that physical weight block.
    contiguous:
        When ``True`` (default), finds the globally optimal contiguous partition
        of unique blocks (in first-appearance order) minimizing overflow, then
        peak utilization ratio ``max_g(used_g / budget_g)``, then cross-GPU
        handoffs along ``execution_order``. When ``False``, uses deterministic
        min-utilization LPT bin packing for tight heterogeneous fits.
    strict:
        When ``True``, raises ``ValueError`` if the resulting split exceeds any
        GPU's VRAM budget.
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

    spec_map: Dict[str, PhysicalBlockSpec] = {}
    for spec in blocks:
        if spec.block_id in spec_map:
            raise ValueError(f"Duplicate PhysicalBlockSpec block_id={spec.block_id!r}")
        spec_map[spec.block_id] = spec

    if execution_order is None:
        exec_order = tuple(b.block_id for b in blocks)
    else:
        exec_order = tuple(str(bid) for bid in execution_order)
        for bid in exec_order:
            if bid not in spec_map:
                raise ValueError(
                    f"execution_order references unknown block_id={bid!r}"
                )

    # First-appearance order of unique blocks executed, followed by any unexecuted blocks.
    ordered_ids: List[str] = []
    exec_counts: Dict[str, int] = {b.block_id: 0 for b in blocks}
    seen_order: Set[str] = set()
    for bid in exec_order:
        exec_counts[bid] += 1
        if bid not in seen_order:
            seen_order.add(bid)
            ordered_ids.append(bid)
    for b in blocks:
        if b.block_id not in seen_order:
            seen_order.add(b.block_id)
            ordered_ids.append(b.block_id)

    n_blocks = len(ordered_ids)
    w_arr = [spec_map[bid].weight_bytes for bid in ordered_ids]
    kv_arr = [
        (exec_counts[bid] * spec_map[bid].kv_bytes_per_exec) if kv_follows_owner else 0
        for bid in ordered_ids
    ]
    act_arr = [spec_map[bid].activation_bytes for bid in ordered_ids]
    unique_weight_total = sum(w_arr)
    total_kv = sum(kv_arr)

    naive = _compute_naive_logical_baseline(
        spec_map, exec_order, budgets, reserved, unique_weight_total
    )

    gpu_blocks: List[List[str]]
    if n_blocks == 0:
        gpu_blocks = [[] for _ in range(num_gpus)]
    elif num_gpus == 1:
        gpu_blocks = [list(ordered_ids)]
    elif contiguous:
        # Prefix sums for O(1) slice weight & KV lookups.
        pw = [0] * (n_blocks + 1)
        pk = [0] * (n_blocks + 1)
        for i in range(n_blocks):
            pw[i + 1] = pw[i] + w_arr[i]
            pk[i + 1] = pk[i] + kv_arr[i]

        # Precompute range max activation bytes: max_act[i][j] for slice [i, j).
        max_act = [[0] * (n_blocks + 1) for _ in range(n_blocks + 1)]
        for i in range(n_blocks):
            cur = 0
            row = max_act[i]
            for j in range(i + 1, n_blocks + 1):
                if act_arr[j - 1] > cur:
                    cur = act_arr[j - 1]
                row[j] = cur

        def _slice_cost(g_idx: int, lo: int, hi: int) -> Tuple[int, float, int]:
            wb = pw[hi] - pw[lo]
            kv = pk[hi] - pk[lo]
            act = max_act[lo][hi] if hi > lo else 0
            used = reserved[g_idx] + wb + kv + act
            ovf = 1 if used > budgets[g_idx] else 0
            util = used / float(budgets[g_idx])
            return (ovf, util, used)

        # Transition matrix between consecutive unique-order indices along execution_order.
        id_to_pos = {bid: idx for idx, bid in enumerate(ordered_ids)}
        exec_edges: List[Tuple[int, int]] = [
            (id_to_pos[a], id_to_pos[b]) for a, b in zip(exec_order, exec_order[1:]) if a != b
        ]

        # Exact DP over (gpu_count g in 1..num_gpus, prefix_len j in 0..n_blocks).
        # Tracks (any_overflow, max_util_rounded, max_util, internal_cut_penalty, max_used, splits).
        inf_key = (2, float("inf"), float("inf"), 1 << 60, 1 << 62, ())
        dp: List[List[Tuple[int, float, float, int, int, Tuple[int, ...]]]] = [
            [inf_key] * (n_blocks + 1) for _ in range(num_gpus + 1)
        ]
        # Precompute cut_weight[lo][hi]: edges crossing between [0, lo) and [lo, hi) is lower bound;
        # even simpler: for each block pair (u, v), an edge crosses iff u and v land on different GPUs.
        # Within slice [lo, hi), edges with BOTH endpoints in [lo, hi) are SAVED (kept local).
        edge_counts: Dict[Tuple[int, int], int] = {}
        total_edges = len(exec_edges)
        for u, v in exec_edges:
            a, b = (u, v) if u < v else (v, u)
            edge_counts[(a, b)] = edge_counts.get((a, b), 0) + 1

        saved_in_slice = [[0] * (n_blocks + 1) for _ in range(n_blocks + 1)]
        for (a, b), cnt in edge_counts.items():
            for lo in range(0, a + 1):
                row = saved_in_slice[lo]
                for hi in range(b + 1, n_blocks + 1):
                    row[hi] += cnt

        for j in range(n_blocks + 1):
            ovf, util, used = _slice_cost(0, 0, j)
            saved = saved_in_slice[0][j]
            dp[1][j] = (ovf, round(util, 12), util, total_edges - saved, used, (j,))

        for g in range(2, num_gpus + 1):
            prev = dp[g - 1]
            cur_row = dp[g]
            for j in range(n_blocks + 1):
                best = inf_key
                for i in range(j + 1):
                    p_ovf, _p_ur, p_u, p_cut, p_used, p_sp = prev[i]
                    if p_ovf == 2:
                        continue
                    s_ovf, s_u, s_used = _slice_cost(g - 1, i, j)
                    c_ovf = 1 if (p_ovf or s_ovf) else 0
                    c_u = p_u if p_u >= s_u else s_u
                    c_cut = p_cut - saved_in_slice[i][j]
                    c_used = p_used if p_used >= s_used else s_used
                    cand = (c_ovf, round(c_u, 12), c_u, c_cut, c_used, p_sp + (j,))
                    if cand < best:
                        best = cand
                cur_row[j] = best

        splits = dp[num_gpus][n_blocks][5]
        gpu_blocks = []
        lo = 0
        for hi in splits:
            gpu_blocks.append(ordered_ids[lo:hi])
            lo = hi
    else:
        # Non-contiguous deterministic LPT bin packing minimizing post-placement utilization.
        gpu_blocks = [[] for _ in range(num_gpus)]
        g_w = [0] * num_gpus
        g_kv = [0] * num_gpus
        g_act = [0] * num_gpus
        items = sorted(
            range(n_blocks),
            key=lambda i: (-(w_arr[i] + kv_arr[i]), -act_arr[i], i),
        )
        for idx in items:
            def _place_key(r: int) -> Tuple[int, float, int, int]:
                new_used = (
                    reserved[r]
                    + g_w[r]
                    + w_arr[idx]
                    + g_kv[r]
                    + kv_arr[idx]
                    + max(g_act[r], act_arr[idx])
                )
                ovf = 1 if new_used > budgets[r] else 0
                return (ovf, new_used / float(budgets[r]), new_used, r)

            tgt = min(range(num_gpus), key=_place_key)
            gpu_blocks[tgt].append(ordered_ids[idx])
            g_w[tgt] += w_arr[idx]
            g_kv[tgt] += kv_arr[idx]
            if act_arr[idx] > g_act[tgt]:
                g_act[tgt] = act_arr[idx]
        # Keep each GPU's block list in canonical first-appearance order.
        order_pos = {bid: i for i, bid in enumerate(ordered_ids)}
        for bl in gpu_blocks:
            bl.sort(key=lambda bid: order_pos[bid])

    block_to_gpu: Dict[str, int] = {}
    assignments: List[GpuBlockAssignment] = []
    overflow_gpus: List[int] = []
    max_util = 0.0
    for r in range(num_gpus):
        bids = tuple(gpu_blocks[r])
        for bid in bids:
            block_to_gpu[bid] = r
        wb = sum(spec_map[bid].weight_bytes for bid in bids)
        kv = sum(
            (exec_counts[bid] * spec_map[bid].kv_bytes_per_exec)
            if kv_follows_owner
            else 0
            for bid in bids
        )
        act = max((spec_map[bid].activation_bytes for bid in bids), default=0)
        log_cnt = sum(exec_counts[bid] for bid in bids)
        used = reserved[r] + wb + kv + act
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
            )
        )

    logical_gpus = tuple(block_to_gpu[bid] for bid in exec_order)
    transitions = _count_transitions(logical_gpus)
    fits = not overflow_gpus

    plan = PhysicalBlockSplitPlan(
        assignments=tuple(assignments),
        block_to_gpu=block_to_gpu,
        logical_layer_gpus=logical_gpus,
        unique_block_count=n_blocks,
        logical_layer_count=len(exec_order),
        total_unique_weight_bytes=unique_weight_total,
        total_kv_bytes=total_kv,
        cross_gpu_transitions=transitions,
        max_utilization=max_util,
        fits=fits,
        overflow_gpus=tuple(overflow_gpus),
        naive_logical=naive,
        weight_bytes_saved_vs_naive=naive.duplicated_weight_bytes,
    )
    if strict and not fits:
        raise ValueError(
            f"Physical block split overflows GPU(s) {overflow_gpus}: "
            f"used={[a.total_used_bytes for a in assignments]} vs budgets={list(budgets)}"
        )
    return plan
