"""Idea 4: Topology-Aware 1-Hop Neighbor Borrowing & 2-Step Binomial Relay (Replacing NVSwitch Multicast)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .config import LabTopologyConfig, load_topology_config
from .idea2_mini_megamoe import PyRoutePlan, plan_llep_reference


@dataclass
class RelayScheduleReport:
    topology_name: str
    world_size: int
    raw_imbalance: float
    balanced_imbalance: float
    stage1_direct_pushes: int
    stage2_relayed_pushes: int
    max_owner_fanout_naive: int
    max_owner_fanout_with_relay: int
    plan: PyRoutePlan


class TopologyPlanner:
    """Plans 1-hop & 2-step binomial relay replication schedules for 2x and 8x V100 topologies."""

    def __init__(self, topo: LabTopologyConfig) -> None:
        self.topo = topo

    @classmethod
    def for_profile(cls, profile: str = "8x_v100_sxm2") -> "TopologyPlanner":
        return cls(load_topology_config(profile))

    def plan_and_summarize(self, count_matrix: List[List[int]]) -> RelayScheduleReport:
        plan = plan_llep_reference(count_matrix, self.topo)
        ws = self.topo.world_size
        num_exp = len(count_matrix[0])
        exp_per_rank = (num_exp + ws - 1) // ws

        raw_rank_loads = [0] * ws
        for r in range(ws):
            for e in range(num_exp):
                raw_rank_loads[e // exp_per_rank] += count_matrix[r][e]
        mean_load = max(sum(raw_rank_loads) / ws, 1e-6)
        raw_imb = max(raw_rank_loads) / mean_load
        bal_imb = max(plan.rank_total_load) / mean_load

        stage1 = 0
        stage2 = 0
        naive_fanout: Dict[int, int] = {}
        relay_fanout: Dict[int, int] = {}
        for _dst, slots in plan.foreign_slots.items():
            for _exp_id, src_rank, _off, _cnt, relay_parent in slots:
                naive_fanout[src_rank] = naive_fanout.get(src_rank, 0) + 1
                if relay_parent < 0:
                    stage1 += 1
                    relay_fanout[src_rank] = relay_fanout.get(src_rank, 0) + 1
                else:
                    stage2 += 1
                    relay_fanout[relay_parent] = relay_fanout.get(relay_parent, 0) + 1

        return RelayScheduleReport(
            topology_name=f"{self.topo.profile_name} ({self.topo.interconnect})",
            world_size=ws,
            raw_imbalance=round(raw_imb, 3),
            balanced_imbalance=round(bal_imb, 3),
            stage1_direct_pushes=stage1,
            stage2_relayed_pushes=stage2,
            max_owner_fanout_naive=max(naive_fanout.values(), default=0),
            max_owner_fanout_with_relay=max(relay_fanout.values(), default=0),
            plan=plan,
        )
