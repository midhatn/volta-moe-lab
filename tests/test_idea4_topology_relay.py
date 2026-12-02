#!/usr/bin/env python3
"""Test 4: 1-Hop & 2-Step Binomial Relay Topology Planner (2x NV6 & 8x SXM2 simulation)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from volta_moe_lab.idea4_topology_relay import TopologyPlanner


def main() -> int:
    # Simulate 8x V100-SXM2 Hybrid Cube-Mesh with severe skew onto rank 0's expert 0
    topo_8x = TopologyPlanner.for_profile("8x_v100_sxm2")
    num_exp = 64
    counts_8x = []
    for _r in range(8):
        row = [32] * num_exp
        row[0] = 768  # total 6144 tokens hit expert 0 on rank 0
        counts_8x.append(row)

    rep2 = topo_8x.plan_and_summarize(counts_8x)
    print(f"[8x SXM2 Sim] raw_imbalance={rep2.raw_imbalance}x -> balanced={rep2.balanced_imbalance}x | "
          f"stage1_direct={rep2.stage1_direct_pushes}, stage2_relay={rep2.stage2_relayed_pushes} | "
          f"max_owner_fanout: naive={rep2.max_owner_fanout_naive} -> relay={rep2.max_owner_fanout_with_relay}")
    assert rep2.balanced_imbalance < rep2.raw_imbalance
    assert rep2.max_owner_fanout_with_relay <= rep2.max_owner_fanout_naive

    # Validate 2x V100 NV6
    topo_2x = TopologyPlanner.for_profile("2x_v100_nv6")
    counts_2x = [[768, 32, 32, 32, 32, 32, 32, 32], [768, 32, 32, 32, 32, 32, 32, 32]]
    rep1 = topo_2x.plan_and_summarize(counts_2x)
    print(f"[2x V100 NV6] raw_imbalance={rep1.raw_imbalance}x -> balanced={rep1.balanced_imbalance}x | "
          f"stage1_direct={rep1.stage1_direct_pushes}")
    assert rep1.balanced_imbalance < rep1.raw_imbalance
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
