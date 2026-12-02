"""Unit & discrete-event simulation tests for Idea 13 (Graph-Quantum Scheduler + MultiMetricGate)."""

from __future__ import annotations

import sys
from pathlib import Path

_PY_ROOT = Path(__file__).resolve().parents[1] / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from volta_phase2.idea13_graph_scheduler import (
    BenchmarkSnapshot,
    GraphQuantum,
    GraphQuantumScheduler,
    MultiMetricGate,
    RequestStreamState,
)


def test_graph_scheduler_and_multimetric_gate() -> None:
    quanta = [
        GraphQuantum("decode_b1_w5", prefill_cap=0, decode_lanes=1, verify_width=5, duration_ms=11.0),
        GraphQuantum("decode_b8_w2", prefill_cap=0, decode_lanes=8, verify_width=2, duration_ms=15.0),
        GraphQuantum("prefill_512", prefill_cap=512, decode_lanes=0, verify_width=0, duration_ms=18.0, stale=True),
    ]
    sched = GraphQuantumScheduler(quanta=quanta, beta_output_value=2.0)

    # 1. Batch selection under concurrency
    dec_reqs = [
        RequestStreamState(
            req_id=f"r{i}", remaining_prompt_tokens=0, max_output_tokens=16,
            service_received_ms=10.0, decode_steps_completed=i, mean_accept_len=2.0,
        )
        for i in range(4)
    ]
    pick = sched.select_action(dec_reqs)
    assert pick is not None and pick[0].name == "decode_b8_w2", pick

    # 2. Full discrete-event multi-request simulation (mixed long prefill + decode -> zero starvation + stale refresh!)
    sim_reqs = [
        RequestStreamState(req_id="long_p0", remaining_prompt_tokens=2048, max_output_tokens=10, mean_accept_len=2.0),
        RequestStreamState(req_id="long_p1", remaining_prompt_tokens=1024, max_output_tokens=10, mean_accept_len=2.0),
        RequestStreamState(req_id="dec_0", remaining_prompt_tokens=0, max_output_tokens=12, mean_accept_len=2.0),
        RequestStreamState(req_id="dec_1", remaining_prompt_tokens=0, max_output_tokens=12, mean_accept_len=2.0),
    ]
    sim = sched.simulate_discrete_event(sim_reqs, max_steps=200)
    assert sim["all_finished"], f"Starvation detected in discrete-event sim: {sim}"
    assert int(sim["stale_refreshes"]) >= 1, f"Stale prefill graph was never remeasured: {sim}"

    # 3. Governance MultiMetricGate: reject noise, C8/TTFT regressions, AND C1 regressions!
    gate = MultiMetricGate(min_signal_pct=1.5, max_regression_pct=2.0)
    base = BenchmarkSnapshot(c1_tps=25.0, c8_agg_tps=120.0, ttft_ms=180.0, itl_p95_ms=42.0)

    ok_noise, msg_n = gate.evaluate(
        base, BenchmarkSnapshot(c1_tps=25.2, c8_agg_tps=120.5, ttft_ms=179.0, itl_p95_ms=41.9)
    )
    assert not ok_noise, msg_n

    ok_c8, msg_c8 = gate.evaluate(
        base, BenchmarkSnapshot(c1_tps=28.0, c8_agg_tps=105.0, ttft_ms=210.0, itl_p95_ms=45.0)
    )
    assert not ok_c8, msg_c8

    # Critical loophole test: C1 regression (-6%) MUST be rejected even when C8 gains (+12%)!
    ok_c1_reg, msg_c1 = gate.evaluate(
        base, BenchmarkSnapshot(c1_tps=23.5, c8_agg_tps=135.0, ttft_ms=175.0, itl_p95_ms=41.5)
    )
    assert not ok_c1_reg, f"MultiMetricGate failed to reject C1 regression: {msg_c1}"

    ok_win, msg_w = gate.evaluate(
        base, BenchmarkSnapshot(c1_tps=26.5, c8_agg_tps=132.0, ttft_ms=165.0, itl_p95_ms=40.0)
    )
    assert ok_win, msg_w

    print(
        f"PASS CPU Idea 13 (Scheduler + Discrete-Event Sim + MultiMetricGate): "
        f"steps={sim['steps']} all_finished={sim['all_finished']} stale_refreshes={sim['stale_refreshes']} | {msg_w}"
    )


if __name__ == "__main__":
    test_graph_scheduler_and_multimetric_gate()
