"""Idea 13: Nonpreemptible Graph-Quantum Scheduler + Multi-Metric Regression Gate.

Combines:
- NVIDIA/hyperflare-inference `docs/scheduling-theory.md`: models captured CUDA Graphs
  as nonpreemptible service quanta, retains measured graph timing catalogs (with funded
  stale remeasurement), and maximizes ongoing proportional-fair utility + decode-age
  continuation.
- tobi/dgx-station-autoresearch governance postmortem: enforces joint C=1, C=8, TTFT,
  and ITL p95 regression caps plus >= 1.5% signal hysteresis so single-metric sweeps
  cannot trade off concurrency/TTFT or chase measurement noise.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class GraphQuantum:
    name: str
    prefill_cap: int
    decode_lanes: int
    verify_width: int
    duration_ms: float
    stale: bool = False


@dataclass
class RequestStreamState:
    req_id: str
    remaining_prompt_tokens: int
    emitted_output_tokens: int = 0
    max_output_tokens: int = 32
    service_received_ms: float = 0.0
    decode_steps_completed: int = 0
    mean_accept_len: float = 1.0
    priority_weight: float = 1.0

    def is_finished(self) -> bool:
        return self.remaining_prompt_tokens == 0 and self.emitted_output_tokens >= self.max_output_tokens

    def decode_lanes_eligible(self) -> bool:
        return self.remaining_prompt_tokens == 0 and self.emitted_output_tokens < self.max_output_tokens


class GraphQuantumScheduler:
    """Chooses the next nonpreemptible captured CUDA Graph & active request lane assignment."""

    def __init__(
        self,
        quanta: Sequence[GraphQuantum],
        beta_output_value: float = 2.0,
        remeasure_budget_ms: float = 25.0,
        fairness_eps: float = 1.0,
    ) -> None:
        if beta_output_value <= 0:
            raise ValueError("beta_output_value must be strictly positive")
        self.quanta = list(quanta)
        self.beta = float(beta_output_value)
        self.remeasure_budget_ms = float(remeasure_budget_ms)
        self.fairness_eps = float(fairness_eps)
        self.remeasure_credit_ms = 0.0

    def update_graph_timing(self, quantum_name: str, observed_ms: float, ema: float = 0.3) -> None:
        for i, q in enumerate(self.quanta):
            if q.name == quantum_name:
                blended = (1.0 - ema) * q.duration_ms + ema * max(observed_ms, 0.05)
                self.quanta[i] = GraphQuantum(
                    name=q.name,
                    prefill_cap=q.prefill_cap,
                    decode_lanes=q.decode_lanes,
                    verify_width=q.verify_width,
                    duration_ms=blended,
                    stale=False,
                )
                return

    def select_action(
        self,
        requests: Sequence[RequestStreamState],
    ) -> Optional[Tuple[GraphQuantum, List[RequestStreamState], float]]:
        """Score every prepared graph quantum by proportional-fair useful work per ms."""
        runnable = [r for r in requests if not r.is_finished()]
        if not runnable:
            return None

        best: Optional[Tuple[GraphQuantum, List[RequestStreamState], float]] = None
        for q in self.quanta:
            decode_candidates = [r for r in runnable if r.decode_lanes_eligible()]
            prefill_candidates = [r for r in runnable if r.remaining_prompt_tokens > 0]

            def pf_weight(r: RequestStreamState) -> float:
                age_bonus = 1.0 + 0.15 * min(r.decode_steps_completed, 10)
                return (r.priority_weight * age_bonus) / (r.service_received_ms + self.fairness_eps)

            assigned: List[RequestStreamState] = []
            useful_work = 0.0

            if q.decode_lanes > 0 and decode_candidates:
                chosen_dec = sorted(decode_candidates, key=pf_weight, reverse=True)[: q.decode_lanes]
                for r in chosen_dec:
                    exp_emit = min(
                        float(q.verify_width),
                        r.mean_accept_len,
                        float(r.max_output_tokens - r.emitted_output_tokens),
                    )
                    useful_work += pf_weight(r) * (self.beta * exp_emit)
                    assigned.append(r)

            rem_prefill = q.prefill_cap
            if rem_prefill > 0 and prefill_candidates:
                for r in sorted(prefill_candidates, key=pf_weight, reverse=True):
                    if rem_prefill <= 0:
                        break
                    take = min(rem_prefill, r.remaining_prompt_tokens)
                    useful_work += pf_weight(r) * float(take)
                    rem_prefill -= take
                    if r not in assigned:
                        assigned.append(r)

            if not assigned or q.duration_ms <= 0:
                continue
            stale_bonus = 1.15 if (q.stale and self.remeasure_credit_ms >= q.duration_ms) else 1.0
            score = (useful_work / q.duration_ms) * stale_bonus
            if best is None or score > best[2]:
                best = (q, assigned, score)

        if best is not None:
            chosen_q = best[0]
            if chosen_q.stale and self.remeasure_credit_ms >= chosen_q.duration_ms:
                self.remeasure_credit_ms -= chosen_q.duration_ms
            else:
                self.remeasure_credit_ms = min(
                    self.remeasure_budget_ms * 2.0,
                    self.remeasure_credit_ms + 0.25 * chosen_q.duration_ms,
                )
        return best

    def simulate_discrete_event(
        self,
        requests: List[RequestStreamState],
        max_steps: int = 500,
    ) -> Dict[str, object]:
        """Run discrete-event loop to completion, verifying zero starvation & stale refresh."""
        steps = 0
        total_ms = 0.0
        quantum_counts: Dict[str, int] = {}
        stale_refreshes = 0

        while steps < max_steps:
            pick = self.select_action(requests)
            if pick is None:
                break
            q, assigned, _score = pick
            steps += 1
            total_ms += q.duration_ms
            quantum_counts[q.name] = quantum_counts.get(q.name, 0) + 1
            if q.stale:
                self.update_graph_timing(q.name, observed_ms=q.duration_ms * 0.95)
                stale_refreshes += 1

            per_req_share = q.duration_ms / max(len(assigned), 1)
            rem_prefill = q.prefill_cap
            dec_used = 0
            for r in assigned:
                r.service_received_ms += per_req_share
                if r.remaining_prompt_tokens > 0 and rem_prefill > 0:
                    take = min(rem_prefill, r.remaining_prompt_tokens)
                    r.remaining_prompt_tokens -= take
                    rem_prefill -= take
                elif r.decode_lanes_eligible() and dec_used < q.decode_lanes:
                    emit = max(1, int(round(min(q.verify_width, r.mean_accept_len))))
                    r.emitted_output_tokens = min(r.max_output_tokens, r.emitted_output_tokens + emit)
                    r.decode_steps_completed += 1
                    dec_used += 1

        all_done = all(r.is_finished() for r in requests)
        return {
            "steps": steps,
            "total_ms": total_ms,
            "all_finished": all_done,
            "stale_refreshes": stale_refreshes,
            "quantum_counts": quantum_counts,
        }


@dataclass(frozen=True)
class BenchmarkSnapshot:
    c1_tps: float
    c8_agg_tps: float
    ttft_ms: float
    itl_p95_ms: float


class MultiMetricGate:
    """Accepts changes only when ALL latency/concurrency objectives pass & signal clears noise."""

    def __init__(self, min_signal_pct: float = 1.5, max_regression_pct: float = 2.0) -> None:
        self.min_signal_pct = float(min_signal_pct)
        self.max_regression_pct = float(max_regression_pct)

    def evaluate(self, baseline: BenchmarkSnapshot, candidate: BenchmarkSnapshot) -> Tuple[bool, str]:
        c1_gain_pct = (candidate.c1_tps - baseline.c1_tps) / baseline.c1_tps * 100.0
        c8_gain_pct = (candidate.c8_agg_tps - baseline.c8_agg_tps) / baseline.c8_agg_tps * 100.0
        ttft_regress_pct = (candidate.ttft_ms - baseline.ttft_ms) / baseline.ttft_ms * 100.0
        itl_regress_pct = (candidate.itl_p95_ms - baseline.itl_p95_ms) / baseline.itl_p95_ms * 100.0

        if c1_gain_pct < -self.max_regression_pct:
            return False, f"Rejected: C1 TPS regressed {c1_gain_pct:.2f}%"
        if c8_gain_pct < -self.max_regression_pct:
            return False, f"Rejected: C8 agg throughput regressed {c8_gain_pct:.2f}%"
        if ttft_regress_pct > self.max_regression_pct:
            return False, f"Rejected: TTFT regressed +{ttft_regress_pct:.2f}%"
        if itl_regress_pct > self.max_regression_pct:
            return False, f"Rejected: ITL p95 regressed +{itl_regress_pct:.2f}%"

        ttft_gain_pct = -ttft_regress_pct
        max_gain = max(c1_gain_pct, c8_gain_pct, ttft_gain_pct)
        if max_gain < self.min_signal_pct:
            return (
                False,
                f"Rejected: max gain {max_gain:.2f}% below {self.min_signal_pct:.2f}% noise floor",
            )
        return (
            True,
            f"Accepted: c1={c1_gain_pct:+.2f}%, c8={c8_gain_pct:+.2f}%, ttft={-ttft_regress_pct:+.2f}%",
        )
