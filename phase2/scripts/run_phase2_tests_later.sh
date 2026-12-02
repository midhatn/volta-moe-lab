#!/usr/bin/env bash
set -euo pipefail

# Deferred full GPU & CPU verification runner for Volta Phase-2 Ideas 7-13.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE2_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${PHASE2_ROOT}/env/volta_phase2_env.sh"

PY_BIN="${PYTHON_BIN}"

echo "=== [0/7] Standalone CUDA VMM Fixed-VA Probe ==="
if [ -x "${PHASE2_ROOT}/build/vmm_arena_probe" ]; then
    "${PHASE2_ROOT}/build/vmm_arena_probe"
else
    echo "SKIP vmm_arena_probe (run ./scripts/build_phase2.sh first)"
fi

echo ""
echo "=== [1/7] Idea 7: 1-CTA expert_ptr_table Patching & LFU Cold Retention ==="
"${PY_BIN}" "${PHASE2_ROOT}/tests/test_idea7_ptr_table_lfu.py"

echo ""
echo "=== [2/7] Idea 8: CopyEngineGate Peer vs Offload Contention ==="
"${PY_BIN}" "${PHASE2_ROOT}/tests/test_idea8_copy_engine_gate.py"

echo ""
echo "=== [3/7] Idea 9: Same-Process TP CUDA VMM Fixed-VA Remap ==="
"${PY_BIN}" "${PHASE2_ROOT}/tests/test_idea9_same_process_vmm.py"

echo ""
echo "=== [4/7] Idea 10: ZKV1 / GKV1 sm_70 KV Compression Roundtrip ==="
"${PY_BIN}" "${PHASE2_ROOT}/tests/test_idea10_kv_codec.py"

echo ""
echo "=== [5/7] Idea 11: Host-Filtered Prefill Ring & #1550 NegCtrl ==="
"${PY_BIN}" "${PHASE2_ROOT}/tests/test_idea11_prefill_ring.py"

echo ""
echo "=== [6/7] Idea 12: SM70 SASS Audit, Last-Arriver Router, & NC GEMV ==="
"${PY_BIN}" "${PHASE2_ROOT}/tests/test_idea12_sm70_audit.py"

echo ""
echo "=== [7/7] Idea 13 & PR #1669 v2 Overlay: Scheduler + MultiMetricGate ==="
"${PY_BIN}" "${PHASE2_ROOT}/tests/test_idea13_graph_scheduler.py"
"${PY_BIN}" "${PHASE2_ROOT}/tests/test_pr1669_v2_overlay.py"

echo ""
echo "All Phase-2 tests completed cleanly."
