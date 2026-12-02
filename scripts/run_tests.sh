#!/usr/bin/env bash
set -euo pipefail

# Full GPU test & verification runner across Ideas 1–6 and Options 1–2.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${LAB_ROOT}/env/volta_env.sh"

PY_BIN="${PYTHON_BIN}"
if [ ! -x "${PY_BIN}" ]; then
    PY_BIN="$(command -v python3)"
fi

echo "=== [0/9] Runtime Silicon & 3-Layer Stack Probe ==="
"${PY_BIN}" "${LAB_ROOT}/env/detect_stack.py" --full

echo ""
echo "=== [1/9] Idea 1: Native W4A16 Wire-vs-Compute Bench ==="
"${LAB_ROOT}/build/w4a16_wire_bench"
"${PY_BIN}" "${LAB_ROOT}/tests/test_idea1_w4a16_roofline.py"

echo ""
echo "=== [2/9] Idea 2: Volta Mini-MegaMoE (Dual-Stream & Split-SM) ==="
"${PY_BIN}" "${LAB_ROOT}/tests/test_idea2_mini_megamoe.py"

echo ""
echo "=== [3/9] Idea 3: Cross-Layer Shared Foreign Slots & CUDA Graph ==="
"${PY_BIN}" "${LAB_ROOT}/tests/test_idea3_foreign_slots.py"

echo ""
echo "=== [4/9] Idea 4: 1-Hop / 2-Step Topology Relay ==="
"${PY_BIN}" "${LAB_ROOT}/tests/test_idea4_topology_relay.py"

echo ""
echo "=== [5/9] Idea 5: Decode P2P Custom AllReduce, Hot/Cold & EasyBalance ==="
"${PY_BIN}" "${LAB_ROOT}/tests/test_idea5_decode_hybrid.py"

echo ""
echo "=== [6/9] Idea 6: Hybrid volta-forever Control Plane + sm_70 Leaves ==="
"${PY_BIN}" "${LAB_ROOT}/tests/test_idea6_vf_stack_bridge.py"

echo ""
echo "=== [7/9] Option 1: MarlinOptionAMegaMoE (Dual-Stream + GPU LLEP over sm_70 Marlin) ==="
"${PY_BIN}" "${LAB_ROOT}/tests/test_option1_marlin_optionA.py"

echo ""
echo "=== [8/9] Option 2: MoE Traces, EvenMoE & Hybrid Offload ==="
"${PY_BIN}" "${LAB_ROOT}/tests/test_option2_hybrid_offload.py"

VF_CMD="${VF_BIN:-${LAB_ROOT}/bin/vf}"
if [ -n "${VF_CMD}" ] && [ -x "${VF_CMD}" ] && [ -n "${CU13_PYTHON:-}" ] && [ -x "${CU13_PYTHON}" ]; then
    echo ""
    echo "=== [9/9] Re-checking Idea 6 bridge inside CUDA 13+ env via volta-forever (vf) ==="
    "${VF_CMD}" -- "${CU13_PYTHON}" "${LAB_ROOT}/tests/test_idea6_vf_stack_bridge.py"
fi

echo ""
echo "All tests finished cleanly."
