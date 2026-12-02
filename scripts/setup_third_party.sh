#!/usr/bin/env bash
set -euo pipefail

# Non-destructive setup of local build directories and optional vf symlink inside the repository root.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${LAB_ROOT}/env/volta_env.sh"

mkdir -p "${LAB_ROOT}/bin" "${LAB_ROOT}/build" "${LAB_ROOT}/dist" "${LAB_ROOT}/third_party"

if [ -n "${VF_BIN:-}" ] && [ -x "${VF_BIN}" ]; then
    ln -sfn "${VF_BIN}" "${LAB_ROOT}/bin/vf"
    echo "[OK] Linked bin/vf -> ${VF_BIN}"
else
    echo "[OPT] volta-forever vf binary not set; set VF_BIN=/path/to/vf if testing CUDA 13+ hybrid control plane."
fi

echo ""
echo "=== Static 3-layer verification ==="
"${PYTHON_BIN}" "${LAB_ROOT}/env/detect_stack.py" --static || true
