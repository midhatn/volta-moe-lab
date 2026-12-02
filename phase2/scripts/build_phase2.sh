#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PHASE2_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${PHASE2_ROOT}/env/volta_phase2_env.sh"

JOBS="${BUILD_JOBS:-2}"
echo "Building Volta Phase-2 SM70 binaries in ${PHASE2_ROOT}/build (jobs=${JOBS}) ..."

make -C "${PHASE2_ROOT}/csrc" clean
mkdir -p "${PHASE2_ROOT}/build"
set +e
make -C "${PHASE2_ROOT}/csrc" -j"${JOBS}" all >"${PHASE2_ROOT}/build/build_stdout.log" 2>"${PHASE2_ROOT}/build/ptxas_sm70.log"
BUILD_RC=$?
set -e

if [ "${BUILD_RC}" -ne 0 ]; then
    echo "BUILD FAILED (rc=${BUILD_RC}):"
    cat "${PHASE2_ROOT}/build/build_stdout.log" || true
    cat "${PHASE2_ROOT}/build/ptxas_sm70.log" || true
    exit "${BUILD_RC}"
fi

echo "Build complete:"
ls -lh "${PHASE2_ROOT}/build/libvolta_phase2.so" "${PHASE2_ROOT}/build/vmm_arena_probe"

echo ""
echo "=== Running Static SM70 PTXAS + cuobjdump SASS Audit ==="
"${PYTHON_BIN}" - <<'PY'
import os
import re
from pathlib import Path
from volta_phase2.idea12_sm70_audit import run_sm70_static_audit

root = Path(os.environ["PHASE2_ROOT"])
ptxas_text = (root / "build" / "ptxas_sm70.log").read_text(encoding="utf-8", errors="replace")
reports = run_sm70_static_audit(root / "build" / "libvolta_phase2.so", ptxas_stderr=ptxas_text)
print(f"{'Kernel':48s} | {'Regs':>4s} | {'Stk':>4s} | {'SpillB':>6s} | {'STL':>3s} | {'LDL':>3s} | {'LDG':>4s} | {'ATOM':>4s} | {'SHA256':12s}")
print("-" * 112)
spillers = []
def _short(name: str) -> str:
    m = re.search(r"(vml2_[A-Za-z0-9_]+(?:ILb[01]E)?)", name)
    return m.group(1) if m else name[-48:]
for r in sorted(reports, key=lambda x: _short(x.kernel_name)):
    sp_b = r.ptxas_spill_store_bytes + r.ptxas_spill_load_bytes
    print(
        f"{_short(r.kernel_name)[:48]:48s} | {r.registers:4d} | {r.stack_bytes:4d} | {sp_b:6d} | "
        f"{r.sass_stl_ops:3d} | {r.sass_ldl_ops:3d} | {r.ldg_ops:4d} | {r.atom_ops:4d} | {r.sass_sha256_128[:12]}"
    )
    if r.has_spills:
        spillers.append(r.kernel_name)
assert not spillers, f"Stack/register spills detected: {spillers}"
print(f"AUDIT PASS: 0 spills across {len(reports)} sm_70 kernels.")
PY
