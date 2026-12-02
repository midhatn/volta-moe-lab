#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_TAR="${LAB_ROOT}/dist/volta-moe-lab-bundle.tar.gz"

mkdir -p "${LAB_ROOT}/dist"
tar -czf "${OUT_TAR}" \
    --exclude="build/*" \
    --exclude="dist/*" \
    --exclude="third_party/*/.git" \
    --exclude="__pycache__" \
    --exclude="*.pyc" \
    -C "${LAB_ROOT}" \
    README.md ARCHITECTURE.md BENCHMARKS.md env csrc python scripts tests

ls -lh "${OUT_TAR}"
echo "Portable bundle ready at ${OUT_TAR}."
