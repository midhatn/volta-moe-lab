#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${LAB_ROOT}/env/volta_env.sh"

NVCC_BIN="${CUDA_HOME}/bin/nvcc"
if [ ! -x "${NVCC_BIN}" ]; then
    NVCC_BIN="$(command -v nvcc || true)"
fi
CUOBJDUMP_BIN="${CUDA_HOME}/bin/cuobjdump"
if [ ! -x "${CUOBJDUMP_BIN}" ]; then
    CUOBJDUMP_BIN="$(command -v cuobjdump || true)"
fi

echo "=== Building native sm_70 targets with ${NVCC_BIN} ==="
"${NVCC_BIN}" --version | tail -n 2
make -C "${LAB_ROOT}/csrc" CUDA_HOME="${CUDA_HOME}" NVCC="${NVCC_BIN}" BUILD_DIR="${LAB_ROOT}/build" clean
make -C "${LAB_ROOT}/csrc" CUDA_HOME="${CUDA_HOME}" NVCC="${NVCC_BIN}" BUILD_DIR="${LAB_ROOT}/build" -j4

echo ""
echo "=== Exported C-ABI symbols in build/libvolta_moe.so ==="
nm -D --defined-only "${LAB_ROOT}/build/libvolta_moe.so" | grep -E " vml_" | sort

if [ -n "${CUOBJDUMP_BIN}" ]; then
    echo ""
    echo "=== ELF GPU architectures (cuobjdump --list-elf) ==="
    "${CUOBJDUMP_BIN}" --list-elf "${LAB_ROOT}/build/libvolta_moe.so" | head -n 20
    "${CUOBJDUMP_BIN}" --list-elf "${LAB_ROOT}/build/volta_silicon_probe" | head -n 20
    "${CUOBJDUMP_BIN}" --list-elf "${LAB_ROOT}/build/w4a16_wire_bench" | head -n 20
fi

echo ""
echo "Build complete."
