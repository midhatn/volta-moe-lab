#!/usr/bin/env bash
# Portable environment setup for Volta MoE Lab.
# Usage: source env/volta_env.sh
# Override CUDA_HOME, PYTHON_BIN, VF_BIN, VOLTA_DS4_PROFILE_DIR, or VOLTA_QWEN38_PROFILE_DIR as needed.

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export VOLTA_MOE_LAB_ROOT="$(cd "${_SCRIPT_DIR}/.." && pwd)"

if [ -z "${CUDA_HOME:-}" ]; then
    _NVCC_PATH="$(command -v nvcc 2>/dev/null || true)"
    if [ -n "${_NVCC_PATH}" ]; then
        export CUDA_HOME="$(dirname "$(dirname "${_NVCC_PATH}")")"
    else
        export CUDA_HOME="/usr/local/cuda"
    fi
fi

export VF_BIN="${VF_BIN:-$(command -v vf 2>/dev/null || true)}"
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 2>/dev/null || echo python3)}"

export VOLTA_MOE_LIB="${VOLTA_MOE_LAB_ROOT}/build/libvolta_moe.so"
export PATH="${VOLTA_MOE_LAB_ROOT}/bin:${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${VOLTA_MOE_LAB_ROOT}/build:${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

_LAB_PYPATHS="${VOLTA_MOE_LAB_ROOT}/python"
for _tp in "evenmoe/src" "LeastLoadedEP" "UltraEP" "DeepGEMM"; do
    if [ -d "${VOLTA_MOE_LAB_ROOT}/third_party/${_tp}" ]; then
        _LAB_PYPATHS="${_LAB_PYPATHS}:${VOLTA_MOE_LAB_ROOT}/third_party/${_tp}"
    fi
done
export PYTHONPATH="${_LAB_PYPATHS}${PYTHONPATH:+:${PYTHONPATH}}"
unset _SCRIPT_DIR _NVCC_PATH _LAB_PYPATHS _tp
