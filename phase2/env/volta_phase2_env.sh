#!/usr/bin/env bash
# Portable environment configuration for Volta Phase-2 Extrapolation Lab (sm_70).

PHASE2_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PHASE2_ROOT

if [ -z "${CUDA_HOME:-}" ]; then
    if [ -x /usr/local/cuda/bin/nvcc ]; then
        export CUDA_HOME="/usr/local/cuda"
    elif command -v nvcc >/dev/null 2>&1; then
        export CUDA_HOME="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
    fi
fi

if [ -n "${CUDA_HOME:-}" ] && [ -d "${CUDA_HOME}/bin" ]; then
    case ":${PATH}:" in
        *":${CUDA_HOME}/bin:"*) ;;
        *) export PATH="${CUDA_HOME}/bin:${PATH}" ;;
    esac
fi

if [ -z "${PYTHON_BIN:-}" ]; then
    PYTHON_BIN="$(command -v python3 || command -v python)"
fi
export PYTHON_BIN

case ":${PYTHONPATH:-}:" in
    *":${PHASE2_ROOT}/python:"*) ;;
    *) export PYTHONPATH="${PHASE2_ROOT}/python${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac

export VOLTA_PHASE2_LIB="${VOLTA_PHASE2_LIB:-${PHASE2_ROOT}/build/libvolta_phase2.so}"
export VOLTA_PHASE2_VMM_PROBE="${VOLTA_PHASE2_VMM_PROBE:-${PHASE2_ROOT}/build/vmm_arena_probe}"
