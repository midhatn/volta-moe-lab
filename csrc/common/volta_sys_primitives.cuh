// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

// Volta (sm_70) physical silicon primitives:
// - Independent Thread Scheduling
// - PTX .sys release/acquire memory ordering for direct P2P / NVLink / BAR1 flags
// - Vectorized 128-bit (int4) peer transfers

#ifndef VML_MAX_RANKS
#define VML_MAX_RANKS 8
#endif

#ifndef VML_MAX_EXPERTS
#define VML_MAX_EXPERTS 512
#endif

#ifndef VML_MAX_FOREIGN_SLOTS
#define VML_MAX_FOREIGN_SLOTS 8
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct alignas(16) {
  int32_t world_size;
  int32_t num_experts;
  int32_t num_foreign_slots;
  int32_t capacity_per_rank;
  int32_t min_spill_tokens;
  int32_t pad[3];

  int32_t expert_total_load[VML_MAX_EXPERTS];
  int32_t home_tokens[VML_MAX_EXPERTS];
  int32_t rank_total_load[VML_MAX_RANKS];

  int32_t foreign_used[VML_MAX_RANKS];
  int32_t foreign_expert_id[VML_MAX_RANKS][VML_MAX_FOREIGN_SLOTS];
  int32_t foreign_src_rank[VML_MAX_RANKS][VML_MAX_FOREIGN_SLOTS];
  int32_t foreign_token_offset[VML_MAX_RANKS][VML_MAX_FOREIGN_SLOTS];
  int32_t foreign_token_count[VML_MAX_RANKS][VML_MAX_FOREIGN_SLOTS];
  // -1 if pushed directly from owner rank, else intermediate helper rank for 2-step relay
  int32_t foreign_relay_parent[VML_MAX_RANKS][VML_MAX_FOREIGN_SLOTS];
} ExpertRoutePlan;

typedef struct alignas(16) {
  int32_t world_size;
  int32_t max_relay_hops;
  uint8_t neighbor_mask[VML_MAX_RANKS];
} TopologyConfig;

#ifdef __cplusplus
}
#endif

#if defined(__CUDACC__)

// Per-translation-unit device timeout counter (whole-program nvcc build without -rdc=true).
// libvolta_moe.so exports vml_get_timeout_count() / vml_reset_timeout_count() to aggregate
// and clear counters across all linked .cu translation units on the active CUDA device.
static __device__ unsigned int g_vml_tu_timeout_count = 0u;

__device__ __forceinline__ void volta_record_timeout() {
  atomicAdd(&g_vml_tu_timeout_count, 1u);
}

static inline cudaError_t volta_tu_get_timeout_count(uint32_t* out) {
  unsigned int val = 0u;
  cudaError_t err = cudaMemcpyFromSymbol(&val, g_vml_tu_timeout_count, sizeof(unsigned int));
  if (err == cudaSuccess && out != nullptr) {
    *out = static_cast<uint32_t>(val);
  }
  return err;
}

static inline cudaError_t volta_tu_reset_timeout_count() {
  unsigned int zero = 0u;
  return cudaMemcpyToSymbol(g_vml_tu_timeout_count, &zero, sizeof(unsigned int));
}

__device__ __forceinline__ void volta_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
  __threadfence_system();
  *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ uint32_t volta_ld_acquire_sys_u32(const uint32_t* ptr) {
  uint32_t val = 0;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
  val = *reinterpret_cast<const volatile uint32_t*>(ptr);
  __threadfence_system();
#endif
  return val;
}

__device__ __forceinline__ uint32_t volta_atomic_add_sys_u32(uint32_t* ptr, uint32_t val) {
  return atomicAdd_system(reinterpret_cast<unsigned int*>(ptr), static_cast<unsigned int>(val));
}

// Poll interval (iterations) for %globaltimer deadline and optional host-mapped abort flag.
// Must be a power of two so the inner spin loop uses a single bitmask instruction.
#ifndef VML_SPIN_POLL_STRIDE
#define VML_SPIN_POLL_STRIDE 1024ULL
#endif
#if (VML_SPIN_POLL_STRIDE == 0ULL) || ((VML_SPIN_POLL_STRIDE & (VML_SPIN_POLL_STRIDE - 1ULL)) != 0ULL)
#error "VML_SPIN_POLL_STRIDE must be a positive power of two"
#endif

// Default wall-clock spin-wait deadline in approximate microseconds (1024 ns %globaltimer ticks).
// ~10.24 s bounds stuck PCIe/BAR1 P2P spins without affecting normal multi-millisecond transfers.
// Pass timeout_us == 0ULL explicitly to disable the wall-clock deadline.
#ifndef VML_DEFAULT_SPIN_TIMEOUT_US
#define VML_DEFAULT_SPIN_TIMEOUT_US 10000000ULL
#endif

// Inline %globaltimer >> 10 approximate microsecond counter (1 tick = 1024 ns, no u64 division).
// Algorithmic pattern for bounded %globaltimer + host-mapped abort polling adapted from
// Ruleryak/seventy (Apache-2.0).
__device__ __forceinline__ uint64_t volta_globaltimer_us() {
  uint64_t ns = 0ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 300)
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
#endif
  return ns >> 10;
}

// Wrap-safe elapsed-time check against a volta_globaltimer_us() start timestamp.
__device__ __forceinline__ bool volta_spin_deadline_expired_us(
    uint64_t start_us,
    uint64_t timeout_us) {
  return (timeout_us > 0ULL) && ((volta_globaltimer_us() - start_us) >= timeout_us);
}

// Bounded P2P spin-wait with %globaltimer >> 10 wall-clock microsecond deadline and optional
// host-mapped volatile abort flag polled once every VML_SPIN_POLL_STRIDE (1024) iterations.
// Default arguments preserve ABI/source compatibility for all existing 3-argument callers.
// All callers preserve uniform __syncthreads() exits and per-TU timeout accounting (-rdc=false).
__device__ __forceinline__ bool volta_spin_wait_ge_u32(
    const uint32_t* ptr,
    uint32_t target,
    uint64_t max_iters,
    uint64_t timeout_us = VML_DEFAULT_SPIN_TIMEOUT_US,
    const volatile uint32_t* abort_flag = nullptr) {
  // Fast path: flag already satisfied on entry (skip %globaltimer and abort_flag reads).
  if (volta_ld_acquire_sys_u32(ptr) >= target) {
    return true;
  }
  if (max_iters == 0ULL) {
    return false;
  }
  const uint64_t start_us = (timeout_us > 0ULL) ? volta_globaltimer_us() : 0ULL;
  for (uint64_t it = 0ULL; it < max_iters; ++it) {
    if (it > 0ULL && volta_ld_acquire_sys_u32(ptr) >= target) {
      return true;
    }
    if ((it & (VML_SPIN_POLL_STRIDE - 1ULL)) == 0ULL) {
      if (abort_flag != nullptr &&
          volta_ld_acquire_sys_u32(const_cast<const uint32_t*>(abort_flag)) != 0u) {
        return volta_ld_acquire_sys_u32(ptr) >= target;
      }
      if (it > 0ULL && volta_spin_deadline_expired_us(start_us, timeout_us)) {
        return volta_ld_acquire_sys_u32(ptr) >= target;
      }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __nanosleep(64);
#endif
  }
  return volta_ld_acquire_sys_u32(ptr) >= target;
}

__device__ __forceinline__ void volta_p2p_copy_vec4_block(
    int4* __restrict__ dst,
    const int4* __restrict__ src,
    size_t num_int4) {
  for (size_t i = threadIdx.x; i < num_int4; i += blockDim.x) {
    dst[i] = src[i];
  }
}

__device__ __forceinline__ void volta_p2p_copy_bytes_block(
    void* __restrict__ dst,
    const void* __restrict__ src,
    size_t num_bytes) {
  const size_t num_vec4 = num_bytes / sizeof(int4);
  volta_p2p_copy_vec4_block(
      reinterpret_cast<int4*>(dst),
      reinterpret_cast<const int4*>(src),
      num_vec4);
  const size_t tail_start = num_vec4 * sizeof(int4);
  uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst);
  const uint8_t* src_b = reinterpret_cast<const uint8_t*>(src);
  for (size_t i = tail_start + threadIdx.x; i < num_bytes; i += blockDim.x) {
    dst_b[i] = src_b[i];
  }
}

#endif  // __CUDACC__
