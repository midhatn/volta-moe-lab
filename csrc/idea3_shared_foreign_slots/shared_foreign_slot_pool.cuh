#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#include "../common/volta_sys_primitives.cuh"

namespace vml {

// Idea 3: Cross-Layer Shared Foreign Slots (Double-Buffered shared_banks)
// Layer L uses bank = (layer_id & 1). Fixed P2P base addresses across all layers make it CUDA-Graph safe
// and reduce foreign-slot VRAM overhead on 16 GB V100s from ~6-10 GB to ~30-100 MB total.

__global__ void volta_prepare_shared_slot_bank_kernel(
    uint32_t* __restrict__ bank_ready_flags,   // [num_slots] for bank = layer_id & 1
    uint32_t* __restrict__ tile_work_counters, // [1 + VML_MAX_FOREIGN_SLOTS]
    int32_t num_slots,
    uint32_t prev_epoch_guard) {
  __shared__ unsigned int s_timed_out;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    s_timed_out = 0u;
  }
  __syncthreads();
  if (tid < num_slots) {
    // Monotonic epoch never needs zeroing back to 0, but clearing tile counters keeps work-stealing clean
    // prev_epoch_guard ensures previous layer using this bank finished before reusing pointers.
    if (prev_epoch_guard > 0) {
      if (!volta_spin_wait_ge_u32(bank_ready_flags + tid, prev_epoch_guard, 1000000ULL)) {
        atomicOr(&s_timed_out, 1u);
      }
    }
  }
  __syncthreads();
  if (s_timed_out != 0u) {
    if (tid == 0) {
      volta_record_timeout();
    }
    return;
  }
  if (tid <= VML_MAX_FOREIGN_SLOTS) {
    tile_work_counters[tid] = 0u;
  }
}

}  // namespace vml
