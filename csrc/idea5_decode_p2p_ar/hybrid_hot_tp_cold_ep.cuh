#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace vml {

// Idea 5B: Partition routed (token_idx, k_slot) pairs into Hot-TP vs Cold-EP lists on device.
// hot_expert_bitmap[e] == 1 -> route to TP shared/hot execution; else -> route to EP / host-prefetch.
__global__ void volta_partition_hot_cold_kernel(
    const int32_t* __restrict__ topk_ids,  // [num_tokens * top_k]
    const uint8_t* __restrict__ hot_expert_bitmap,
    int32_t* __restrict__ hot_pair_indices,
    int32_t* __restrict__ cold_pair_indices,
    int32_t* __restrict__ hot_count,
    int32_t* __restrict__ cold_count,
    int32_t total_pairs) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_pairs) return;
  const int32_t eid = topk_ids[idx];
  if (eid >= 0 && hot_expert_bitmap[eid] != 0) {
    const int32_t pos = atomicAdd(hot_count, 1);
    hot_pair_indices[pos] = idx;
  } else {
    const int32_t pos = atomicAdd(cold_count, 1);
    cold_pair_indices[pos] = idx;
  }
}

}  // namespace vml
