#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../common/volta_sys_primitives.cuh"

namespace vml {

// Option A (Dual-Stream Overlap):
// Copy stream runs volta_push_foreign_weights_p2p_kernel to push lent W4A16 weights + scales/zeros
// directly into target peers' foreign slots over NVLink/BAR1 P2P, then publishes st.release.sys.
__global__ void volta_push_foreign_weights_p2p_kernel(
    int32_t my_rank,
    const ExpertRoutePlan* __restrict__ plan,
    const uint32_t* __restrict__ local_wq,
    const half* __restrict__ local_scales,
    const half* __restrict__ local_zeros,
    uint32_t* const* __restrict__ peer_foreign_wq,
    half* const* __restrict__ peer_foreign_scales,
    half* const* __restrict__ peer_foreign_zeros,
    uint32_t* const* __restrict__ peer_slot_ready_flags,
    int32_t experts_per_rank,
    size_t wq_bytes_per_expert,
    size_t sc_bytes_per_expert,
    uint32_t epoch) {
  // Grid partitions across all (target_rank, slot) pairs where foreign_src_rank == my_rank and relay_parent < 0
  const int world_size = plan->world_size;
  const int num_slots = plan->num_foreign_slots;
  const int total_pairs = world_size * num_slots;

  for (int p_idx = static_cast<int>(blockIdx.x); p_idx < total_pairs; p_idx += static_cast<int>(gridDim.x)) {
    const int dst_rank = p_idx / num_slots;
    const int slot = p_idx - dst_rank * num_slots;
    if (slot >= plan->foreign_used[dst_rank]) continue;
    if (plan->foreign_src_rank[dst_rank][slot] != my_rank) continue;
    if (plan->foreign_relay_parent[dst_rank][slot] >= 0) continue;

    const int32_t global_exp = plan->foreign_expert_id[dst_rank][slot];
    if (global_exp < 0) continue;
    const int32_t local_exp = global_exp - my_rank * experts_per_rank;
    if (local_exp < 0 || local_exp >= experts_per_rank) continue;

    const size_t wq_elems = wq_bytes_per_expert / sizeof(uint32_t);
    const size_t sc_elems = sc_bytes_per_expert / sizeof(half);

    const uint32_t* src_w = local_wq + static_cast<size_t>(local_exp) * wq_elems;
    const half* src_s = local_scales + static_cast<size_t>(local_exp) * sc_elems;
    const half* src_z = local_zeros + static_cast<size_t>(local_exp) * sc_elems;

    uint32_t* dst_w = peer_foreign_wq[dst_rank] + static_cast<size_t>(slot) * wq_elems;
    half* dst_s = peer_foreign_scales[dst_rank] + static_cast<size_t>(slot) * sc_elems;
    half* dst_z = peer_foreign_zeros[dst_rank] + static_cast<size_t>(slot) * sc_elems;

    volta_p2p_copy_bytes_block(dst_w, src_w, wq_bytes_per_expert);
    volta_p2p_copy_bytes_block(dst_s, src_s, sc_bytes_per_expert);
    volta_p2p_copy_bytes_block(dst_z, src_z, sc_bytes_per_expert);
    __syncthreads();

    if (threadIdx.x == 0) {
      __threadfence_system();
      volta_st_release_sys_u32(peer_slot_ready_flags[dst_rank] + slot, epoch);
    }
  }
}

// Compute stream waits on local_slot_ready_flags[slot] >= epoch only after finishing native experts.
__global__ void volta_wait_foreign_slot_kernel(
    const uint32_t* __restrict__ local_slot_ready_flags,
    const ExpertRoutePlan* __restrict__ plan,
    int32_t my_rank,
    uint32_t epoch) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int32_t used = plan->foreign_used[my_rank];
  for (int s = 0; s < used; ++s) {
    if (!volta_spin_wait_ge_u32(local_slot_ready_flags + s, epoch, 100000000ULL)) {
      volta_record_timeout();
      return;
    }
  }
}

// 4-tensor Marlin uint4b8 P2P push kernel: copies (w1_q, w1_s, w2_q, w2_s) for each lent
// (dst_rank, slot) directly into peer MarlinSharedForeignSlotPool bank and flips .sys READY flag.
__global__ void volta_push_marlin_expert_p2p_kernel(
    int32_t my_rank,
    const ExpertRoutePlan* __restrict__ plan,
    const uint8_t* __restrict__ local_w1_q,
    const uint8_t* __restrict__ local_w1_s,
    const uint8_t* __restrict__ local_w2_q,
    const uint8_t* __restrict__ local_w2_s,
    uint8_t* const* __restrict__ peer_foreign_w1_q,
    uint8_t* const* __restrict__ peer_foreign_w1_s,
    uint8_t* const* __restrict__ peer_foreign_w2_q,
    uint8_t* const* __restrict__ peer_foreign_w2_s,
    uint32_t* const* __restrict__ peer_slot_ready_flags,
    int32_t experts_per_rank,
    size_t w1_q_bytes,
    size_t w1_s_bytes,
    size_t w2_q_bytes,
    size_t w2_s_bytes,
    uint32_t epoch) {
  const int world_size = plan->world_size;
  const int num_slots = plan->num_foreign_slots;
  const int total_pairs = world_size * num_slots;

  for (int p_idx = static_cast<int>(blockIdx.x); p_idx < total_pairs; p_idx += static_cast<int>(gridDim.x)) {
    const int dst_rank = p_idx / num_slots;
    const int slot = p_idx - dst_rank * num_slots;
    if (slot >= plan->foreign_used[dst_rank]) continue;
    if (plan->foreign_src_rank[dst_rank][slot] != my_rank) continue;
    if (plan->foreign_relay_parent[dst_rank][slot] >= 0) continue;

    const int32_t global_exp = plan->foreign_expert_id[dst_rank][slot];
    if (global_exp < 0) continue;
    const int32_t local_exp = global_exp - my_rank * experts_per_rank;
    if (local_exp < 0 || local_exp >= experts_per_rank) continue;

    volta_p2p_copy_bytes_block(
        peer_foreign_w1_q[dst_rank] + static_cast<size_t>(slot) * w1_q_bytes,
        local_w1_q + static_cast<size_t>(local_exp) * w1_q_bytes,
        w1_q_bytes);
    volta_p2p_copy_bytes_block(
        peer_foreign_w1_s[dst_rank] + static_cast<size_t>(slot) * w1_s_bytes,
        local_w1_s + static_cast<size_t>(local_exp) * w1_s_bytes,
        w1_s_bytes);
    volta_p2p_copy_bytes_block(
        peer_foreign_w2_q[dst_rank] + static_cast<size_t>(slot) * w2_q_bytes,
        local_w2_q + static_cast<size_t>(local_exp) * w2_q_bytes,
        w2_q_bytes);
    volta_p2p_copy_bytes_block(
        peer_foreign_w2_s[dst_rank] + static_cast<size_t>(slot) * w2_s_bytes,
        local_w2_s + static_cast<size_t>(local_exp) * w2_s_bytes,
        w2_s_bytes);
    __syncthreads();

    if (threadIdx.x == 0) {
      __threadfence_system();
      volta_st_release_sys_u32(peer_slot_ready_flags[dst_rank] + slot, epoch);
    }
  }
}

}  // namespace vml
