#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../common/volta_sys_primitives.cuh"

namespace vml {

// Idea 4: Topology-Aware 1-Hop Neighbor & 2-Step Binomial Relay Broadcast
// Replaces NVSwitch multicast (unavailable on V100-SXM2 / PCIe) on 4-8 GPU rigs:
// - Stage 1: Owner rank pushes hot expert to primary 1-hop helper (foreign_relay_parent < 0),
//            flipping peer_slot_ready_flags[dst][slot] = epoch.
// - Stage 2: Primary helper relays from its local foreign slot to secondary 1-hop helper
//            (foreign_relay_parent == my_rank) concurrently with any remaining direct owner transfers.

__global__ void volta_relay_broadcast_stage1_kernel(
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
  const int world_size = plan->world_size;
  const int num_slots = plan->num_foreign_slots;
  const int total_pairs = world_size * num_slots;
  const size_t wq_elems = wq_bytes_per_expert / sizeof(uint32_t);
  const size_t sc_elems = sc_bytes_per_expert / sizeof(half);

  for (int p_idx = static_cast<int>(blockIdx.x); p_idx < total_pairs; p_idx += static_cast<int>(gridDim.x)) {
    const int dst_rank = p_idx / num_slots;
    const int slot = p_idx - dst_rank * num_slots;
    if (slot >= plan->foreign_used[dst_rank]) continue;
    if (plan->foreign_src_rank[dst_rank][slot] != my_rank) continue;
    if (plan->foreign_relay_parent[dst_rank][slot] >= 0) continue;

    const int32_t global_exp = plan->foreign_expert_id[dst_rank][slot];
    const int32_t local_exp = global_exp - my_rank * experts_per_rank;
    if (local_exp < 0 || local_exp >= experts_per_rank) continue;

    volta_p2p_copy_bytes_block(
        peer_foreign_wq[dst_rank] + static_cast<size_t>(slot) * wq_elems,
        local_wq + static_cast<size_t>(local_exp) * wq_elems,
        wq_bytes_per_expert);
    volta_p2p_copy_bytes_block(
        peer_foreign_scales[dst_rank] + static_cast<size_t>(slot) * sc_elems,
        local_scales + static_cast<size_t>(local_exp) * sc_elems,
        sc_bytes_per_expert);
    volta_p2p_copy_bytes_block(
        peer_foreign_zeros[dst_rank] + static_cast<size_t>(slot) * sc_elems,
        local_zeros + static_cast<size_t>(local_exp) * sc_elems,
        sc_bytes_per_expert);
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence_system();
      volta_st_release_sys_u32(peer_slot_ready_flags[dst_rank] + slot, epoch);
    }
  }
}

__global__ void volta_relay_broadcast_stage2_kernel(
    int32_t my_rank,
    const ExpertRoutePlan* __restrict__ plan,
    const uint32_t* __restrict__ local_foreign_wq,
    const half* __restrict__ local_foreign_scales,
    const half* __restrict__ local_foreign_zeros,
    const uint32_t* __restrict__ local_slot_ready_flags,
    uint32_t* const* __restrict__ peer_foreign_wq,
    half* const* __restrict__ peer_foreign_scales,
    half* const* __restrict__ peer_foreign_zeros,
    uint32_t* const* __restrict__ peer_slot_ready_flags,
    size_t wq_bytes_per_expert,
    size_t sc_bytes_per_expert,
    uint32_t epoch) {
  const int world_size = plan->world_size;
  const int num_slots = plan->num_foreign_slots;
  const int total_pairs = world_size * num_slots;
  const size_t wq_elems = wq_bytes_per_expert / sizeof(uint32_t);
  const size_t sc_elems = sc_bytes_per_expert / sizeof(half);

  __shared__ int32_t s_slot_ready;
  for (int p_idx = static_cast<int>(blockIdx.x); p_idx < total_pairs; p_idx += static_cast<int>(gridDim.x)) {
    const int dst_rank = p_idx / num_slots;
    const int dst_slot = p_idx - dst_rank * num_slots;
    if (dst_slot >= plan->foreign_used[dst_rank]) continue;
    if (plan->foreign_relay_parent[dst_rank][dst_slot] != my_rank) continue;

    // Locate which local foreign slot holds the same expert ID on my_rank
    const int32_t target_exp = plan->foreign_expert_id[dst_rank][dst_slot];
    int my_src_slot = -1;
    for (int s = 0; s < plan->foreign_used[my_rank]; ++s) {
      if (plan->foreign_expert_id[my_rank][s] == target_exp &&
          plan->foreign_relay_parent[my_rank][s] < 0) {
        my_src_slot = s;
        break;
      }
    }
    if (my_src_slot < 0) continue;

    if (threadIdx.x == 0) {
      const bool ok = volta_spin_wait_ge_u32(local_slot_ready_flags + my_src_slot, epoch, 100000000ULL);
      if (!ok) {
        volta_record_timeout();
      }
      s_slot_ready = ok ? 1 : 0;
    }
    __syncthreads();
    if (!s_slot_ready) return;

    volta_p2p_copy_bytes_block(
        peer_foreign_wq[dst_rank] + static_cast<size_t>(dst_slot) * wq_elems,
        local_foreign_wq + static_cast<size_t>(my_src_slot) * wq_elems,
        wq_bytes_per_expert);
    volta_p2p_copy_bytes_block(
        peer_foreign_scales[dst_rank] + static_cast<size_t>(dst_slot) * sc_elems,
        local_foreign_scales + static_cast<size_t>(my_src_slot) * sc_elems,
        sc_bytes_per_expert);
    volta_p2p_copy_bytes_block(
        peer_foreign_zeros[dst_rank] + static_cast<size_t>(dst_slot) * sc_elems,
        local_foreign_zeros + static_cast<size_t>(my_src_slot) * sc_elems,
        sc_bytes_per_expert);
    __syncthreads();

    if (threadIdx.x == 0) {
      __threadfence_system();
      volta_st_release_sys_u32(peer_slot_ready_flags[dst_rank] + dst_slot, epoch);
    }
  }
}

}  // namespace vml
