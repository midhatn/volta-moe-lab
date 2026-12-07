#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#include "../common/volta_sys_primitives.cuh"

namespace vml {

// Each rank writes its [num_experts] token counts directly into peer P2P count buffers
// and flips peer ready flag with st.release.sys.global.u32 (no CPU trip or NCCL collective).
__global__ void volta_exchange_counts_p2p_kernel(
    int32_t my_rank,
    int32_t world_size,
    int32_t num_experts,
    const int32_t* __restrict__ local_counts,
    int32_t* const* __restrict__ peer_count_tables,  // [world_size] pointers to [world_size * num_experts]
    uint32_t* const* __restrict__ peer_count_flags,  // [world_size] pointers to [world_size]
    uint32_t epoch) {
  const int tid = static_cast<int>(threadIdx.x);
  for (int peer = 0; peer < world_size; ++peer) {
    int32_t* dst = peer_count_tables[peer] + static_cast<size_t>(my_rank) * num_experts;
    for (int e = tid; e < num_experts; e += static_cast<int>(blockDim.x)) {
      dst[e] = local_counts[e];
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    for (int peer = 0; peer < world_size; ++peer) {
      volta_st_release_sys_u32(peer_count_flags[peer] + my_rank, epoch);
    }
  }
}

// Single-CTA deterministic GPU LLEP planner with 1-hop topology masking.
// Computes identical ExpertRoutePlan on every GPU with static shapes (CUDA Graph safe).
__global__ void volta_llep_plan_kernel(
    int32_t world_size,
    int32_t num_experts,
    int32_t num_foreign_slots,
    int32_t min_spill_tokens,
    float capacity_factor,
    const int32_t* __restrict__ local_count_table,  // [world_size, num_experts]
    const uint32_t* __restrict__ local_count_flags, // [world_size]
    uint32_t epoch,
    const TopologyConfig topo,
    ExpertRoutePlan* __restrict__ plan) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  for (int r = 0; r < world_size; ++r) {
    if (!volta_spin_wait_ge_u32(local_count_flags + r, epoch, 50000000ULL)) {
      volta_record_timeout();
      return;
    }
  }

  plan->world_size = world_size;
  plan->num_experts = num_experts;
  plan->num_foreign_slots = num_foreign_slots;
  plan->min_spill_tokens = min_spill_tokens;

  int32_t total_routes = 0;
  int32_t order[VML_MAX_EXPERTS];
  for (int e = 0; e < num_experts; ++e) {
    int32_t sum_e = 0;
    for (int r = 0; r < world_size; ++r) {
      sum_e += local_count_table[r * num_experts + e];
    }
    plan->expert_total_load[e] = sum_e;
    plan->home_tokens[e] = 0;
    total_routes += sum_e;
    order[e] = e;
  }

  const int32_t avg = (total_routes + world_size - 1) / (world_size > 0 ? world_size : 1);
  int32_t cap = static_cast<int32_t>(static_cast<float>(avg) * capacity_factor);
  if (cap < 1) cap = 1;
  plan->capacity_per_rank = cap;

  for (int r = 0; r < world_size; ++r) {
    plan->rank_total_load[r] = 0;
    plan->foreign_used[r] = 0;
    for (int s = 0; s < VML_MAX_FOREIGN_SLOTS; ++s) {
      plan->foreign_expert_id[r][s] = -1;
      plan->foreign_src_rank[r][s] = -1;
      plan->foreign_token_offset[r][s] = 0;
      plan->foreign_token_count[r][s] = 0;
      plan->foreign_relay_parent[r][s] = -1;
    }
  }

  // Insertion sort experts hottest-first (bounded N <= 512)
  for (int i = 1; i < num_experts; ++i) {
    int key = order[i];
    int32_t key_load = plan->expert_total_load[key];
    int j = i - 1;
    while (j >= 0 && plan->expert_total_load[order[j]] < key_load) {
      order[j + 1] = order[j];
      --j;
    }
    order[j + 1] = key;
  }

  const int32_t exp_per_rank = (num_experts + world_size - 1) / (world_size > 0 ? world_size : 1);

  for (int idx = 0; idx < num_experts; ++idx) {
    const int e = order[idx];
    const int32_t load_e = plan->expert_total_load[e];
    if (load_e <= 0) continue;

    const int home = (exp_per_rank > 0) ? (e / exp_per_rank) : 0;
    const int32_t room_home = (cap > plan->rank_total_load[home]) ? (cap - plan->rank_total_load[home]) : 0;
    int32_t keep = (load_e < room_home) ? load_e : room_home;
    int32_t rest = load_e - keep;
    if (rest > 0 && rest < min_spill_tokens) {
      keep += rest;
      rest = 0;
    }

    plan->home_tokens[e] = keep;
    plan->rank_total_load[home] += keep;
    int32_t tok_cursor = keep;
    int first_helper = -1;

    while (rest > 0) {
      if (rest < min_spill_tokens) {
        plan->home_tokens[e] += rest;
        plan->rank_total_load[home] += rest;
        rest = 0;
        break;
      }

      // Pick least-loaded 1-hop neighbor (or 2-hop relay peer if allowed) with a free foreign slot
      int best_helper = -1;
      int best_parent = -1;
      int32_t best_load = 0x7fffffff;

      for (int h = 0; h < world_size; ++h) {
        if (h == home) continue;
        if (plan->foreign_used[h] >= num_foreign_slots) continue;
        const bool is_1hop = ((topo.neighbor_mask[home] >> h) & 1u) != 0;
        int relay_parent = -1;
        if (!is_1hop) {
          if (topo.max_relay_hops < 2 || first_helper < 0) continue;
          if (((topo.neighbor_mask[first_helper] >> h) & 1u) == 0) continue;
          relay_parent = first_helper;
        }
        if (plan->rank_total_load[h] < best_load && plan->rank_total_load[h] < cap) {
          best_load = plan->rank_total_load[h];
          best_helper = h;
          best_parent = relay_parent;
        }
      }

      if (best_helper < 0) {
        // No eligible helper has remaining capacity; home absorbs remainder
        plan->home_tokens[e] += rest;
        plan->rank_total_load[home] += rest;
        rest = 0;
        break;
      }

      const int32_t room_h = cap - plan->rank_total_load[best_helper];
      int32_t chunk = (rest < room_h) ? rest : room_h;
      if (chunk < min_spill_tokens && rest >= min_spill_tokens) {
        chunk = (room_h >= min_spill_tokens) ? min_spill_tokens : room_h;
      }
      if (chunk <= 0) {
        plan->home_tokens[e] += rest;
        plan->rank_total_load[home] += rest;
        rest = 0;
        break;
      }

      const int slot = plan->foreign_used[best_helper];
      plan->foreign_used[best_helper] = slot + 1;
      plan->foreign_expert_id[best_helper][slot] = e;
      plan->foreign_src_rank[best_helper][slot] = home;
      plan->foreign_token_offset[best_helper][slot] = tok_cursor;
      plan->foreign_token_count[best_helper][slot] = chunk;
      plan->foreign_relay_parent[best_helper][slot] = best_parent;
      plan->rank_total_load[best_helper] += chunk;
      if (first_helper < 0 && best_parent < 0) {
        first_helper = best_helper;
      }
      tok_cursor += chunk;
      rest -= chunk;
    }
  }
}

}  // namespace vml
