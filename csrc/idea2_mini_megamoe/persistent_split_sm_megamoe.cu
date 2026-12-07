#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../common/volta_sys_primitives.cuh"
#include "../idea1_roofline_w4a16/w4a16_sm70_gemm.cuh"

namespace vml {

// Option B (True Single-Kernel Volta Split-SM Persistent Megakernel):
// Partitions grid into:
//   - Comm SMs    (blockIdx.x < num_comm_sms): push lent W4A16 experts to peer foreign slots & flip .sys READY
//   - Compute SMs (blockIdx.x >= num_comm_sms): work-steal native expert tiles first, then spin-wait on
//     local foreign slot READY flags and execute borrowed-expert W4A16 -> FP16 WMMA tiles directly.
__global__ void volta_persistent_split_sm_megamoe_kernel(
    int32_t my_rank,
    int32_t num_comm_sms,
    uint32_t epoch,
    const ExpertRoutePlan* __restrict__ plan,
    const half* __restrict__ A_native,
    const int32_t* __restrict__ native_token_offsets,
    const int32_t* __restrict__ native_token_counts,
    const uint32_t* __restrict__ local_wq,
    const half* __restrict__ local_scales,
    const half* __restrict__ local_zeros,
    half* __restrict__ C_native,
    const half* __restrict__ A_foreign,
    const uint32_t* __restrict__ local_foreign_wq,
    const half* __restrict__ local_foreign_scales,
    const half* __restrict__ local_foreign_zeros,
    half* __restrict__ C_foreign,
    uint32_t* const* __restrict__ peer_foreign_wq,
    half* const* __restrict__ peer_foreign_scales,
    half* const* __restrict__ peer_foreign_zeros,
    uint32_t* __restrict__ local_slot_ready_flags,
    uint32_t* const* __restrict__ peer_slot_ready_flags,
    uint32_t* __restrict__ tile_work_counters,  // [0]: native tiles, [1..MAX_FOREIGN_SLOTS]: foreign slot tiles
    int32_t experts_per_rank,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  __shared__ half sA[32 * 24];
  __shared__ half sB[32 * 24];
  __shared__ float sC[32 * 32];
  __shared__ int32_t s_slot_ready;

  const size_t wq_elems = static_cast<size_t>(N) * (K >> 3);
  const size_t sc_elems = static_cast<size_t>(N) * (K / group_size);
  const size_t wq_bytes = wq_elems * sizeof(uint32_t);
  const size_t sc_bytes = sc_elems * sizeof(half);

  if (static_cast<int32_t>(blockIdx.x) < num_comm_sms) {
    const int world_size = plan->world_size;
    const int num_slots = plan->num_foreign_slots;
    const int total_pairs = world_size * num_slots;
    for (int p_idx = static_cast<int>(blockIdx.x); p_idx < total_pairs; p_idx += num_comm_sms) {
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
          wq_bytes);
      volta_p2p_copy_bytes_block(
          peer_foreign_scales[dst_rank] + static_cast<size_t>(slot) * sc_elems,
          local_scales + static_cast<size_t>(local_exp) * sc_elems,
          sc_bytes);
      volta_p2p_copy_bytes_block(
          peer_foreign_zeros[dst_rank] + static_cast<size_t>(slot) * sc_elems,
          local_zeros + static_cast<size_t>(local_exp) * sc_elems,
          sc_bytes);
      __syncthreads();
      if (threadIdx.x == 0) {
        __threadfence_system();
        volta_st_release_sys_u32(peer_slot_ready_flags[dst_rank] + slot, epoch);
      }
      __syncthreads();
    }
    return;
  }

  // Compute SMs: Phase 1 — Compute native local experts first (hiding remote weight pushes)
  const int32_t n_tiles = (N + 31) >> 5;
  const int32_t compute_rank = static_cast<int32_t>(blockIdx.x) - num_comm_sms;
  const int32_t num_compute_sms = static_cast<int32_t>(gridDim.x) - num_comm_sms;

  for (int32_t le = 0; le < experts_per_rank; ++le) {
    const int32_t M_e = native_token_counts[le];
    if (M_e <= 0) continue;
    const int32_t m_tiles = (M_e + 31) >> 5;
    const int32_t total_tiles = m_tiles * n_tiles;
    const int32_t tok_off = native_token_offsets[le];

    const half* A_e = A_native + static_cast<size_t>(tok_off) * K;
    half* C_e = C_native + static_cast<size_t>(tok_off) * N;
    const uint32_t* W_e = local_wq + static_cast<size_t>(le) * wq_elems;
    const half* sc_e = local_scales + static_cast<size_t>(le) * sc_elems;
    const half* zp_e = local_zeros + static_cast<size_t>(le) * sc_elems;

    for (int32_t t = compute_rank; t < total_tiles; t += num_compute_sms) {
      const int32_t tm = t / n_tiles;
      const int32_t tn = t - tm * n_tiles;
      w4a16_compute_tile_32x32_sm70(
          A_e, M_e, W_e, sc_e, zp_e, C_e,
          N, K, group_size, tm * 32, tn * 32,
          sA, sB, sC);
    }
  }

  // Phase 2 — Spin-wait on each borrowed foreign slot READY flag and execute borrowed GEMMs
  const int32_t used = plan->foreign_used[my_rank];
  for (int32_t s = 0; s < used; ++s) {
    const int32_t M_s = plan->foreign_token_count[my_rank][s];
    if (M_s <= 0) continue;

    if (threadIdx.x == 0) {
      const bool ok = volta_spin_wait_ge_u32(local_slot_ready_flags + s, epoch, 100000000ULL);
      if (!ok) {
        volta_record_timeout();
      }
      s_slot_ready = ok ? 1 : 0;
    }
    __syncthreads();
    if (!s_slot_ready) return;

    const int32_t m_tiles = (M_s + 31) >> 5;
    const int32_t total_tiles = m_tiles * n_tiles;
    const int32_t tok_off = plan->foreign_token_offset[my_rank][s];

    const half* A_s = A_foreign + static_cast<size_t>(tok_off) * K;
    half* C_s = C_foreign + static_cast<size_t>(tok_off) * N;
    const uint32_t* W_s = local_foreign_wq + static_cast<size_t>(s) * wq_elems;
    const half* sc_s = local_foreign_scales + static_cast<size_t>(s) * sc_elems;
    const half* zp_s = local_foreign_zeros + static_cast<size_t>(s) * sc_elems;

    while (true) {
      __shared__ int32_t next_tile;
      if (threadIdx.x == 0) {
        next_tile = static_cast<int32_t>(atomicAdd(tile_work_counters + 1 + s, 1u));
      }
      __syncthreads();
      if (next_tile >= total_tiles) break;

      const int32_t tm = next_tile / n_tiles;
      const int32_t tn = next_tile - tm * n_tiles;
      w4a16_compute_tile_32x32_sm70(
          A_s, M_s, W_s, sc_s, zp_s, C_s,
          N, K, group_size, tm * 32, tn * 32,
          sA, sB, sC);
    }
  }
}

cudaError_t persistent_megamoe_get_timeout_count(uint32_t* out) {
  return volta_tu_get_timeout_count(out);
}

cudaError_t persistent_megamoe_reset_timeout_count() {
  return volta_tu_reset_timeout_count();
}

}  // namespace vml

extern "C" int32_t vml_persistent_split_sm_megamoe(
    int32_t my_rank,
    int32_t total_sms,
    int32_t num_comm_sms,
    uint32_t epoch,
    const ExpertRoutePlan* plan,
    const void* A_native,
    const int32_t* native_token_offsets,
    const int32_t* native_token_counts,
    const void* local_wq,
    const void* local_scales,
    const void* local_zeros,
    void* C_native,
    const void* A_foreign,
    const void* local_foreign_wq,
    const void* local_foreign_scales,
    const void* local_foreign_zeros,
    void* C_foreign,
    uint32_t* const* peer_foreign_wq,
    void* const* peer_foreign_scales,
    void* const* peer_foreign_zeros,
    uint32_t* local_slot_ready_flags,
    uint32_t* const* peer_slot_ready_flags,
    uint32_t* tile_work_counters,
    int32_t experts_per_rank,
    int32_t N,
    int32_t K,
    int32_t group_size,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (total_sms <= 0) total_sms = 80;
  if (num_comm_sms <= 0 || num_comm_sms >= total_sms) num_comm_sms = 8;
  vml::volta_persistent_split_sm_megamoe_kernel<<<total_sms, 128, 0, stream>>>(
      my_rank, num_comm_sms, epoch, plan,
      reinterpret_cast<const half*>(A_native),
      native_token_offsets, native_token_counts,
      reinterpret_cast<const uint32_t*>(local_wq),
      reinterpret_cast<const half*>(local_scales),
      reinterpret_cast<const half*>(local_zeros),
      reinterpret_cast<half*>(C_native),
      reinterpret_cast<const half*>(A_foreign),
      reinterpret_cast<const uint32_t*>(local_foreign_wq),
      reinterpret_cast<const half*>(local_foreign_scales),
      reinterpret_cast<const half*>(local_foreign_zeros),
      reinterpret_cast<half*>(C_foreign),
      peer_foreign_wq,
      reinterpret_cast<half* const*>(peer_foreign_scales),
      reinterpret_cast<half* const*>(peer_foreign_zeros),
      local_slot_ready_flags, peer_slot_ready_flags, tile_work_counters,
      experts_per_rank, N, K, group_size);
  return static_cast<int32_t>(cudaGetLastError());
}
