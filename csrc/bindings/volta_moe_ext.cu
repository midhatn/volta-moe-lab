#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define VML_DEFINE_W4A16_GLOBALS
#include "../common/volta_sys_primitives.cuh"
#include "../idea1_roofline_w4a16/w4a16_sm70_gemm.cuh"
#include "../idea2_mini_megamoe/on_gpu_llep_planner.cuh"
#include "../idea2_mini_megamoe/dual_stream_overlap.cuh"
#include "../idea3_shared_foreign_slots/shared_foreign_slot_pool.cuh"
#include "../idea4_topology_relay/topology_relay_p2p.cuh"
#include "../idea5_decode_p2p_ar/hybrid_hot_tp_cold_ep.cuh"

// Cross-TU kernels (`vml_persistent_split_sm_megamoe`, `vml_p2p_allreduce_1shot_fp16`,
// `vml_p2p_allreduce_2shot_fp16`) are exported directly from their respective .cu files
// so every __global__ launch stays within its own CUDA translation unit without requiring -rdc=true.

namespace vml {
cudaError_t persistent_megamoe_get_timeout_count(uint32_t* out);
cudaError_t persistent_megamoe_reset_timeout_count();
cudaError_t p2p_allreduce_get_timeout_count(uint32_t* out);
cudaError_t p2p_allreduce_reset_timeout_count();
}  // namespace vml

extern "C" {

int32_t vml_get_abi_version(void) {
  return 20261202;
}

int32_t vml_get_timeout_count(uint32_t* out_count) {
  if (!out_count) return static_cast<int32_t>(cudaErrorInvalidValue);
  uint32_t c_ext = 0u;
  uint32_t c_mega = 0u;
  uint32_t c_ar = 0u;
  cudaError_t err = volta_tu_get_timeout_count(&c_ext);
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  err = vml::persistent_megamoe_get_timeout_count(&c_mega);
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  err = vml::p2p_allreduce_get_timeout_count(&c_ar);
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  *out_count = c_ext + c_mega + c_ar;
  return 0;
}

int32_t vml_reset_timeout_count(void) {
  cudaError_t err = volta_tu_reset_timeout_count();
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  err = vml::persistent_megamoe_reset_timeout_count();
  if (err != cudaSuccess) return static_cast<int32_t>(err);
  err = vml::p2p_allreduce_reset_timeout_count();
  return static_cast<int32_t>(err);
}

int32_t vml_w4a16_grouped_gemm_fp16(
    const void* A,
    const void* W_q,
    const void* scales,
    const void* zeros,
    void* C,
    const int32_t* expert_ids,
    const int32_t* token_offsets,
    const int32_t* token_counts,
    int32_t num_active_slots,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t grid_blocks,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (grid_blocks <= 0) grid_blocks = 160;
  vml::volta_w4a16_grouped_gemm_fp16_kernel<<<grid_blocks, 128, 0, stream>>>(
      reinterpret_cast<const half*>(A),
      reinterpret_cast<const uint32_t*>(W_q),
      reinterpret_cast<const half*>(scales),
      reinterpret_cast<const half*>(zeros),
      reinterpret_cast<half*>(C),
      expert_ids,
      token_offsets,
      token_counts,
      num_active_slots,
      N, K, group_size);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vml_swiglu_fp16(
    const void* gate_up,
    void* out,
    int64_t total_tokens,
    int32_t I,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  const int64_t total = total_tokens * I;
  if (total <= 0) return 0;
  const int threads = 256;
  const int blocks = static_cast<int>((total + threads - 1) / threads);
  vml::volta_swiglu_fp16_kernel<<<blocks, threads, 0, stream>>>(
      reinterpret_cast<const half*>(gate_up),
      reinterpret_cast<half*>(out),
      total_tokens, I);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vml_exchange_counts_p2p(
    int32_t my_rank,
    int32_t world_size,
    int32_t num_experts,
    const int32_t* local_counts,
    int32_t* const* peer_count_tables,
    uint32_t* const* peer_count_flags,
    uint32_t epoch,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  vml::volta_exchange_counts_p2p_kernel<<<1, 256, 0, stream>>>(
      my_rank, world_size, num_experts, local_counts,
      peer_count_tables, peer_count_flags, epoch);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vml_llep_plan(
    int32_t world_size,
    int32_t num_experts,
    int32_t num_foreign_slots,
    int32_t min_spill_tokens,
    float capacity_factor,
    const int32_t* local_count_table,
    const uint32_t* local_count_flags,
    uint32_t epoch,
    const TopologyConfig* topo,
    ExpertRoutePlan* plan_out,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  vml::volta_llep_plan_kernel<<<1, 32, 0, stream>>>(
      world_size, num_experts, num_foreign_slots, min_spill_tokens,
      capacity_factor, local_count_table, local_count_flags, epoch,
      *topo, plan_out);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vml_push_foreign_weights_p2p(
    int32_t my_rank,
    const ExpertRoutePlan* plan,
    const void* local_wq,
    const void* local_scales,
    const void* local_zeros,
    uint32_t* const* peer_foreign_wq,
    void* const* peer_foreign_scales,
    void* const* peer_foreign_zeros,
    uint32_t* const* peer_slot_ready_flags,
    int32_t experts_per_rank,
    size_t wq_bytes_per_expert,
    size_t sc_bytes_per_expert,
    uint32_t epoch,
    int32_t grid_blocks,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (grid_blocks <= 0) grid_blocks = 16;
  vml::volta_push_foreign_weights_p2p_kernel<<<grid_blocks, 256, 0, stream>>>(
      my_rank, plan,
      reinterpret_cast<const uint32_t*>(local_wq),
      reinterpret_cast<const half*>(local_scales),
      reinterpret_cast<const half*>(local_zeros),
      peer_foreign_wq,
      reinterpret_cast<half* const*>(peer_foreign_scales),
      reinterpret_cast<half* const*>(peer_foreign_zeros),
      peer_slot_ready_flags,
      experts_per_rank, wq_bytes_per_expert, sc_bytes_per_expert, epoch);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vml_wait_foreign_slot(
    const uint32_t* local_slot_ready_flags,
    const ExpertRoutePlan* plan,
    int32_t my_rank,
    uint32_t epoch,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  vml::volta_wait_foreign_slot_kernel<<<1, 32, 0, stream>>>(
      local_slot_ready_flags, plan, my_rank, epoch);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vml_push_marlin_expert_p2p(
    int32_t my_rank,
    const ExpertRoutePlan* plan,
    const void* local_w1_q,
    const void* local_w1_s,
    const void* local_w2_q,
    const void* local_w2_s,
    void* const* peer_foreign_w1_q,
    void* const* peer_foreign_w1_s,
    void* const* peer_foreign_w2_q,
    void* const* peer_foreign_w2_s,
    uint32_t* const* peer_slot_ready_flags,
    int32_t experts_per_rank,
    size_t w1_q_bytes,
    size_t w1_s_bytes,
    size_t w2_q_bytes,
    size_t w2_s_bytes,
    uint32_t epoch,
    int32_t grid_blocks,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (grid_blocks <= 0) grid_blocks = 32;
  vml::volta_push_marlin_expert_p2p_kernel<<<grid_blocks, 256, 0, stream>>>(
      my_rank, plan,
      reinterpret_cast<const uint8_t*>(local_w1_q),
      reinterpret_cast<const uint8_t*>(local_w1_s),
      reinterpret_cast<const uint8_t*>(local_w2_q),
      reinterpret_cast<const uint8_t*>(local_w2_s),
      reinterpret_cast<uint8_t* const*>(peer_foreign_w1_q),
      reinterpret_cast<uint8_t* const*>(peer_foreign_w1_s),
      reinterpret_cast<uint8_t* const*>(peer_foreign_w2_q),
      reinterpret_cast<uint8_t* const*>(peer_foreign_w2_s),
      peer_slot_ready_flags,
      experts_per_rank, w1_q_bytes, w1_s_bytes, w2_q_bytes, w2_s_bytes, epoch);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vml_prepare_shared_slot_bank(
    uint32_t* bank_ready_flags,
    uint32_t* tile_work_counters,
    int32_t num_slots,
    uint32_t prev_epoch_guard,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  vml::volta_prepare_shared_slot_bank_kernel<<<1, 32, 0, stream>>>(
      bank_ready_flags, tile_work_counters, num_slots, prev_epoch_guard);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vml_relay_broadcast_stage1(
    int32_t my_rank,
    const ExpertRoutePlan* plan,
    const void* local_wq,
    const void* local_scales,
    const void* local_zeros,
    uint32_t* const* peer_foreign_wq,
    void* const* peer_foreign_scales,
    void* const* peer_foreign_zeros,
    uint32_t* const* peer_slot_ready_flags,
    int32_t experts_per_rank,
    size_t wq_bytes_per_expert,
    size_t sc_bytes_per_expert,
    uint32_t epoch,
    int32_t grid_blocks,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (grid_blocks <= 0) grid_blocks = 16;
  vml::volta_relay_broadcast_stage1_kernel<<<grid_blocks, 256, 0, stream>>>(
      my_rank, plan,
      reinterpret_cast<const uint32_t*>(local_wq),
      reinterpret_cast<const half*>(local_scales),
      reinterpret_cast<const half*>(local_zeros),
      peer_foreign_wq,
      reinterpret_cast<half* const*>(peer_foreign_scales),
      reinterpret_cast<half* const*>(peer_foreign_zeros),
      peer_slot_ready_flags,
      experts_per_rank, wq_bytes_per_expert, sc_bytes_per_expert, epoch);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vml_relay_broadcast_stage2(
    int32_t my_rank,
    const ExpertRoutePlan* plan,
    const void* local_foreign_wq,
    const void* local_foreign_scales,
    const void* local_foreign_zeros,
    const uint32_t* local_slot_ready_flags,
    uint32_t* const* peer_foreign_wq,
    void* const* peer_foreign_scales,
    void* const* peer_foreign_zeros,
    uint32_t* const* peer_slot_ready_flags,
    size_t wq_bytes_per_expert,
    size_t sc_bytes_per_expert,
    uint32_t epoch,
    int32_t grid_blocks,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (grid_blocks <= 0) grid_blocks = 16;
  vml::volta_relay_broadcast_stage2_kernel<<<grid_blocks, 256, 0, stream>>>(
      my_rank, plan,
      reinterpret_cast<const uint32_t*>(local_foreign_wq),
      reinterpret_cast<const half*>(local_foreign_scales),
      reinterpret_cast<const half*>(local_foreign_zeros),
      local_slot_ready_flags,
      peer_foreign_wq,
      reinterpret_cast<half* const*>(peer_foreign_scales),
      reinterpret_cast<half* const*>(peer_foreign_zeros),
      peer_slot_ready_flags,
      wq_bytes_per_expert, sc_bytes_per_expert, epoch);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vml_partition_hot_cold(
    const int32_t* topk_ids,
    const uint8_t* hot_expert_bitmap,
    int32_t* hot_pair_indices,
    int32_t* cold_pair_indices,
    int32_t* hot_count,
    int32_t* cold_count,
    int32_t total_pairs,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (total_pairs <= 0) return 0;
  const int threads = 256;
  const int blocks = (total_pairs + threads - 1) / threads;
  vml::volta_partition_hot_cold_kernel<<<blocks, threads, 0, stream>>>(
      topk_ids, hot_expert_bitmap,
      hot_pair_indices, cold_pair_indices, hot_count, cold_count, total_pairs);
  return static_cast<int32_t>(cudaGetLastError());
}

}  // extern "C"
