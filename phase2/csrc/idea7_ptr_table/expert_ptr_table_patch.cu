#include "../common/volta_phase2_launchers.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>

namespace vml2 {

namespace {

// Volta (sm_70) enforces a 4,096-byte hardware kernel parameter space limit.
// 32 * sizeof(Sm70PtrPatchOp) (80 B) + 16 B = 2,576 B, safely under 4 KB.
constexpr int kMaxInlineOps = 32;

struct alignas(16) InlinePatchBatch {
  int32_t count;
  int32_t pad[3];
  Sm70PtrPatchOp ops[kMaxInlineOps];
};

static_assert(sizeof(Sm70ExpertPtrEntry) == 64, "Sm70ExpertPtrEntry must be 64B");
static_assert(sizeof(Sm70PtrPatchOp) == 80, "Sm70PtrPatchOp must be 80B");
static_assert(sizeof(InlinePatchBatch) <= 3584, "InlinePatchBatch exceeds sm_70 4KB param limit");

__global__ void vml2_patch_expert_ptr_table_dev_kernel(
    Sm70ExpertPtrEntry* __restrict__ table,
    uint64_t* __restrict__ hbm_mask,
    int32_t num_experts,
    int32_t mask_words,
    const Sm70PtrPatchOp* __restrict__ ops,
    int32_t num_ops) {
  const uint32_t tid = threadIdx.x;
  const uint32_t count = (num_ops > 0) ? static_cast<uint32_t>(num_ops) : 0U;
  for (uint32_t i = tid; i < count; i += blockDim.x) {
    const Sm70PtrPatchOp& op = ops[i];
    const int32_t e = op.expert_id;
    if (e >= 0 && e < num_experts) {
      Sm70ExpertPtrEntry& entry = table[e];
      entry.w1_ptr = op.w1_ptr;
      entry.w1_scale_ptr = op.w1_scale_ptr;
      entry.w2_ptr = op.w2_ptr;
      entry.w2_scale_ptr = op.w2_scale_ptr;
      entry.w1_zp_ptr = op.w1_zp_ptr;
      entry.w2_zp_ptr = op.w2_zp_ptr;
      entry.is_hbm = op.new_is_hbm;
      entry.slot_id = op.slot_id;
      entry.generation = op.generation;
    }
  }
  __syncthreads();

  if (tid == 0U) {
    for (uint32_t i = 0U; i < count; ++i) {
      const int e = ops[i].expert_id;
      if (e < 0 || e >= num_experts) continue;
      const int word = e >> 6;
      if (word >= mask_words) continue;
      const uint64_t bit = 1ULL << (e & 63);
      if (ops[i].new_is_hbm) {
        hbm_mask[word] |= bit;
      } else {
        hbm_mask[word] &= ~bit;
      }
    }
    __threadfence();
  }
}

__global__ void vml2_patch_expert_ptr_table_imm_kernel(
    Sm70ExpertPtrEntry* __restrict__ table,
    uint64_t* __restrict__ hbm_mask,
    int32_t num_experts,
    int32_t mask_words,
    InlinePatchBatch batch) {
  int tid = threadIdx.x;
  if (tid < batch.count) {
    const Sm70PtrPatchOp op = batch.ops[tid];
    if (op.expert_id >= 0 && op.expert_id < num_experts) {
      Sm70ExpertPtrEntry entry;
      entry.w1_ptr = op.w1_ptr;
      entry.w1_scale_ptr = op.w1_scale_ptr;
      entry.w2_ptr = op.w2_ptr;
      entry.w2_scale_ptr = op.w2_scale_ptr;
      entry.w1_zp_ptr = op.w1_zp_ptr;
      entry.w2_zp_ptr = op.w2_zp_ptr;
      entry.is_hbm = op.new_is_hbm;
      entry.slot_id = op.slot_id;
      entry.generation = op.generation;
      table[op.expert_id] = entry;
    }
  }
  __syncthreads();
  if (tid == 0) {
    for (int i = 0; i < batch.count; ++i) {
      const int e = batch.ops[i].expert_id;
      if (e < 0 || e >= num_experts) continue;
      const int word = e >> 6;
      if (word >= mask_words) continue;
      const uint64_t bit = 1ULL << (e & 63);
      if (batch.ops[i].new_is_hbm) {
        hbm_mask[word] |= bit;
      } else {
        hbm_mask[word] &= ~bit;
      }
    }
    __threadfence();
  }
}

__global__ void vml2_verify_expert_ptr_table_kernel(
    const Sm70ExpertPtrEntry* __restrict__ table,
    const uint64_t* __restrict__ hbm_mask,
    int32_t num_experts,
    int32_t mask_words,
    int32_t* __restrict__ error_count) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= num_experts) return;

  const Sm70ExpertPtrEntry entry = table[e];
  const int word = e >> 6;
  const uint64_t mask_bit =
      (word < mask_words) ? ((hbm_mask[word] >> (e & 63)) & 1ULL) : 0ULL;

  bool bad = false;
  if (entry.w1_ptr == 0ULL || entry.w1_scale_ptr == 0ULL ||
      entry.w2_ptr == 0ULL || entry.w2_scale_ptr == 0ULL) {
    bad = true;
  }
  if ((entry.is_hbm != 0U) != (mask_bit != 0ULL)) {
    bad = true;
  }
  if (bad) {
    atomicAdd(error_count, 1);
  }
}

}  // namespace

int32_t patch_expert_ptr_table_launch(
    Sm70ExpertPtrEntry* d_table,
    uint64_t* d_hbm_mask,
    int32_t num_experts,
    int32_t mask_words,
    const Sm70PtrPatchOp* ops_host_or_dev,
    int32_t ops_are_device,
    int32_t num_ops,
    uintptr_t stream_handle) {
  if (num_ops <= 0) return 0;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (ops_are_device) {
    int threads = 32;
    while (threads < num_ops && threads < 256) threads <<= 1;
    vml2_patch_expert_ptr_table_dev_kernel<<<1, threads, 0, stream>>>(
        d_table, d_hbm_mask, num_experts, mask_words, ops_host_or_dev, num_ops);
    return static_cast<int32_t>(cudaGetLastError());
  }

  int offset = 0;
  while (offset < num_ops) {
    InlinePatchBatch batch{};
    const int chunk = std::min(kMaxInlineOps, num_ops - offset);
    batch.count = chunk;
    for (int i = 0; i < chunk; ++i) {
      batch.ops[i] = ops_host_or_dev[offset + i];
    }
    vml2_patch_expert_ptr_table_imm_kernel<<<1, 32, 0, stream>>>(
        d_table, d_hbm_mask, num_experts, mask_words, batch);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int32_t>(err);
    offset += chunk;
  }
  return 0;
}

int32_t verify_expert_ptr_table_launch(
    const Sm70ExpertPtrEntry* d_table,
    const uint64_t* d_hbm_mask,
    int32_t num_experts,
    int32_t mask_words,
    int32_t* d_error_count,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  const int threads = 128;
  const int blocks = (num_experts + threads - 1) / threads;
  vml2_verify_expert_ptr_table_kernel<<<blocks, threads, 0, stream>>>(
      d_table, d_hbm_mask, num_experts, mask_words, d_error_count);
  return static_cast<int32_t>(cudaGetLastError());
}

}  // namespace vml2
