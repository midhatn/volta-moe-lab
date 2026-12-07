#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "../common/volta_sys_primitives.cuh"

namespace vml {

// Idea 5A: Decode-Optimal Direct P2P FP16 Custom AllReduce for sm_70 (NVLink 2.0 / nvdriver BAR1 P2P)
// One-shot path (small payloads <= 256 KB): every rank pulls directly from all peers' symmetric buffers
// using FP32 accumulation after a .sys release/acquire barrier (no CPU bounce).
__global__ void volta_p2p_allreduce_1shot_fp16_kernel(
    int32_t my_rank,
    int32_t world_size,
    const half* __restrict__ local_in,
    half* __restrict__ local_out,
    half* const* __restrict__ symm_buffers,
    uint32_t* const* __restrict__ peer_barrier_flags,
    uint32_t* __restrict__ local_barrier_flags,
    size_t num_elems,
    uint32_t epoch) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  // Stage 1: copy local_in -> symm_buffers[my_rank]
  half* my_symm = symm_buffers[my_rank];
  const size_t n2 = num_elems >> 1;
  const half2* in2 = reinterpret_cast<const half2*>(local_in);
  half2* my2 = reinterpret_cast<half2*>(my_symm);
  for (size_t i = tid; i < n2; i += stride) {
    my2[i] = in2[i];
  }
  if ((num_elems & 1u) != 0 && tid == 0) {
    my_symm[num_elems - 1] = local_in[num_elems - 1];
  }

  __shared__ unsigned int s_timed_out;
  if (threadIdx.x == 0) {
    s_timed_out = 0u;
  }
  // Global grid barrier via .sys atomic counter: last arriving block resets counter to 0 and signals peers.
  __syncthreads();
  __threadfence();
  if (threadIdx.x == 0) {
    uint32_t arrived = volta_atomic_add_sys_u32(local_barrier_flags + VML_MAX_RANKS, 1u) + 1u;
    if (arrived == gridDim.x) {
      *reinterpret_cast<volatile uint32_t*>(local_barrier_flags + VML_MAX_RANKS) = 0u;
      __threadfence_system();
      for (int p = 0; p < world_size; ++p) {
        volta_st_release_sys_u32(peer_barrier_flags[p] + my_rank, epoch);
      }
    }
  }

  // Wait until all peers have published epoch into local_barrier_flags[0..world_size-1]
  if (threadIdx.x < static_cast<unsigned int>(world_size)) {
    if (!volta_spin_wait_ge_u32(local_barrier_flags + threadIdx.x, epoch, 100000000ULL)) {
      atomicOr(&s_timed_out, 1u);
    }
  }
  __syncthreads();
  if (s_timed_out != 0u) {
    if (threadIdx.x == 0) {
      volta_record_timeout();
    }
    return;
  }

  // Stage 2: reduce in FP32 across all peers
  half2* out2 = reinterpret_cast<half2*>(local_out);
  for (size_t i = tid; i < n2; i += stride) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
#pragma unroll
    for (int p = 0; p < VML_MAX_RANKS; ++p) {
      if (p >= world_size) break;
      const half2 v = reinterpret_cast<const half2*>(symm_buffers[p])[i];
      const float2 fv = __half22float2(v);
      acc0 += fv.x;
      acc1 += fv.y;
    }
    out2[i] = __floats2half2_rn(acc0, acc1);
  }
  if ((num_elems & 1u) != 0 && tid == 0) {
    float acc = 0.0f;
    for (int p = 0; p < world_size; ++p) {
      acc += __half2float(symm_buffers[p][num_elems - 1]);
    }
    local_out[num_elems - 1] = __float2half(acc);
  }
}

// Two-shot path (> 256 KB): reduce-scatter into each rank's 1/world_size slice, then all-gather.
__global__ void volta_p2p_allreduce_2shot_fp16_kernel(
    int32_t my_rank,
    int32_t world_size,
    const half* __restrict__ local_in,
    half* __restrict__ local_out,
    half* const* __restrict__ symm_buffers,
    uint32_t* const* __restrict__ peer_barrier_flags,
    uint32_t* __restrict__ local_barrier_flags,
    size_t num_elems,
    uint32_t epoch_base) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;

  __shared__ unsigned int s_timed_out_1;
  __shared__ unsigned int s_timed_out_2;
  if (threadIdx.x == 0) {
    s_timed_out_1 = 0u;
    s_timed_out_2 = 0u;
  }
  // Upload input to my symmetric slot
  half* my_symm = symm_buffers[my_rank];
  for (size_t i = tid; i < num_elems; i += stride) {
    my_symm[i] = local_in[i];
  }
  __syncthreads();
  __threadfence();
  if (threadIdx.x == 0) {
    uint32_t arrived = volta_atomic_add_sys_u32(local_barrier_flags + VML_MAX_RANKS, 1u) + 1u;
    if (arrived == gridDim.x) {
      *reinterpret_cast<volatile uint32_t*>(local_barrier_flags + VML_MAX_RANKS) = 0u;
      __threadfence_system();
      for (int p = 0; p < world_size; ++p) {
        volta_st_release_sys_u32(peer_barrier_flags[p] + my_rank, epoch_base);
      }
    }
  }
  if (threadIdx.x < static_cast<unsigned int>(world_size)) {
    if (!volta_spin_wait_ge_u32(local_barrier_flags + threadIdx.x, epoch_base, 100000000ULL)) {
      atomicOr(&s_timed_out_1, 1u);
    }
  }
  __syncthreads();
  if (s_timed_out_1 != 0u) {
    if (threadIdx.x == 0) {
      volta_record_timeout();
    }
    return;
  }

  // Shot 1: Reduce-scatter slice owned by my_rank into my_symm[num_elems + i]
  const size_t chunk = (num_elems + world_size - 1) / world_size;
  const size_t start = static_cast<size_t>(my_rank) * chunk;
  const size_t end = (start + chunk < num_elems) ? (start + chunk) : num_elems;
  for (size_t i = start + tid; i < end; i += stride) {
    float acc = 0.0f;
    for (int p = 0; p < world_size; ++p) {
      acc += __half2float(symm_buffers[p][i]);
    }
    const half res = __float2half(acc);
    local_out[i] = res;
    my_symm[num_elems + i] = res;
  }
  __syncthreads();
  __threadfence();
  if (threadIdx.x == 0) {
    uint32_t arrived = volta_atomic_add_sys_u32(local_barrier_flags + VML_MAX_RANKS + 1, 1u) + 1u;
    if (arrived == gridDim.x) {
      *reinterpret_cast<volatile uint32_t*>(local_barrier_flags + VML_MAX_RANKS + 1) = 0u;
      __threadfence_system();
      for (int p = 0; p < world_size; ++p) {
        volta_st_release_sys_u32(peer_barrier_flags[p] + my_rank, epoch_base + 1u);
      }
    }
  }
  if (threadIdx.x < static_cast<unsigned int>(world_size)) {
    if (!volta_spin_wait_ge_u32(local_barrier_flags + threadIdx.x, epoch_base + 1u, 100000000ULL)) {
      atomicOr(&s_timed_out_2, 1u);
    }
  }
  __syncthreads();
  if (s_timed_out_2 != 0u) {
    if (threadIdx.x == 0) {
      volta_record_timeout();
    }
    return;
  }

  // Shot 2: All-gather reduced slices from peers' second half into local_out
  for (int p = 0; p < world_size; ++p) {
    if (p == my_rank) continue;
    const size_t p_start = static_cast<size_t>(p) * chunk;
    const size_t p_end = (p_start + chunk < num_elems) ? (p_start + chunk) : num_elems;
    const half* peer_red = symm_buffers[p] + num_elems;
    for (size_t i = p_start + tid; i < p_end; i += stride) {
      local_out[i] = peer_red[i];
    }
  }
}

cudaError_t p2p_allreduce_get_timeout_count(uint32_t* out) {
  return volta_tu_get_timeout_count(out);
}

cudaError_t p2p_allreduce_reset_timeout_count() {
  return volta_tu_reset_timeout_count();
}

}  // namespace vml

extern "C" {

int32_t vml_p2p_allreduce_1shot_fp16(
    int32_t my_rank,
    int32_t world_size,
    const void* local_in,
    void* local_out,
    void* const* symm_buffers,
    uint32_t* const* peer_barrier_flags,
    uint32_t* local_barrier_flags,
    size_t num_elems,
    uint32_t epoch,
    int32_t grid_blocks,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (grid_blocks <= 0) grid_blocks = 32;
  vml::volta_p2p_allreduce_1shot_fp16_kernel<<<grid_blocks, 256, 0, stream>>>(
      my_rank, world_size,
      reinterpret_cast<const half*>(local_in),
      reinterpret_cast<half*>(local_out),
      reinterpret_cast<half* const*>(symm_buffers),
      peer_barrier_flags, local_barrier_flags, num_elems, epoch);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t vml_p2p_allreduce_2shot_fp16(
    int32_t my_rank,
    int32_t world_size,
    const void* local_in,
    void* local_out,
    void* const* symm_buffers,
    uint32_t* const* peer_barrier_flags,
    uint32_t* local_barrier_flags,
    size_t num_elems,
    uint32_t epoch_base,
    int32_t grid_blocks,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (grid_blocks <= 0) grid_blocks = 32;
  vml::volta_p2p_allreduce_2shot_fp16_kernel<<<grid_blocks, 256, 0, stream>>>(
      my_rank, world_size,
      reinterpret_cast<const half*>(local_in),
      reinterpret_cast<half*>(local_out),
      reinterpret_cast<half* const*>(symm_buffers),
      peer_barrier_flags, local_barrier_flags, num_elems, epoch_base);
  return static_cast<int32_t>(cudaGetLastError());
}

}  // extern "C"
