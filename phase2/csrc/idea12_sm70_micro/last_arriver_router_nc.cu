#include "../common/volta_phase2_launchers.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace vml2 {

namespace {

constexpr int kRouterBlock = 256;
constexpr int kMaxSmemLogits = 1024;

__device__ __forceinline__ float fma_half2_u32(uint32_t a_bits, uint32_t b_bits, float acc) {
  const half a0 = __ushort_as_half(static_cast<unsigned short>(a_bits));
  const half a1 = __ushort_as_half(static_cast<unsigned short>(a_bits >> 16));
  const half b0 = __ushort_as_half(static_cast<unsigned short>(b_bits));
  const half b1 = __ushort_as_half(static_cast<unsigned short>(b_bits >> 16));
  acc = fmaf(__half2float(a0), __half2float(b0), acc);
  acc = fmaf(__half2float(a1), __half2float(b1), acc);
  return acc;
}

__device__ __forceinline__ bool is_better_logit(
    float v_a, int32_t id_a, float v_b, int32_t id_b) {
  if (id_a < 0) return false;
  if (id_b < 0) return true;
  return (v_a > v_b) || (v_a == v_b && id_a < id_b);
}

// Batched (M = 1..16) Last-Arriver Cooperative Gate GEMV + Softmax TopK kernel on sm_70:
// - grid.x = expert index (0..num_experts-1), grid.y = token index (0..batch_size-1).
// - Vectorized 128-bit (uint4) / 32-bit (half2) FP16 dot loop with scalar tail fallback.
// - Synchronizes per token via `atom.global.acq_rel.gpu.add.u32` (NO __threadfence(), NO polling!).
// - Parallel 256-thread CTA softmax (`max`/`sum_exp`) and deterministic TopK (lowest ID breaks ties),
//   caching logits in shared memory when num_experts <= 1024 (zero local arrays / zero spills).
// - Reads logits via explicit L2-coherent `ld.global.cg.f32` matching `st.global.cg.f32`.
// - Self-resets `arrival_counters[tok] = 0U` via `st.release.gpu.global.u32` AFTER TopK finishes.
__global__ void __launch_bounds__(256, 2) vml2_last_arriver_gate_topk_kernel(
    const half* __restrict__ hidden,          // [batch_size, hidden_dim]
    const half* __restrict__ gate_weight,     // [num_experts, hidden_dim]
    const float* __restrict__ gate_bias,      // [num_experts] or nullptr
    float* __restrict__ logits,               // [batch_size, num_experts]
    uint32_t* __restrict__ arrival_counters,  // [batch_size], zero-initialized once
    int32_t* __restrict__ topk_ids,           // [batch_size, top_k]
    float* __restrict__ topk_weights,         // [batch_size, top_k]
    int32_t batch_size,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k) {
  const int e = blockIdx.x;
  const int tok = blockIdx.y;
  if (e >= num_experts || tok >= batch_size) return;

  const half* h_row = hidden + static_cast<size_t>(tok) * hidden_dim;
  const half* w_row = gate_weight + static_cast<size_t>(e) * hidden_dim;
  float* tok_logits = logits + static_cast<size_t>(tok) * num_experts;

  float sum = 0.0f;
  const uintptr_t align_bits =
      reinterpret_cast<uintptr_t>(h_row) | reinterpret_cast<uintptr_t>(w_row);
  int k_tail = 0;
  if ((align_bits & 15U) == 0U) {
    const int vec8 = hidden_dim >> 3;
    const uint4* __restrict__ h4 = reinterpret_cast<const uint4*>(h_row);
    const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w_row);
#pragma unroll 1
    for (int v = static_cast<int>(threadIdx.x); v < vec8; v += kRouterBlock) {
      const uint4 hv = h4[v];
      const uint4 wv = w4[v];
      sum = fma_half2_u32(hv.x, wv.x, sum);
      sum = fma_half2_u32(hv.y, wv.y, sum);
      sum = fma_half2_u32(hv.z, wv.z, sum);
      sum = fma_half2_u32(hv.w, wv.w, sum);
    }
    k_tail = vec8 << 3;
  } else if ((align_bits & 3U) == 0U) {
    const int vec2 = hidden_dim >> 1;
    const half2* __restrict__ h2 = reinterpret_cast<const half2*>(h_row);
    const half2* __restrict__ w2 = reinterpret_cast<const half2*>(w_row);
#pragma unroll 1
    for (int v = static_cast<int>(threadIdx.x); v < vec2; v += kRouterBlock) {
      const float2 hf = __half22float2(h2[v]);
      const float2 wf = __half22float2(w2[v]);
      sum = fmaf(hf.x, wf.x, sum);
      sum = fmaf(hf.y, wf.y, sum);
    }
    k_tail = vec2 << 1;
  }
#pragma unroll 1
  for (int k = k_tail + static_cast<int>(threadIdx.x); k < hidden_dim; k += kRouterBlock) {
    sum = fmaf(__half2float(h_row[k]), __half2float(w_row[k]), sum);
  }

  __shared__ float s_warp_val[8];
  __shared__ int32_t s_warp_id[8];
  __shared__ float s_logits[kMaxSmemLogits];
  __shared__ uint32_t s_used[kMaxSmemLogits / 32];
  __shared__ float s_max_v;
  __shared__ float s_inv_sum;
  __shared__ bool is_last_arriver;

  const int lane = static_cast<int>(threadIdx.x & 31U);
  const int warp = static_cast<int>(threadIdx.x >> 5);
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFU, sum, offset);
  }
  if (lane == 0) s_warp_val[warp] = sum;
  __syncthreads();

  if (warp == 0) {
    float bsum = (lane < (kRouterBlock / 32)) ? s_warp_val[lane] : 0.0f;
    for (int offset = 4; offset > 0; offset >>= 1) {
      bsum += __shfl_down_sync(0xFFFFFFFFU, bsum, offset);
    }
    if (lane == 0) {
      if (gate_bias) bsum += gate_bias[e];
      vml2_st_cg_f32(tok_logits + e, bsum);
      uint32_t old = vml2_atom_global_acq_rel_gpu_add_u32(arrival_counters + tok, 1U);
      is_last_arriver = (old == static_cast<uint32_t>(num_experts - 1));
    }
  }
  __syncthreads();

  if (!is_last_arriver) return;

  const bool use_smem = (num_experts <= kMaxSmemLogits);
  if (use_smem && threadIdx.x < (kMaxSmemLogits / 32)) {
    s_used[threadIdx.x] = 0U;
  }

  // 1. Parallel CTA-wide max reduction (+ single coalesced L2-coherent read into smem)
  float local_max = -INFINITY;
#pragma unroll 1
  for (int i = static_cast<int>(threadIdx.x); i < num_experts; i += kRouterBlock) {
    const float v = vml2_ld_cg_f32(tok_logits + i);
    if (use_smem) s_logits[i] = v;
    if (v > local_max) local_max = v;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_down_sync(0xFFFFFFFFU, local_max, offset);
    if (other > local_max) local_max = other;
  }
  if (lane == 0) s_warp_val[warp] = local_max;
  __syncthreads();

  if (warp == 0) {
    float bmax = (lane < (kRouterBlock / 32)) ? s_warp_val[lane] : -INFINITY;
    for (int offset = 4; offset > 0; offset >>= 1) {
      const float other = __shfl_down_sync(0xFFFFFFFFU, bmax, offset);
      if (other > bmax) bmax = other;
    }
    if (lane == 0) s_max_v = bmax;
  }
  __syncthreads();
  const float max_v = s_max_v;

  // 2. Parallel CTA-wide softmax denominator reduction
  float local_sum = 0.0f;
#pragma unroll 1
  for (int i = static_cast<int>(threadIdx.x); i < num_experts; i += kRouterBlock) {
    const float v = use_smem ? s_logits[i] : vml2_ld_cg_f32(tok_logits + i);
    local_sum += expf(v - max_v);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    local_sum += __shfl_down_sync(0xFFFFFFFFU, local_sum, offset);
  }
  if (lane == 0) s_warp_val[warp] = local_sum;
  __syncthreads();

  if (warp == 0) {
    float bsum = (lane < (kRouterBlock / 32)) ? s_warp_val[lane] : 0.0f;
    for (int offset = 4; offset > 0; offset >>= 1) {
      bsum += __shfl_down_sync(0xFFFFFFFFU, bsum, offset);
    }
    if (lane == 0) s_inv_sum = 1.0f / bsum;
  }
  __syncthreads();
  const float inv_sum = s_inv_sum;

  // 3. Parallel CTA-wide deterministic TopK (exact tie-break: lowest expert ID wins)
  int32_t* out_ids = topk_ids + static_cast<size_t>(tok) * top_k;
  float* out_w = topk_weights + static_cast<size_t>(tok) * top_k;

#pragma unroll 1
  for (int k_idx = 0; k_idx < top_k; ++k_idx) {
    float best_v = -INFINITY;
    int32_t best_id = -1;
#pragma unroll 1
    for (int i = static_cast<int>(threadIdx.x); i < num_experts; i += kRouterBlock) {
      bool used = false;
      if (use_smem) {
        used = ((s_used[i >> 5] >> (i & 31)) & 1U) != 0U;
      } else {
        for (int prev = 0; prev < k_idx; ++prev) {
          if (out_ids[prev] == i) {
            used = true;
            break;
          }
        }
      }
      if (!used) {
        const float v = use_smem ? s_logits[i] : vml2_ld_cg_f32(tok_logits + i);
        if (is_better_logit(v, i, best_v, best_id)) {
          best_v = v;
          best_id = i;
        }
      }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
      const float ov = __shfl_down_sync(0xFFFFFFFFU, best_v, offset);
      const int32_t oi = __shfl_down_sync(0xFFFFFFFFU, best_id, offset);
      if (is_better_logit(ov, oi, best_v, best_id)) {
        best_v = ov;
        best_id = oi;
      }
    }
    if (lane == 0) {
      s_warp_val[warp] = best_v;
      s_warp_id[warp] = best_id;
    }
    __syncthreads();

    if (warp == 0) {
      float wv = (lane < (kRouterBlock / 32)) ? s_warp_val[lane] : -INFINITY;
      int32_t wi = (lane < (kRouterBlock / 32)) ? s_warp_id[lane] : -1;
      for (int offset = 4; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFU, wv, offset);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFU, wi, offset);
        if (is_better_logit(ov, oi, wv, wi)) {
          wv = ov;
          wi = oi;
        }
      }
      if (lane == 0) {
        out_ids[k_idx] = wi;
        out_w[k_idx] = (wi >= 0) ? (expf(wv - max_v) * inv_sum) : 0.0f;
        if (use_smem && wi >= 0) {
          s_used[wi >> 5] |= (1U << (wi & 31));
        }
      }
    }
    __syncthreads();
  }

  // Reset barrier AFTER TopK finishes so subsequent step observes clean zero counter
  if (threadIdx.x == 0) {
    vml2_st_release_gpu_u32(arrival_counters + tok, 0U);
  }
}

template <bool USE_NC>
__global__ void __launch_bounds__(128, 4) vml2_w4a16_streaming_gemv_kernel(
    const half* __restrict__ a,       // [in_features]
    const uint32_t* __restrict__ wq,  // [out_features, in_features / 8] unsigned 4-bit zero=8
    const half* __restrict__ scales,  // [out_features, in_features / group_size]
    half* __restrict__ out,           // [out_features]
    int32_t out_features,
    int32_t in_features,
    int32_t group_size) {
  const int row = blockIdx.x;
  if (row >= out_features) return;

  const int packs = in_features >> 3;
  const uint32_t* w_row = wq + static_cast<size_t>(row) * packs;
  const int num_groups = in_features / group_size;
  const half* s_row = scales + static_cast<size_t>(row) * num_groups;

  float acc = 0.0f;
  const int vec_packs = packs >> 2;
  const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
  for (int vp = threadIdx.x; vp < vec_packs; vp += blockDim.x) {
    uint4 p4 = USE_NC ? vml2_ld128_nc(w_vec + vp) : w_vec[vp];
    const uint32_t words[4] = {p4.x, p4.y, p4.z, p4.w};
    const int k_base = vp * 32;
    const float sc = __half2float(s_row[k_base / group_size]);
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const uint32_t pk = words[wi];
      const int kb = k_base + wi * 8;
#pragma unroll
      for (int nib = 0; nib < 8; ++nib) {
        const int32_t q = static_cast<int32_t>((pk >> (nib * 4)) & 0xFU) - 8;
        acc += (static_cast<float>(q) * sc) * __half2float(a[kb + nib]);
      }
    }
  }
  for (int p = (vec_packs << 2) + threadIdx.x; p < packs; p += blockDim.x) {
    const uint32_t pk = w_row[p];
    const int kb = p * 8;
    const float sc = __half2float(s_row[kb / group_size]);
#pragma unroll
    for (int nib = 0; nib < 8; ++nib) {
      const int32_t q = static_cast<int32_t>((pk >> (nib * 4)) & 0xFU) - 8;
      acc += (static_cast<float>(q) * sc) * __half2float(a[kb + nib]);
    }
  }

  __shared__ float warp_sums[4];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFU, acc, offset);
  }
  if (lane == 0) warp_sums[warp] = acc;
  __syncthreads();
  if (warp == 0) {
    float tot = (lane < 4) ? warp_sums[lane] : 0.0f;
    for (int offset = 2; offset > 0; offset >>= 1) {
      tot += __shfl_down_sync(0xFFFFFFFFU, tot, offset);
    }
    if (lane == 0) {
      out[row] = __float2half(tot);
    }
  }
}

}  // namespace

int32_t last_arriver_gate_topk_launch(
    const half* d_hidden,
    const half* d_gate_weight,
    const float* d_gate_bias,
    float* d_logits,
    uint32_t* d_barriers,
    int32_t* d_topk_ids,
    float* d_topk_weights,
    int32_t batch_size,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    uintptr_t stream_handle) {
  if (batch_size <= 0 || num_experts <= 0 || top_k <= 0 || top_k > num_experts) return -22;
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  dim3 grid(static_cast<unsigned int>(num_experts), static_cast<unsigned int>(batch_size));
  vml2_last_arriver_gate_topk_kernel<<<grid, kRouterBlock, 0, stream>>>(
      d_hidden, d_gate_weight, d_gate_bias, d_logits, d_barriers,
      d_topk_ids, d_topk_weights, batch_size, hidden_dim, num_experts, top_k);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t w4a16_streaming_gemv_launch(
    const half* d_a,
    const uint32_t* d_wq,
    const half* d_scales,
    half* d_out,
    int32_t out_features,
    int32_t in_features,
    int32_t group_size,
    int32_t use_nc_cache,
    uintptr_t stream_handle) {
  if (out_features <= 0 || in_features <= 0 || (in_features % 32) != 0 ||
      group_size < 32 || (group_size % 32) != 0 || (in_features % group_size) != 0) {
    return -22;
  }
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (use_nc_cache) {
    vml2_w4a16_streaming_gemv_kernel<true><<<out_features, 128, 0, stream>>>(
        d_a, d_wq, d_scales, d_out, out_features, in_features, group_size);
  } else {
    vml2_w4a16_streaming_gemv_kernel<false><<<out_features, 128, 0, stream>>>(
        d_a, d_wq, d_scales, d_out, out_features, in_features, group_size);
  }
  return static_cast<int32_t>(cudaGetLastError());
}

}  // namespace vml2
