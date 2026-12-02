#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>

// Native Volta (sm_70) W4A16 -> FP16 WMMA (16x16x16) Grouped GEMM & SwiGLU
//
// Weight layout (row-major [N, K] packed along K):
//   w_q      : uint32_t [N, K / 8]  -- 8x 4-bit unsigned nibbles per uint32_t
//              nibble j (0..7) corresponds to k_base + j via (word >> (4 * j)) & 0xF
//   scales   : half     [N, K / group_size]
//   zeros    : half     [N, K / group_size]
//   Dequant  : w_fp16 = (__int2half_rn(nibble) - zero) * scale
//
// Computation: C[m, n] = sum_k A[m, k] * W_dequant[n, k]

namespace vml {

// Compute a single [32 x 32] output tile (m0..m0+31, n0..n0+31) using 4 warps (128 threads).
// sA and sB are shared memory scratchpads provided by caller:
//   sA[32 * 24] half, sB[32 * 24] half, sC[32 * 32] float (each warp writes 16x16 into sC).
__device__ __forceinline__ void w4a16_compute_tile_32x32_sm70(
    const half* __restrict__ A_base,
    int32_t M_rows,
    const uint32_t* __restrict__ W_q,
    const half* __restrict__ scales,
    const half* __restrict__ zeros,
    half* __restrict__ C_base,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t m0,
    int32_t n0,
    half* __restrict__ sA,
    half* __restrict__ sB,
    float* __restrict__ sC) {
  using namespace nvcuda;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;  // 0..3
  const int warp_m = warp_id >> 1;  // 0..1
  const int warp_n = warp_id & 1;   // 0..1

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
  wmma::fill_fragment(c_frag, 0.0f);

  const int num_k8 = K >> 3;
  const int num_groups = K / group_size;

  for (int k0 = 0; k0 < K; k0 += 16) {
    // Load [32, 16] A tile into sA[32][24] (32 * 16 = 512 elements -> 4 elements per thread)
    for (int idx = tid; idx < 512; idx += 128) {
      const int mr = idx >> 4;
      const int kc = idx & 15;
      const int mg = m0 + mr;
      const int kg = k0 + kc;
      half val = __float2half(0.0f);
      if (mg < M_rows && kg < K) {
        val = A_base[static_cast<size_t>(mg) * K + kg];
      }
      sA[mr * 24 + kc] = val;
    }

    // Load and dequantize [32, 16] W tile into sB[32][24]
    // Each N row over 16 K elements is 2 uint32_t words -> 32 * 2 = 64 words total!
    for (int w_idx = tid; w_idx < 64; w_idx += 128) {
      const int nr = w_idx >> 1;
      const int word_in_tile = w_idx & 1;  // 0 for k0..k0+7, 1 for k0+8..k0+15
      const int ng = n0 + nr;
      const int k_base = k0 + (word_in_tile << 3);
      if (ng < N && k_base < K) {
        const uint32_t packed = W_q[static_cast<size_t>(ng) * num_k8 + (k_base >> 3)];
        const int grp = k_base / group_size;
        const size_t sg_idx = static_cast<size_t>(ng) * num_groups + grp;
        const half sc = scales[sg_idx];
        const half zp = zeros[sg_idx];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int q = static_cast<int>((packed >> (4 * j)) & 0xFu);
          const half dq = __hmul(__hsub(__int2half_rn(q), zp), sc);
          sB[nr * 24 + (word_in_tile << 3) + j] = dq;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sB[nr * 24 + (word_in_tile << 3) + j] = __float2half(0.0f);
        }
      }
    }

    __syncthreads();

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b_frag;
    wmma::load_matrix_sync(a_frag, sA + (warp_m * 16) * 24, 24);
    wmma::load_matrix_sync(b_frag, sB + (warp_n * 16) * 24, 24);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

    __syncthreads();
  }

  // Store each warp's 16x16 accumulator into sC[32][32], then bounds-checked store to C_base
  float* warp_sc = sC + (warp_m * 16) * 32 + (warp_n * 16);
  wmma::store_matrix_sync(warp_sc, c_frag, 32, wmma::mem_row_major);
  __syncthreads();

  for (int idx = tid; idx < 1024; idx += 128) {
    const int mr = idx >> 5;
    const int nc = idx & 31;
    const int mg = m0 + mr;
    const int ng = n0 + nc;
    if (mg < M_rows && ng < N) {
      C_base[static_cast<size_t>(mg) * N + ng] = __float2half(sC[mr * 32 + nc]);
    }
  }
  __syncthreads();
}

#ifdef VML_DEFINE_W4A16_GLOBALS

// Persistent grouped W4A16 -> FP16 kernel (reads token offsets/counts from GPU memory; zero host sync)
__global__ void volta_w4a16_grouped_gemm_fp16_kernel(
    const half* __restrict__ A,
    const uint32_t* __restrict__ W_q,
    const half* __restrict__ scales,
    const half* __restrict__ zeros,
    half* __restrict__ C,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ token_offsets,
    const int32_t* __restrict__ token_counts,
    int32_t num_active_slots,
    int32_t N,
    int32_t K,
    int32_t group_size) {
  __shared__ half sA[32 * 24];
  __shared__ half sB[32 * 24];
  __shared__ float sC[32 * 32];

  const int n_tiles = (N + 31) >> 5;
  const size_t w_stride = static_cast<size_t>(N) * (K >> 3);
  const size_t s_stride = static_cast<size_t>(N) * (K / group_size);

  for (int slot = 0; slot < num_active_slots; ++slot) {
    const int32_t M_s = token_counts[slot];
    if (M_s <= 0) continue;
    const int32_t exp_id = expert_ids[slot];
    if (exp_id < 0) continue;

    const int32_t tok_off = token_offsets[slot];
    const int m_tiles = (M_s + 31) >> 5;
    const int total_tiles = m_tiles * n_tiles;

    const half* A_slot = A + static_cast<size_t>(tok_off) * K;
    half* C_slot = C + static_cast<size_t>(tok_off) * N;
    const uint32_t* W_exp = W_q + static_cast<size_t>(exp_id) * w_stride;
    const half* sc_exp = scales + static_cast<size_t>(exp_id) * s_stride;
    const half* zp_exp = zeros + static_cast<size_t>(exp_id) * s_stride;

    for (int tile_idx = static_cast<int>(blockIdx.x); tile_idx < total_tiles; tile_idx += static_cast<int>(gridDim.x)) {
      const int tm = tile_idx / n_tiles;
      const int tn = tile_idx - tm * n_tiles;
      w4a16_compute_tile_32x32_sm70(
          A_slot, M_s, W_exp, sc_exp, zp_exp, C_slot,
          N, K, group_size, tm * 32, tn * 32,
          sA, sB, sC);
    }
  }
}

// Fused SwiGLU on [total_tokens, 2 * I] -> [total_tokens, I]
__global__ void volta_swiglu_fp16_kernel(
    const half* __restrict__ gate_up,
    half* __restrict__ out,
    int64_t total_tokens,
    int32_t I) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t total = total_tokens * I;
  if (idx >= total) return;

  const int64_t tok = idx / I;
  const int32_t col = static_cast<int32_t>(idx - tok * I);
  const float g = __half2float(gate_up[tok * (2LL * I) + col]);
  const float u = __half2float(gate_up[tok * (2LL * I) + I + col]);
  const float silu_g = g / (1.0f + expf(-g));
  out[idx] = __float2half(silu_g * u);
}

#endif  // VML_DEFINE_W4A16_GLOBALS

}  // namespace vml
