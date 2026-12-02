#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <vector>

#define VML_DEFINE_W4A16_GLOBALS
#include "w4a16_sm70_gemm.cuh"
#include "../common/volta_sys_primitives.cuh"

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,       \
              cudaGetErrorString(err));                                      \
      return 1;                                                              \
    }                                                                        \
  } while (0)

__global__ void p2p_push_w4_expert_kernel(
    int4* __restrict__ dst_wq,
    const int4* __restrict__ src_wq,
    size_t n_int4) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < n_int4; i += stride) {
    dst_wq[i] = src_wq[i];
  }
}

int main() {
  int dev_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&dev_count));
  if (dev_count < 1) {
    printf("No CUDA devices found.\n");
    return 1;
  }

  // DeepSeek-V4-Flash / fine-grained SwiGLU expert dims: H=4096, I=2048 -> W_l1 N=4096, K=4096; W_l2 N=4096, K=2048
  // Single expert W4A16 weight payload across 3 matrices (gate+up+down) = 3 * 4096 * 2048 * 0.5 B ~ 12.6 MB + scales ~ 13.0 MB
  const int K = 4096;
  const int N = 4096;
  const int group_size = 128;
  const size_t wq_bytes = static_cast<size_t>(N) * (K / 8) * sizeof(uint32_t);  // 8 MiB per 4096x4096 mat
  const size_t expert_wire_bytes = 13ULL * 1024ULL * 1024ULL;  // ~13 MB W4A16 SwiGLU expert
  const size_t wire_int4 = expert_wire_bytes / sizeof(int4);

  CUDA_CHECK(cudaSetDevice(0));
  uint32_t* d_wq = nullptr;
  half *d_sc = nullptr, *d_zp = nullptr;
  int32_t *d_eids = nullptr, *d_off = nullptr, *d_cnt = nullptr;
  CUDA_CHECK(cudaMalloc(&d_wq, wq_bytes));
  CUDA_CHECK(cudaMalloc(&d_sc, static_cast<size_t>(N) * (K / group_size) * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_zp, static_cast<size_t>(N) * (K / group_size) * sizeof(half)));
  CUDA_CHECK(cudaMalloc(&d_eids, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_off, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_cnt, sizeof(int32_t)));

  CUDA_CHECK(cudaMemset(d_wq, 0x33, wq_bytes));
  CUDA_CHECK(cudaMemset(d_sc, 0x00, static_cast<size_t>(N) * (K / group_size) * sizeof(half)));
  CUDA_CHECK(cudaMemset(d_zp, 0x00, static_cast<size_t>(N) * (K / group_size) * sizeof(half)));
  int32_t zero = 0;
  CUDA_CHECK(cudaMemcpy(d_eids, &zero, sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_off, &zero, sizeof(int32_t), cudaMemcpyHostToDevice));

  int4 *d_wire_src0 = nullptr, *d_wire_dst = nullptr;
  CUDA_CHECK(cudaMalloc(&d_wire_src0, expert_wire_bytes));
  CUDA_CHECK(cudaMemset(d_wire_src0, 0x11, expert_wire_bytes));

  bool p2p_ready = false;
  if (dev_count >= 2) {
    int can01 = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    if (can01) {
      cudaDeviceEnablePeerAccess(1, 0);
      CUDA_CHECK(cudaSetDevice(1));
      cudaDeviceEnablePeerAccess(0, 0);
      CUDA_CHECK(cudaMalloc(&d_wire_dst, expert_wire_bytes));
      CUDA_CHECK(cudaSetDevice(0));
      p2p_ready = true;
    }
  }
  if (!p2p_ready) {
    CUDA_CHECK(cudaMalloc(&d_wire_dst, expert_wire_bytes));
  }

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  // Measure 13 MB expert wire transfer time
  p2p_push_w4_expert_kernel<<<32, 256>>>(d_wire_dst, d_wire_src0, wire_int4);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaEventRecord(ev0));
  for (int it = 0; it < 20; ++it) {
    p2p_push_w4_expert_kernel<<<32, 256>>>(d_wire_dst, d_wire_src0, wire_int4);
  }
  CUDA_CHECK(cudaEventRecord(ev1));
  CUDA_CHECK(cudaEventSynchronize(ev1));
  float wire_ms_total = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&wire_ms_total, ev0, ev1));
  float wire_us = (wire_ms_total / 20.0f) * 1000.0f;

  printf("=== Idea 1: Volta W4A16 Wire-vs-Compute Roofline Bench ===\n");
  printf("Expert wire copy (13.0 MiB, mode=%s): %.1f us (%.1f GB/s)\n",
         p2p_ready ? "P2P GPU0->GPU1" : "D2D Local",
         wire_us,
         (13.0 / 1024.0) / (wire_us / 1e6));

  const int token_grid[] = {32, 256, 1024, 4096, 8192};
  for (int T : token_grid) {
    half *d_A = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, static_cast<size_t>(T) * K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C, static_cast<size_t>(T) * N * sizeof(half)));
    CUDA_CHECK(cudaMemset(d_A, 0x00, static_cast<size_t>(T) * K * sizeof(half)));
    CUDA_CHECK(cudaMemcpy(d_cnt, &T, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Warmup
    vml::volta_w4a16_grouped_gemm_fp16_kernel<<<160, 128>>>(
        d_A, d_wq, d_sc, d_zp, d_C, d_eids, d_off, d_cnt, 1, N, K, group_size);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < 10; ++it) {
      vml::volta_w4a16_grouped_gemm_fp16_kernel<<<160, 128>>>(
          d_A, d_wq, d_sc, d_zp, d_C, d_eids, d_off, d_cnt, 1, N, K, group_size);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float gemm_ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gemm_ms_total, ev0, ev1));
    float gemm_us = (gemm_ms_total / 10.0f) * 1000.0f;
    // Scale 1x [4096, 4096] GEMM by 1.5x to approximate full SwiGLU (gate+up+down for H=4096, I=2048)
    float est_expert_us = gemm_us * 1.5f;
    printf("  Tokens=%4d | 1x[4096x4096] W4A16=%.1f us | Est SwiGLU=%.1f us | Overlap ratio (compute/wire)=%.2fx\n",
           T, gemm_us, est_expert_us, est_expert_us / wire_us);
    cudaFree(d_A);
    cudaFree(d_C);
  }

  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  if (p2p_ready) {
    CUDA_CHECK(cudaSetDevice(1));
    cudaFree(d_wire_dst);
    CUDA_CHECK(cudaSetDevice(0));
  } else {
    cudaFree(d_wire_dst);
  }
  cudaFree(d_wire_src0);
  cudaFree(d_wq);
  cudaFree(d_sc);
  cudaFree(d_zp);
  cudaFree(d_eids);
  cudaFree(d_off);
  cudaFree(d_cnt);
  return 0;
}
