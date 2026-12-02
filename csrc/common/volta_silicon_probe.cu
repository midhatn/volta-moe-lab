#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#include "volta_sys_primitives.cuh"

using namespace nvcuda;

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t err = (call);                                                \
    if (err != cudaSuccess) {                                                \
      fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,       \
              cudaGetErrorString(err));                                      \
      return 1;                                                              \
    }                                                                        \
  } while (0)

__global__ void wmma_16x16x16_probe_kernel(
    const half* __restrict__ A,
    const half* __restrict__ B,
    float* __restrict__ C) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
  wmma::fill_fragment(c_frag, 0.0f);
  wmma::load_matrix_sync(a_frag, A, 16);
  wmma::load_matrix_sync(b_frag, B, 16);
  wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
  wmma::store_matrix_sync(C, c_frag, 16, wmma::mem_row_major);
}

__global__ void sys_p2p_signal_writer_kernel(
    int4* __restrict__ remote_payload,
    const int4* __restrict__ local_payload,
    size_t num_int4,
    uint32_t* __restrict__ remote_flag,
    uint32_t epoch) {
  volta_p2p_copy_vec4_block(remote_payload, local_payload, num_int4);
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    volta_st_release_sys_u32(remote_flag, epoch);
  }
}

__global__ void sys_p2p_signal_waiter_kernel(
    const uint32_t* __restrict__ local_flag,
    uint32_t epoch,
    uint32_t* __restrict__ ok_out) {
  if (threadIdx.x == 0) {
    bool ok = volta_spin_wait_ge_u32(local_flag, epoch, 50000000ULL);
    *ok_out = ok ? 1u : 0u;
  }
}

int main() {
  int dev_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&dev_count));
  printf("=== Volta Silicon (sm_70) Probe ===\n");
  printf("Detected CUDA devices: %d\n", dev_count);

  for (int i = 0; i < dev_count; ++i) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
    char pci_bus[32];
    CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus, sizeof(pci_bus), i));
    printf("GPU %d [%s]: %s | CC=%d.%d | SMs=%d | VRAM=%.2f GiB | BusWidth=%d-bit\n",
           i, pci_bus, prop.name, prop.major, prop.minor,
           prop.multiProcessorCount,
           static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
           prop.memoryBusWidth);

    CUDA_CHECK(cudaSetDevice(i));
    std::vector<half> hA(256), hB(256);
    std::vector<float> hC(256, 0.0f), refC(256, 0.0f);
    for (int idx = 0; idx < 256; ++idx) {
      hA[idx] = __float2half(0.05f * static_cast<float>((idx % 13) - 6));
      hB[idx] = __float2half(0.04f * static_cast<float>((idx % 11) - 5));
    }
    for (int r = 0; r < 16; ++r) {
      for (int c = 0; c < 16; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < 16; ++k) {
          acc += __half2float(hA[r * 16 + k]) * __half2float(hB[k * 16 + c]);
        }
        refC[r * 16 + c] = acc;
      }
    }

    half *dA = nullptr, *dB = nullptr;
    float* dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, 256 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dB, 256 * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&dC, 256 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), 256 * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), 256 * sizeof(half), cudaMemcpyHostToDevice));
    wmma_16x16x16_probe_kernel<<<1, 32>>>(dA, dB, dC);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hC.data(), dC, 256 * sizeof(float), cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (int idx = 0; idx < 256; ++idx) {
      float diff = fabsf(hC[idx] - refC[idx]);
      if (diff > max_err) max_err = diff;
    }
    printf("  GPU %d WMMA hmma.884 16x16x16 check: max_abs_err=%.6f (%s)\n",
           i, max_err, max_err < 1e-3f ? "PASS" : "FAIL");
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
  }

  if (dev_count >= 2) {
    printf("\nP2P & .sys Ordering Matrix:\n");
    for (int src = 0; src < dev_count; ++src) {
      for (int dst = 0; dst < dev_count; ++dst) {
        if (src == dst) continue;
        int can_access = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access, src, dst));
        int perf_rank = -1, atomic_sup = 0;
        if (can_access) {
          cudaDeviceGetP2PAttribute(&perf_rank, cudaDevP2PAttrPerformanceRank, src, dst);
          cudaDeviceGetP2PAttribute(&atomic_sup, cudaDevP2PAttrNativeAtomicSupported, src, dst);
        }
        printf("  %d -> %d: access=%d perf_rank=%d native_atomic=%d\n",
               src, dst, can_access, perf_rank, atomic_sup);
      }
    }

    int can01 = 0, can10 = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, 0, 1));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, 1, 0));
    if (can01 && can10) {
      CUDA_CHECK(cudaSetDevice(0));
      cudaDeviceEnablePeerAccess(1, 0);
      CUDA_CHECK(cudaSetDevice(1));
      cudaDeviceEnablePeerAccess(0, 0);

      const size_t n_int4 = 65536;  // 1 MiB test
      int4 *d_src0 = nullptr, *d_dst1 = nullptr;
      uint32_t *d_flag1 = nullptr, *d_ok1 = nullptr;
      CUDA_CHECK(cudaSetDevice(0));
      CUDA_CHECK(cudaMalloc(&d_src0, n_int4 * sizeof(int4)));
      CUDA_CHECK(cudaMemset(d_src0, 0x5A, n_int4 * sizeof(int4)));
      cudaStream_t s0;
      CUDA_CHECK(cudaStreamCreate(&s0));

      CUDA_CHECK(cudaSetDevice(1));
      CUDA_CHECK(cudaMalloc(&d_dst1, n_int4 * sizeof(int4)));
      CUDA_CHECK(cudaMemset(d_dst1, 0x00, n_int4 * sizeof(int4)));
      CUDA_CHECK(cudaMalloc(&d_flag1, sizeof(uint32_t)));
      CUDA_CHECK(cudaMemset(d_flag1, 0, sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(&d_ok1, sizeof(uint32_t)));
      CUDA_CHECK(cudaMemset(d_ok1, 0, sizeof(uint32_t)));
      cudaStream_t s1;
      CUDA_CHECK(cudaStreamCreate(&s1));

      sys_p2p_signal_waiter_kernel<<<1, 32, 0, s1>>>(d_flag1, 7u, d_ok1);
      CUDA_CHECK(cudaSetDevice(0));
      sys_p2p_signal_writer_kernel<<<1, 256, 0, s0>>>(d_dst1, d_src0, n_int4, d_flag1, 7u);
      CUDA_CHECK(cudaStreamSynchronize(s0));
      CUDA_CHECK(cudaSetDevice(1));
      CUDA_CHECK(cudaStreamSynchronize(s1));

      uint32_t h_ok = 0;
      uint8_t sample[16] = {0};
      CUDA_CHECK(cudaMemcpy(&h_ok, d_ok1, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(sample, d_dst1, sizeof(sample), cudaMemcpyDeviceToHost));
      bool bytes_ok = true;
      for (uint8_t b : sample) {
        if (b != 0x5A) bytes_ok = false;
      }
      printf("  Cross-GPU 0->1 .sys release/acquire + 1 MiB int4 P2P: flag_ok=%u data_ok=%s\n",
             h_ok, bytes_ok ? "PASS" : "FAIL");

      cudaStreamDestroy(s1);
      cudaFree(d_dst1);
      cudaFree(d_flag1);
      cudaFree(d_ok1);
      CUDA_CHECK(cudaSetDevice(0));
      cudaStreamDestroy(s0);
      cudaFree(d_src0);
    }
  }

  printf("=== Probe Complete ===\n");
  return 0;
}
