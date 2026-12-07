#include "../common/volta_phase2_launchers.h"

#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <atomic>
#include <mutex>

namespace vml2 {

struct Gkv1GpuWorkspace {
  int32_t max_raw_bytes;
  int32_t num_lanes;
  int32_t max_words_per_lane;
  // Persistent 3-buffer GPU workspace (zero cudaMalloc/cudaFree on hot path):
  // buf_a: per-lane temporary u16 word ring [num_lanes * max_words_per_lane]
  // buf_b: metadata/tables (hist[256], freq[256], start[256], slot2sym[4096], lane_states[L], lane_wcounts[L], lane_woffs[L])
  // buf_c: scalar host-pinned return staging (pkt_len, raw_len, crc32)
  uint16_t* d_lane_words;
  uint32_t* d_hist;
  uint16_t* d_freq;
  uint16_t* d_start;
  uint8_t* d_slot2sym;
  uint32_t* d_lane_states;
  uint32_t* d_lane_wcounts;
  uint32_t* d_lane_woffs;
  uint32_t* d_crc_scalar;
  int32_t* d_len_scalar;
};

namespace {

constexpr uint32_t kRansScaleBits = 12U;
constexpr uint32_t kRansScale = 1U << kRansScaleBits;  // 4096
constexpr uint32_t kRansL = 1U << 16;                 // 65536

__device__ __forceinline__ void write_u16_le(uint8_t* dst, uint16_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFFU);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
}

__device__ __forceinline__ void write_u32_le(uint8_t* dst, uint32_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xFFU);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
  dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFU);
  dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFU);
}

__device__ __forceinline__ uint16_t read_u16_le(const uint8_t* src) {
  return static_cast<uint16_t>(src[0]) | (static_cast<uint16_t>(src[1]) << 8);
}

__device__ __forceinline__ uint32_t read_u32_le(const uint8_t* src) {
  return static_cast<uint32_t>(src[0]) |
         (static_cast<uint32_t>(src[1]) << 8) |
         (static_cast<uint32_t>(src[2]) << 16) |
         (static_cast<uint32_t>(src[3]) << 24);
}

constexpr int kMaxCudaDevices = 64;
__constant__ uint32_t c_crc32_lut[256];
__constant__ uint32_t c_crc32_zero_pow2[24][32];
static std::atomic<bool> g_crc_lut_ready[kMaxCudaDevices];
static std::mutex g_crc_lut_mutex;

static uint32_t gf2_mat_times_host(const uint32_t mat[32], uint32_t vec) {
  uint32_t sum = 0U;
  int idx = 0;
  while (vec) {
    if (vec & 1U) sum ^= mat[idx];
    vec >>= 1;
    ++idx;
  }
  return sum;
}

static void gf2_mat_square_host(uint32_t dst[32], const uint32_t src[32]) {
  for (int n = 0; n < 32; ++n) {
    dst[n] = gf2_mat_times_host(src, src[n]);
  }
}

cudaError_t ensure_crc32_lut() {
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  if (dev < 0) return cudaErrorInvalidDevice;
  if (dev < kMaxCudaDevices && g_crc_lut_ready[dev].load(std::memory_order_acquire)) {
    return cudaSuccess;
  }

  std::lock_guard<std::mutex> lock(g_crc_lut_mutex);
  if (dev < kMaxCudaDevices && g_crc_lut_ready[dev].load(std::memory_order_relaxed)) {
    return cudaSuccess;
  }

  static bool h_tables_ready = false;
  static uint32_t h_lut[256];
  static uint32_t h_pow2[24][32];
  if (!h_tables_ready) {
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int b = 0; b < 8; ++b) {
        c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
      }
      h_lut[i] = c;
    }
    // Precompute GF(2) zero-byte shift matrices for 2^k bytes (k = 0..23, up to 8 MiB chunks)
    // so GPU threads run exact IEEE 802.3 crc32_combine with zero local arrays / zero stack spills.
    uint32_t odd[32], even[32];
    odd[0] = 0xEDB88320U;
    for (int n = 1; n < 32; ++n) odd[n] = 1U << (n - 1);
    gf2_mat_square_host(even, odd);       // 2 zero bits
    gf2_mat_square_host(odd, even);       // 4 zero bits
    gf2_mat_square_host(h_pow2[0], odd);  // 8 zero bits = 1 zero byte
    for (int k = 1; k < 24; ++k) {
      gf2_mat_square_host(h_pow2[k], h_pow2[k - 1]);
    }
    h_tables_ready = true;
  }

  err = cudaMemcpyToSymbol(c_crc32_lut, h_lut, sizeof(h_lut));
  if (err != cudaSuccess) return err;
  err = cudaMemcpyToSymbol(c_crc32_zero_pow2, h_pow2, sizeof(h_pow2));
  if (err != cudaSuccess) return err;
  // Ensure constant-memory uploads on stream 0 are visible to non-blocking streams
  // before publishing the per-device ready flag.
  err = cudaStreamSynchronize(nullptr);
  if (err != cudaSuccess) return err;

  if (dev < kMaxCudaDevices) {
    g_crc_lut_ready[dev].store(true, std::memory_order_release);
  }
  return cudaSuccess;
}

__device__ __forceinline__ uint32_t gf2_mat_vec_dev(int pow2_k, uint32_t vec) {
  uint32_t sum = 0U;
  int idx = 0;
  while (vec != 0U) {
    if (vec & 1U) sum ^= c_crc32_zero_pow2[pow2_k][idx];
    vec >>= 1;
    ++idx;
  }
  return sum;
}

__device__ __forceinline__ uint32_t crc32_combine_dev(uint32_t crc1, uint32_t crc2, uint32_t len2) {
  if (len2 == 0U) return crc1;
  uint32_t c = crc1;
  uint32_t rem = len2;
  int k = 0;
  while (rem != 0U && k < 24) {
    if (rem & 1U) c = gf2_mat_vec_dev(k, c);
    rem >>= 1;
    ++k;
  }
  return c ^ crc2;
}

__global__ void vml2_crc32_lut_kernel(
    const uint8_t* __restrict__ data,
    int32_t num_bytes,
    uint32_t* __restrict__ crc_out) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    uint32_t crc = 0xFFFFFFFFU;
    for (int32_t i = 0; i < num_bytes; ++i) {
      crc = c_crc32_lut[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8);
    }
    *crc_out = crc ^ 0xFFFFFFFFU;
  }
}

__global__ void vml2_pivot_delta_encode_planes_kernel(
    const uint16_t* __restrict__ in_u16,
    const uint16_t* __restrict__ pivots,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    uint8_t* __restrict__ planes_out) {
  int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  int32_t total = num_rows * num_cols;
  if (idx >= total) return;
  int32_t col = idx % num_cols;
  uint16_t diff = static_cast<uint16_t>(in_u16[idx] - pivots[col % num_pivots]);
  // Plane-transposed: [hi_bytes (total), lo_bytes (total)] matching Python pivot_delta_encode_u16
  planes_out[idx] = static_cast<uint8_t>((diff >> 8) & 0xFFU);
  planes_out[total + idx] = static_cast<uint8_t>(diff & 0xFFU);
}

__global__ void vml2_pivot_delta_decode_planes_kernel(
    const uint8_t* __restrict__ planes_in,
    const uint16_t* __restrict__ pivots,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    uint16_t* __restrict__ out_u16) {
  int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  int32_t total = num_rows * num_cols;
  if (idx >= total) return;
  int32_t col = idx % num_cols;
  uint16_t hi = static_cast<uint16_t>(planes_in[idx]);
  uint16_t lo = static_cast<uint16_t>(planes_in[total + idx]);
  uint16_t raw = static_cast<uint16_t>((hi << 8) | lo);
  out_u16[idx] = static_cast<uint16_t>(raw + pivots[col % num_pivots]);
}

__global__ void vml2_hist256_kernel(
    const uint8_t* __restrict__ d_in,
    int32_t num_bytes,
    uint32_t* __restrict__ d_hist) {
  __shared__ uint32_t s_hist[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    s_hist[i] = 0U;
  }
  __syncthreads();

  int32_t stride = gridDim.x * blockDim.x;
  for (int32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < num_bytes; i += stride) {
    atomicAdd(&s_hist[d_in[i]], 1U);
  }
  __syncthreads();

  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    uint32_t v = s_hist[i];
    if (v > 0U) atomicAdd(&d_hist[i], v);
  }
}

__global__ void vml2_normalize_freq12_kernel(
    const uint32_t* __restrict__ d_hist,
    int32_t num_bytes,
    uint16_t* __restrict__ d_freq,
    uint16_t* __restrict__ d_start,
    uint8_t* __restrict__ d_slot2sym) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;

  __shared__ uint16_t freq[256];
  if (num_bytes <= 0) {
    for (int s = 0; s < 256; ++s) freq[s] = (s == 0) ? static_cast<uint16_t>(kRansScale) : 0U;
  } else {
    int assigned = 0;
    int max_sym = 0;
    uint32_t max_cnt = 0U;
    for (int s = 0; s < 256; ++s) {
      uint32_t c = d_hist[s];
      if (c == 0U) {
        freq[s] = 0U;
        continue;
      }
      uint32_t f = static_cast<uint32_t>((static_cast<uint64_t>(c) * kRansScale) /
                                         static_cast<uint64_t>(num_bytes));
      if (f == 0U) f = 1U;
      freq[s] = static_cast<uint16_t>(f);
      assigned += static_cast<int>(f);
      if (c > max_cnt) {
        max_cnt = c;
        max_sym = s;
      }
    }
    while (assigned < static_cast<int>(kRansScale)) {
      freq[max_sym] += 1U;
      ++assigned;
    }
    while (assigned > static_cast<int>(kRansScale)) {
      int donor = -1;
      for (int s = 0; s < 256; ++s) {
        if (freq[s] > 1U && (donor < 0 || freq[s] > freq[donor])) {
          donor = s;
        }
      }
      if (donor < 0) break;
      freq[donor] -= 1U;
      --assigned;
    }
  }

  uint16_t cur = 0U;
  for (int s = 0; s < 256; ++s) {
    d_freq[s] = freq[s];
    d_start[s] = cur;
    for (uint16_t k = 0; k < freq[s]; ++k) {
      d_slot2sym[cur + k] = static_cast<uint8_t>(s);
    }
    cur = static_cast<uint16_t>(cur + freq[s]);
  }
}

__global__ void vml2_rans32_encode_lanes_kernel(
    const uint8_t* __restrict__ d_in,
    int32_t num_bytes,
    int32_t num_lanes,
    int32_t max_words_per_lane,
    const uint16_t* __restrict__ d_freq,
    const uint16_t* __restrict__ d_start,
    uint16_t* __restrict__ d_lane_words,
    uint32_t* __restrict__ d_lane_states,
    uint32_t* __restrict__ d_lane_wcounts) {
  __shared__ uint16_t s_freq[256];
  __shared__ uint16_t s_start[256];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    s_freq[i] = d_freq[i];
    s_start[i] = d_start[i];
  }
  __syncthreads();

  int lane = threadIdx.x;
  if (lane >= num_lanes) return;

  int count = (lane < num_bytes) ? ((num_bytes - lane + num_lanes - 1) / num_lanes) : 0;
  uint16_t* my_words = d_lane_words + static_cast<size_t>(lane) * max_words_per_lane;

  uint32_t x = kRansL;
  uint32_t wcount = 0U;
  for (int k = count - 1; k >= 0; --k) {
    const uint8_t sym = d_in[lane + k * num_lanes];
    const uint32_t f = s_freq[sym];
    const uint32_t s = s_start[sym];
    const uint64_t x_max = (static_cast<uint64_t>(kRansL >> kRansScaleBits) << 16) * f;
    while (static_cast<uint64_t>(x) >= x_max) {
      if (wcount < static_cast<uint32_t>(max_words_per_lane)) {
        my_words[wcount] = static_cast<uint16_t>(x & 0xFFFFU);
      }
      ++wcount;
      x >>= 16;
    }
    x = ((x / f) << kRansScaleBits) + (x % f) + s;
  }
  d_lane_states[lane] = x;
  d_lane_wcounts[lane] = wcount;
}

__global__ void vml2_rans32_pack_packet_kernel(
    int32_t num_bytes,
    int32_t num_lanes,
    int32_t max_words_per_lane,
    const uint16_t* __restrict__ d_freq,
    const uint32_t* __restrict__ d_lane_states,
    const uint32_t* __restrict__ d_lane_wcounts,
    const uint16_t* __restrict__ d_lane_words,
    uint32_t* __restrict__ d_lane_woffs,
    uint8_t* __restrict__ d_pkt_out,
    int32_t pkt_capacity,
    int32_t* __restrict__ d_pkt_len_out) {
  int tid = threadIdx.x;
  const int32_t header_bytes = 6 + 512 + 8 * num_lanes;

  if (tid == 0) {
    uint32_t off = 0U;
    for (int l = 0; l < num_lanes; ++l) {
      d_lane_woffs[l] = off;
      off += d_lane_wcounts[l];
    }
    int32_t total_bytes = header_bytes + static_cast<int32_t>(off * 2U);
    *d_pkt_len_out = total_bytes;
    if (total_bytes <= pkt_capacity) {
      write_u32_le(d_pkt_out + 0, static_cast<uint32_t>(num_bytes));
      write_u16_le(d_pkt_out + 4, static_cast<uint16_t>(num_lanes));
    }
  }
  __syncthreads();

  if (*d_pkt_len_out > pkt_capacity) return;

  for (int s = tid; s < 256; s += blockDim.x) {
    write_u16_le(d_pkt_out + 6 + s * 2, d_freq[s]);
  }
  if (tid < num_lanes) {
    write_u32_le(d_pkt_out + 518 + tid * 4, d_lane_states[tid]);
    write_u32_le(d_pkt_out + 518 + 4 * num_lanes + tid * 4, d_lane_wcounts[tid]);
    const uint32_t cnt = d_lane_wcounts[tid];
    const uint32_t woff = d_lane_woffs[tid];
    const uint16_t* src = d_lane_words + static_cast<size_t>(tid) * max_words_per_lane;
    uint8_t* dst = d_pkt_out + header_bytes + static_cast<size_t>(woff) * 2;
    for (uint32_t j = 0; j < cnt; ++j) {
      write_u16_le(dst + j * 2, src[j]);
    }
  }
}

__global__ void vml2_rans32_parse_header_kernel(
    const uint8_t* __restrict__ d_pkt_in,
    int32_t expected_lanes,
    uint16_t* __restrict__ d_freq,
    uint16_t* __restrict__ d_start,
    uint8_t* __restrict__ d_slot2sym,
    uint32_t* __restrict__ d_lane_states,
    uint32_t* __restrict__ d_lane_wcounts,
    uint32_t* __restrict__ d_lane_woffs,
    int32_t* __restrict__ d_raw_len_out) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;

  const uint32_t raw_n = read_u32_le(d_pkt_in + 0);
  const uint16_t num_lanes = read_u16_le(d_pkt_in + 4);
  if (static_cast<int32_t>(num_lanes) != expected_lanes) {
    *d_raw_len_out = -1;
    return;
  }
  *d_raw_len_out = static_cast<int32_t>(raw_n);

  uint16_t cur = 0U;
  for (int s = 0; s < 256; ++s) {
    uint16_t f = read_u16_le(d_pkt_in + 6 + s * 2);
    d_freq[s] = f;
    d_start[s] = cur;
    for (uint16_t k = 0; k < f; ++k) {
      d_slot2sym[cur + k] = static_cast<uint8_t>(s);
    }
    cur = static_cast<uint16_t>(cur + f);
  }
  uint32_t woff = 0U;
  for (int l = 0; l < expected_lanes; ++l) {
    d_lane_states[l] = read_u32_le(d_pkt_in + 518 + l * 4);
    uint32_t wc = read_u32_le(d_pkt_in + 518 + 4 * expected_lanes + l * 4);
    d_lane_wcounts[l] = wc;
    d_lane_woffs[l] = woff;
    woff += wc;
  }
}

__global__ void vml2_rans32_decode_lanes_kernel(
    const uint8_t* __restrict__ d_pkt_in,
    int32_t num_lanes,
    int32_t raw_capacity,
    const int32_t* __restrict__ d_raw_len,
    const uint16_t* __restrict__ d_freq,
    const uint16_t* __restrict__ d_start,
    const uint8_t* __restrict__ d_slot2sym,
    const uint32_t* __restrict__ d_lane_states,
    const uint32_t* __restrict__ d_lane_wcounts,
    const uint32_t* __restrict__ d_lane_woffs,
    uint8_t* __restrict__ d_raw_out) {
  __shared__ uint16_t s_freq[256];
  __shared__ uint16_t s_start[256];
  __shared__ uint8_t s_slot2sym[4096];

  for (int i = threadIdx.x; i < 256; i += blockDim.x) {
    s_freq[i] = d_freq[i];
    s_start[i] = d_start[i];
  }
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
    s_slot2sym[i] = d_slot2sym[i];
  }
  __syncthreads();

  const int32_t raw_n = *d_raw_len;
  if (raw_n < 0 || raw_n > raw_capacity) return;

  int lane = threadIdx.x;
  if (lane >= num_lanes) return;

  const int32_t header_bytes = 6 + 512 + 8 * num_lanes;
  const uint8_t* lane_base =
      d_pkt_in + header_bytes + static_cast<size_t>(d_lane_woffs[lane]) * 2;
  int32_t wpos = static_cast<int32_t>(d_lane_wcounts[lane]) - 1;
  uint32_t x = d_lane_states[lane];
  const int32_t slice_len =
      (lane < raw_n) ? ((raw_n - lane + num_lanes - 1) / num_lanes) : 0;

  for (int32_t k = 0; k < slice_len; ++k) {
    const uint32_t slot = x & (kRansScale - 1U);
    const uint8_t sym = s_slot2sym[slot];
    const uint32_t f = s_freq[sym];
    const uint32_t s = s_start[sym];
    d_raw_out[lane + k * num_lanes] = sym;
    x = f * (x >> kRansScaleBits) + (slot - s);
    while (x < kRansL && wpos >= 0) {
      uint16_t w = read_u16_le(lane_base + static_cast<size_t>(wpos) * 2);
      x = (x << 16) | static_cast<uint32_t>(w);
      --wpos;
    }
  }
}

}  // namespace

int32_t gkv1_pivot_delta_encode_launch(
    const uint16_t* d_in,
    const uint16_t* d_pivots,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    uint8_t* d_planes_out,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  int32_t total = num_rows * num_cols;
  if (total <= 0) return 0;
  const int threads = 256;
  const int blocks = (total + threads - 1) / threads;
  vml2_pivot_delta_encode_planes_kernel<<<blocks, threads, 0, stream>>>(
      d_in, d_pivots, num_rows, num_cols, num_pivots, d_planes_out);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t gkv1_pivot_delta_decode_launch(
    const uint8_t* d_planes_in,
    const uint16_t* d_pivots,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    uint16_t* d_out,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  int32_t total = num_rows * num_cols;
  if (total <= 0) return 0;
  const int threads = 256;
  const int blocks = (total + threads - 1) / threads;
  vml2_pivot_delta_decode_planes_kernel<<<blocks, threads, 0, stream>>>(
      d_planes_in, d_pivots, num_rows, num_cols, num_pivots, d_out);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t gkv1_ws_create_launch(
    int32_t max_raw_bytes,
    int32_t num_lanes,
    Gkv1GpuWorkspace** out_ws) {
  if (!out_ws || max_raw_bytes <= 0 || num_lanes <= 0 || num_lanes > 128) return -22;
  cudaError_t lut_err = ensure_crc32_lut();
  if (lut_err != cudaSuccess) return static_cast<int32_t>(lut_err);
  Gkv1GpuWorkspace* ws = new Gkv1GpuWorkspace{};
  ws->max_raw_bytes = max_raw_bytes;
  ws->num_lanes = num_lanes;
  ws->max_words_per_lane = ((max_raw_bytes + num_lanes - 1) / num_lanes) + 32;

  cudaError_t ce = cudaSuccess;
  ce = cudaMalloc(&ws->d_lane_words, static_cast<size_t>(num_lanes) * ws->max_words_per_lane * sizeof(uint16_t));
  if (ce == cudaSuccess) ce = cudaMalloc(&ws->d_hist, 256 * sizeof(uint32_t));
  if (ce == cudaSuccess) ce = cudaMalloc(&ws->d_freq, 256 * sizeof(uint16_t));
  if (ce == cudaSuccess) ce = cudaMalloc(&ws->d_start, 256 * sizeof(uint16_t));
  if (ce == cudaSuccess) ce = cudaMalloc(&ws->d_slot2sym, 4096 * sizeof(uint8_t));
  if (ce == cudaSuccess) ce = cudaMalloc(&ws->d_lane_states, num_lanes * sizeof(uint32_t));
  if (ce == cudaSuccess) ce = cudaMalloc(&ws->d_lane_wcounts, num_lanes * sizeof(uint32_t));
  if (ce == cudaSuccess) ce = cudaMalloc(&ws->d_lane_woffs, num_lanes * sizeof(uint32_t));
  if (ce == cudaSuccess) ce = cudaMalloc(&ws->d_crc_scalar, sizeof(uint32_t));
  if (ce == cudaSuccess) ce = cudaMalloc(&ws->d_len_scalar, sizeof(int32_t));
  if (ce != cudaSuccess) {
    gkv1_ws_destroy_launch(ws);
    return static_cast<int32_t>(ce);
  }
  *out_ws = ws;
  return 0;
}

int32_t gkv1_ws_destroy_launch(Gkv1GpuWorkspace* ws) {
  if (!ws) return 0;
  if (ws->d_lane_words) cudaFree(ws->d_lane_words);
  if (ws->d_hist) cudaFree(ws->d_hist);
  if (ws->d_freq) cudaFree(ws->d_freq);
  if (ws->d_start) cudaFree(ws->d_start);
  if (ws->d_slot2sym) cudaFree(ws->d_slot2sym);
  if (ws->d_lane_states) cudaFree(ws->d_lane_states);
  if (ws->d_lane_wcounts) cudaFree(ws->d_lane_wcounts);
  if (ws->d_lane_woffs) cudaFree(ws->d_lane_woffs);
  if (ws->d_crc_scalar) cudaFree(ws->d_crc_scalar);
  if (ws->d_len_scalar) cudaFree(ws->d_len_scalar);
  delete ws;
  return 0;
}

int32_t gkv1_encode_gpu_launch(
    Gkv1GpuWorkspace* ws,
    const uint8_t* d_in,
    int32_t num_bytes,
    uint8_t* d_pkt_out,
    int32_t pkt_capacity,
    int32_t* h_pkt_len_out,
    uint32_t* h_crc_in_out,
    uintptr_t stream_handle) {
  if (!ws || num_bytes < 0 || num_bytes > ws->max_raw_bytes) return -22;
  cudaError_t lut_err = ensure_crc32_lut();
  if (lut_err != cudaSuccess) return static_cast<int32_t>(lut_err);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);

  cudaMemsetAsync(ws->d_hist, 0, 256 * sizeof(uint32_t), stream);
  if (num_bytes > 0) {
    int blocks = std::min(128, (num_bytes + 255) / 256);
    vml2_hist256_kernel<<<blocks, 256, 0, stream>>>(d_in, num_bytes, ws->d_hist);
  }
  vml2_normalize_freq12_kernel<<<1, 1, 0, stream>>>(
      ws->d_hist, num_bytes, ws->d_freq, ws->d_start, ws->d_slot2sym);
  vml2_rans32_encode_lanes_kernel<<<1, ws->num_lanes, 0, stream>>>(
      d_in, num_bytes, ws->num_lanes, ws->max_words_per_lane,
      ws->d_freq, ws->d_start, ws->d_lane_words, ws->d_lane_states, ws->d_lane_wcounts);
  vml2_rans32_pack_packet_kernel<<<1, ws->num_lanes, 0, stream>>>(
      num_bytes, ws->num_lanes, ws->max_words_per_lane,
      ws->d_freq, ws->d_lane_states, ws->d_lane_wcounts, ws->d_lane_words,
      ws->d_lane_woffs, d_pkt_out, pkt_capacity, ws->d_len_scalar);
  vml2_crc32_lut_kernel<<<1, 1, 0, stream>>>(d_in, num_bytes, ws->d_crc_scalar);

  int32_t pkt_len = 0;
  uint32_t crc = 0U;
  cudaMemcpyAsync(&pkt_len, ws->d_len_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
  cudaMemcpyAsync(&crc, ws->d_crc_scalar, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);

  if (h_pkt_len_out) *h_pkt_len_out = pkt_len;
  if (h_crc_in_out) *h_crc_in_out = crc;
  if (pkt_len > pkt_capacity) return -28;  // ENOSPC: caller buffer too small
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t gkv1_decode_gpu_launch(
    Gkv1GpuWorkspace* ws,
    const uint8_t* d_pkt_in,
    int32_t pkt_len,
    uint8_t* d_raw_out,
    int32_t raw_capacity,
    int32_t* h_raw_len_out,
    uint32_t* h_crc_out,
    uintptr_t stream_handle) {
  if (!ws || pkt_len < (6 + 512 + 8 * ws->num_lanes)) return -22;
  cudaError_t lut_err = ensure_crc32_lut();
  if (lut_err != cudaSuccess) return static_cast<int32_t>(lut_err);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);

  vml2_rans32_parse_header_kernel<<<1, 1, 0, stream>>>(
      d_pkt_in, ws->num_lanes,
      ws->d_freq, ws->d_start, ws->d_slot2sym,
      ws->d_lane_states, ws->d_lane_wcounts, ws->d_lane_woffs, ws->d_len_scalar);
  vml2_rans32_decode_lanes_kernel<<<1, ws->num_lanes, 0, stream>>>(
      d_pkt_in, ws->num_lanes, raw_capacity, ws->d_len_scalar,
      ws->d_freq, ws->d_start, ws->d_slot2sym,
      ws->d_lane_states, ws->d_lane_wcounts, ws->d_lane_woffs, d_raw_out);

  int32_t raw_len = 0;
  cudaMemcpyAsync(&raw_len, ws->d_len_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  if (raw_len < 0 || raw_len > raw_capacity) {
    if (h_raw_len_out) *h_raw_len_out = raw_len;
    return -22;
  }

  vml2_crc32_lut_kernel<<<1, 1, 0, stream>>>(d_raw_out, raw_len, ws->d_crc_scalar);
  uint32_t crc = 0U;
  cudaMemcpyAsync(&crc, ws->d_crc_scalar, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);

  if (h_raw_len_out) *h_raw_len_out = raw_len;
  if (h_crc_out) *h_crc_out = crc;
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t gkv1_crc32_launch(
    const uint8_t* d_data,
    int32_t num_bytes,
    uint32_t* d_crc_out,
    uintptr_t stream_handle) {
  cudaError_t lut_err = ensure_crc32_lut();
  if (lut_err != cudaSuccess) return static_cast<int32_t>(lut_err);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  vml2_crc32_lut_kernel<<<1, 1, 0, stream>>>(d_data, num_bytes, d_crc_out);
  return static_cast<int32_t>(cudaGetLastError());
}

// ============================================================================
// 80-SM Multi-Page Batched GKV1 Codec (1 CTA = 128 threads per KV page)
// - Division-free Granlund-Montgomery rANS encode across 128 coalesced lanes
// - Parallel 8-step binary search s_slot2sym[4096] decode table
// - Parallel 128-thread GF(2) IEEE 802.3 CRC32 (exact zlib.crc32 parity)
// - Canonical GKV1 wire format (100% cross-decodable by Python CPU codec)
// ============================================================================

struct Gkv1BatchGpuWorkspace {
  int32_t max_pages;
  int32_t max_raw_bytes_per_page;
  int32_t num_lanes;
  int32_t max_words_per_lane;
  int32_t pkt_stride;
  uint8_t* d_planes_batch;
  uint16_t* d_lane_words_batch;
  uint8_t* d_pkt_scratch;
  int32_t* d_total_bytes;
  int32_t* d_crc_errors;
};

namespace {

constexpr int32_t kBatchCtaThreads = 128;

__global__ void vml2_gkv1_batch_encode_fused_kernel(
    const uint16_t* __restrict__ d_kv_u16,
    int32_t num_pages,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    int32_t num_lanes,
    int32_t max_words_per_lane,
    int32_t pkt_stride,
    uint8_t* __restrict__ d_planes_batch,
    uint16_t* __restrict__ d_lane_words_batch,
    uint8_t* __restrict__ d_pkt_scratch,
    uint16_t* __restrict__ d_pivots_out,
    int32_t* __restrict__ d_pkt_lens_out,
    uint32_t* __restrict__ d_crcs_out) {
  const int32_t page = blockIdx.x;
  if (page >= num_pages) return;
  const int32_t tid = threadIdx.x;

  const int32_t page_u16 = num_rows * num_cols;
  const int32_t raw_bytes = page_u16 * 2;

  const uint16_t* kv_page = d_kv_u16 + static_cast<size_t>(page) * page_u16;
  uint8_t* planes_page = d_planes_batch + static_cast<size_t>(page) * raw_bytes;
  uint16_t* words_page =
      d_lane_words_batch + static_cast<size_t>(page) * num_lanes * max_words_per_lane;
  uint8_t* pkt_page = d_pkt_scratch + static_cast<size_t>(page) * pkt_stride;

  __shared__ uint16_t s_pivots[64];
  __shared__ uint32_t s_hist[256];
  __shared__ uint16_t s_freq[256];
  __shared__ uint16_t s_start[256];
  __shared__ uint32_t s_rcp_m[256];
  __shared__ uint8_t s_rcp_l[256];
  __shared__ uint32_t s_lane_states[128];
  __shared__ uint32_t s_lane_wcounts[128];
  __shared__ uint32_t s_lane_woffs[128];
  __shared__ uint32_t s_crc[128];
  __shared__ uint32_t s_clen[128];
  __shared__ int32_t s_total_pkt;

  // 1. Load row-0 pivots into shared memory & persist to d_pivots_out
  if (tid < num_pivots) {
    uint16_t pv = (page_u16 > 0) ? kv_page[tid] : 0U;
    s_pivots[tid] = pv;
    d_pivots_out[static_cast<size_t>(page) * num_pivots + tid] = pv;
  }
  for (int s = tid; s < 256; s += kBatchCtaThreads) {
    s_hist[s] = 0U;
  }
  __syncthreads();

  // 2. Coalesced plane-transposed pivot-delta + shared-memory 256-bin histogram
  for (int32_t idx = tid; idx < page_u16; idx += kBatchCtaThreads) {
    int32_t col = idx % num_cols;
    uint16_t diff = static_cast<uint16_t>(kv_page[idx] - s_pivots[col % num_pivots]);
    uint8_t hi = static_cast<uint8_t>((diff >> 8) & 0xFFU);
    uint8_t lo = static_cast<uint8_t>(diff & 0xFFU);
    planes_page[idx] = hi;
    planes_page[page_u16 + idx] = lo;
    atomicAdd(&s_hist[hi], 1U);
    atomicAdd(&s_hist[lo], 1U);
  }
  __syncthreads();

  // 3. Fast 12-bit frequency normalization (sum == 4096, freq[s] >= 1 for present symbols)
  for (int s = tid; s < 256; s += kBatchCtaThreads) {
    uint32_t c = s_hist[s];
    uint16_t f = 0U;
    if (c > 0U && raw_bytes > 0) {
      uint32_t scaled = static_cast<uint32_t>((static_cast<uint64_t>(c) * kRansScale) / raw_bytes);
      f = static_cast<uint16_t>(scaled > 0U ? scaled : 1U);
    }
    s_freq[s] = f;
  }
  __syncthreads();

  if (tid == 0) {
    if (raw_bytes <= 0) {
      s_freq[0] = static_cast<uint16_t>(kRansScale);
    } else {
      int assigned = 0;
      int max_sym = 0;
      uint32_t max_cnt = 0U;
      for (int s = 0; s < 256; ++s) {
        assigned += static_cast<int>(s_freq[s]);
        if (s_hist[s] > max_cnt) {
          max_cnt = s_hist[s];
          max_sym = s;
        }
      }
      if (assigned < static_cast<int>(kRansScale)) {
        s_freq[max_sym] = static_cast<uint16_t>(s_freq[max_sym] + (kRansScale - assigned));
      } else if (assigned > static_cast<int>(kRansScale)) {
        int excess = assigned - static_cast<int>(kRansScale);
        if (s_freq[max_sym] > static_cast<uint16_t>(excess)) {
          s_freq[max_sym] = static_cast<uint16_t>(s_freq[max_sym] - excess);
          excess = 0;
        }
        for (int s = 0; s < 256 && excess > 0; ++s) {
          if (s_freq[s] > 1U) {
            int take = static_cast<int>(s_freq[s]) - 1;
            if (take > excess) take = excess;
            s_freq[s] = static_cast<uint16_t>(s_freq[s] - take);
            excess -= take;
          }
        }
      }
    }
    uint16_t cur = 0U;
    for (int s = 0; s < 256; ++s) {
      s_start[s] = cur;
      cur = static_cast<uint16_t>(cur + s_freq[s]);
    }
  }
  __syncthreads();

  // 4. Parallel Granlund-Montgomery reciprocal precompute (exact uint32 division without IDIV)
  for (int s = tid; s < 256; s += kBatchCtaThreads) {
    uint32_t f = static_cast<uint32_t>(s_freq[s]);
    if (f <= 1U) {
      s_rcp_m[s] = 0U;
      s_rcp_l[s] = 0U;
    } else {
      uint32_t l = static_cast<uint32_t>(32 - __clz(f - 1U));
      uint64_t num = (1ULL << (32U + l)) - (static_cast<uint64_t>(f) << 32);
      s_rcp_m[s] = static_cast<uint32_t>(num / f) + 1U;
      s_rcp_l[s] = static_cast<uint8_t>(l);
    }
  }
  __syncthreads();

  // 5. Coalesced 128-lane division-free rANS encode (4 warps active simultaneously)
  if (tid < num_lanes) {
    const int32_t lane = tid;
    const int32_t slice_len =
        (lane < raw_bytes) ? ((raw_bytes - lane + num_lanes - 1) / num_lanes) : 0;
    uint32_t x = kRansL;
    uint32_t wcnt = 0U;
    for (int32_t k = slice_len - 1; k >= 0; --k) {
      uint8_t sym = planes_page[lane + k * num_lanes];
      uint32_t f = static_cast<uint32_t>(s_freq[sym]);
      uint32_t st = static_cast<uint32_t>(s_start[sym]);
      // Exact overflow-free check: x >= ((kRansL >> 12) << 16) * f == (1ULL << 20) * f <=> (x >> 20) >= f
      // Handles f == 4096 (all-identical page) without 32-bit wraparound!
      while ((x >> 20) >= f) {
        if (wcnt < static_cast<uint32_t>(max_words_per_lane)) {
          words_page[static_cast<size_t>(wcnt) * num_lanes + lane] =
              static_cast<uint16_t>(x & 0xFFFFU);
        }
        ++wcnt;
        x >>= 16;
      }
      uint32_t q;
      if (f == 1U) {
        q = x;
      } else {
        uint32_t t = __umulhi(s_rcp_m[sym], x);
        q = (t + ((x - t) >> 1)) >> (static_cast<uint32_t>(s_rcp_l[sym]) - 1U);
      }
      uint32_t r = x - q * f;
      x = (q << kRansScaleBits) + r + st;
    }
    s_lane_states[lane] = x;
    s_lane_wcounts[lane] = wcnt;
  }
  __syncthreads();

  // 6. Parallel canonical GKV1 binary packet write (exact Python rans32 wire format)
  const int32_t header_bytes = 6 + 512 + 8 * num_lanes;
  if (tid == 0) {
    uint32_t off = 0U;
    for (int l = 0; l < num_lanes; ++l) {
      s_lane_woffs[l] = off;
      off += s_lane_wcounts[l];
    }
    int32_t total_pkt = header_bytes + static_cast<int32_t>(off) * 2;
    s_total_pkt = total_pkt;
    d_pkt_lens_out[page] = total_pkt;
    if (total_pkt <= pkt_stride) {
      write_u32_le(pkt_page, static_cast<uint32_t>(raw_bytes));
      write_u16_le(pkt_page + 4, static_cast<uint16_t>(num_lanes));
    }
  }
  __syncthreads();

  if (s_total_pkt <= pkt_stride) {
    for (int s = tid; s < 256; s += kBatchCtaThreads) {
      write_u16_le(pkt_page + 6 + 2 * s, s_freq[s]);
    }
    if (tid < num_lanes) {
      write_u32_le(pkt_page + 518 + 4 * tid, s_lane_states[tid]);
      write_u32_le(pkt_page + 518 + 4 * num_lanes + 4 * tid, s_lane_wcounts[tid]);
      const uint32_t wcnt = s_lane_wcounts[tid];
      const uint32_t woff = s_lane_woffs[tid];
      uint8_t* dst_lane = pkt_page + header_bytes + 2 * woff;
      for (uint32_t j = 0U; j < wcnt; ++j) {
        write_u16_le(dst_lane + 2 * j, words_page[static_cast<size_t>(j) * num_lanes + tid]);
      }
    }
  }

  // 7. Parallel 128-thread GF(2) IEEE 802.3 CRC32 over raw uint16 KV page bytes
  const uint8_t* raw_u8 = reinterpret_cast<const uint8_t*>(kv_page);
  const int32_t chunk = (raw_bytes + kBatchCtaThreads - 1) / kBatchCtaThreads;
  const int32_t start_b = tid * chunk;
  int32_t end_b = start_b + chunk;
  if (end_b > raw_bytes) end_b = raw_bytes;
  if (start_b < end_b) {
    uint32_t crc = 0xFFFFFFFFU;
    for (int32_t i = start_b; i < end_b; ++i) {
      crc = c_crc32_lut[(crc ^ raw_u8[i]) & 0xFFU] ^ (crc >> 8);
    }
    s_crc[tid] = crc ^ 0xFFFFFFFFU;
    s_clen[tid] = static_cast<uint32_t>(end_b - start_b);
  } else {
    s_crc[tid] = 0U;
    s_clen[tid] = 0U;
  }
  __syncthreads();

  for (int stride = 1; stride < kBatchCtaThreads; stride <<= 1) {
    if ((tid & ((stride << 1) - 1)) == 0 && (tid + stride) < kBatchCtaThreads) {
      s_crc[tid] = crc32_combine_dev(s_crc[tid], s_crc[tid + stride], s_clen[tid + stride]);
      s_clen[tid] += s_clen[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    d_crcs_out[page] = s_crc[0];
  }
}

__global__ void vml2_gkv1_batch_prefix_offsets_kernel(
    const int32_t* __restrict__ d_pkt_lens,
    int32_t num_pages,
    int32_t* __restrict__ d_pkt_offs,
    int32_t* __restrict__ d_total_bytes) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  int32_t off = 0;
  for (int32_t p = 0; p < num_pages; ++p) {
    d_pkt_offs[p] = off;
    off += d_pkt_lens[p];
  }
  *d_total_bytes = off;
}

__global__ void vml2_gkv1_batch_compact_kernel(
    const uint8_t* __restrict__ d_pkt_scratch,
    const int32_t* __restrict__ d_pkt_offs,
    const int32_t* __restrict__ d_pkt_lens,
    int32_t num_pages,
    int32_t pkt_stride,
    int32_t packed_capacity,
    uint8_t* __restrict__ d_packed_out) {
  const int32_t page = blockIdx.x;
  if (page >= num_pages) return;
  const int32_t off = d_pkt_offs[page];
  const int32_t len = d_pkt_lens[page];
  if (off + len > packed_capacity) return;

  const uint8_t* src = d_pkt_scratch + static_cast<size_t>(page) * pkt_stride;
  uint8_t* dst = d_packed_out + off;
  for (int32_t i = threadIdx.x; i < len; i += blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void vml2_gkv1_batch_decode_fused_kernel(
    const uint8_t* __restrict__ d_packed_in,
    const int32_t* __restrict__ d_pkt_offs,
    const int32_t* __restrict__ d_pkt_lens,
    const uint16_t* __restrict__ d_pivots_in,
    const uint32_t* __restrict__ d_expected_crcs,
    int32_t num_pages,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    uint8_t* __restrict__ d_planes_batch,
    uint16_t* __restrict__ d_kv_out,
    int32_t* __restrict__ d_crc_errors) {
  const int32_t page = blockIdx.x;
  if (page >= num_pages) return;
  const int32_t tid = threadIdx.x;

  const int32_t page_u16 = num_rows * num_cols;
  const int32_t expected_raw = page_u16 * 2;
  const uint8_t* pkt = d_packed_in + d_pkt_offs[page];
  const int32_t pkt_len = d_pkt_lens[page];
  uint8_t* planes_page = d_planes_batch + static_cast<size_t>(page) * expected_raw;
  uint16_t* kv_page = d_kv_out + static_cast<size_t>(page) * page_u16;

  __shared__ uint16_t s_pivots[64];
  __shared__ uint16_t s_freq[256];
  __shared__ uint16_t s_start[256];
  __shared__ uint8_t s_slot2sym[kRansScale];
  __shared__ uint32_t s_lane_states[128];
  __shared__ uint32_t s_lane_wcounts[128];
  __shared__ uint32_t s_lane_woffs[128];
  __shared__ uint32_t s_crc[128];
  __shared__ uint32_t s_clen[128];
  __shared__ int32_t s_raw_len;
  __shared__ int32_t s_num_lanes;
  __shared__ int32_t s_hdr_ok;

  if (tid < num_pivots) {
    s_pivots[tid] = d_pivots_in[static_cast<size_t>(page) * num_pivots + tid];
  }
  if (tid == 0) {
    int32_t raw_len = (pkt_len >= 6) ? static_cast<int32_t>(read_u32_le(pkt)) : -1;
    int32_t nlanes = (pkt_len >= 6) ? static_cast<int32_t>(read_u16_le(pkt + 4)) : 0;
    s_raw_len = raw_len;
    s_num_lanes = nlanes;
    s_hdr_ok = (raw_len == expected_raw && nlanes >= 1 && nlanes <= 128 &&
                pkt_len >= (6 + 512 + 8 * nlanes))
                   ? 1
                   : 0;
  }
  __syncthreads();

  if (!s_hdr_ok) {
    if (tid == 0) atomicAdd(d_crc_errors, 1);
    return;
  }

  const int32_t num_lanes = s_num_lanes;
  for (int s = tid; s < 256; s += kBatchCtaThreads) {
    s_freq[s] = read_u16_le(pkt + 6 + 2 * s);
  }
  if (tid < num_lanes) {
    s_lane_states[tid] = read_u32_le(pkt + 518 + 4 * tid);
    s_lane_wcounts[tid] = read_u32_le(pkt + 518 + 4 * num_lanes + 4 * tid);
  }
  __syncthreads();

  if (tid == 0) {
    uint16_t cur = 0U;
    for (int s = 0; s < 256; ++s) {
      s_start[s] = cur;
      cur = static_cast<uint16_t>(cur + s_freq[s]);
    }
    uint32_t woff = 0U;
    for (int l = 0; l < num_lanes; ++l) {
      s_lane_woffs[l] = woff;
      woff += s_lane_wcounts[l];
    }
  }
  __syncthreads();

  // Parallel O(1)-worst-case 8-step binary search filling s_slot2sym[4096] across 128 threads
  for (int slot = tid; slot < static_cast<int>(kRansScale); slot += kBatchCtaThreads) {
    int lo = 0;
    int hi = 255;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int mid = (lo + hi) >> 1;
      uint16_t end_mid = static_cast<uint16_t>(s_start[mid] + s_freq[mid]);
      if (end_mid > static_cast<uint16_t>(slot)) {
        hi = mid;
      } else {
        lo = mid + 1;
      }
    }
    s_slot2sym[slot] = static_cast<uint8_t>(lo);
  }
  __syncthreads();

  // Coalesced 128-lane rANS decode directly into planes_page
  const uint8_t* payload_base = pkt + 6 + 512 + 8 * num_lanes;
  if (tid < num_lanes) {
    const int32_t lane = tid;
    const int32_t slice_len =
        (lane < expected_raw) ? ((expected_raw - lane + num_lanes - 1) / num_lanes) : 0;
    uint32_t x = s_lane_states[lane];
    int32_t wpos = static_cast<int32_t>(s_lane_wcounts[lane]) - 1;
    const uint8_t* lane_words = payload_base + 2 * static_cast<size_t>(s_lane_woffs[lane]);

    for (int32_t k = 0; k < slice_len; ++k) {
      uint32_t slot = x & (kRansScale - 1U);
      uint8_t sym = s_slot2sym[slot];
      planes_page[lane + k * num_lanes] = sym;
      x = static_cast<uint32_t>(s_freq[sym]) * (x >> kRansScaleBits) +
          (slot - static_cast<uint32_t>(s_start[sym]));
      while (x < kRansL && wpos >= 0) {
        uint16_t w = read_u16_le(lane_words + 2 * static_cast<size_t>(wpos));
        x = (x << 16) | static_cast<uint32_t>(w);
        --wpos;
      }
    }
  }
  __syncthreads();

  // Coalesced inverse pivot-delta straight into kv_page
  for (int32_t idx = tid; idx < page_u16; idx += kBatchCtaThreads) {
    int32_t col = idx % num_cols;
    uint16_t hi = static_cast<uint16_t>(planes_page[idx]);
    uint16_t lo = static_cast<uint16_t>(planes_page[page_u16 + idx]);
    uint16_t raw = static_cast<uint16_t>((hi << 8) | lo);
    kv_page[idx] = static_cast<uint16_t>(raw + s_pivots[col % num_pivots]);
  }
  __syncthreads();

  // Parallel 128-thread GF(2) IEEE 802.3 CRC32 verification on restored KV page
  if (d_expected_crcs != nullptr) {
    const uint8_t* raw_u8 = reinterpret_cast<const uint8_t*>(kv_page);
    const int32_t chunk = (expected_raw + kBatchCtaThreads - 1) / kBatchCtaThreads;
    const int32_t start_b = tid * chunk;
    int32_t end_b = start_b + chunk;
    if (end_b > expected_raw) end_b = expected_raw;
    if (start_b < end_b) {
      uint32_t crc = 0xFFFFFFFFU;
      for (int32_t i = start_b; i < end_b; ++i) {
        crc = c_crc32_lut[(crc ^ raw_u8[i]) & 0xFFU] ^ (crc >> 8);
      }
      s_crc[tid] = crc ^ 0xFFFFFFFFU;
      s_clen[tid] = static_cast<uint32_t>(end_b - start_b);
    } else {
      s_crc[tid] = 0U;
      s_clen[tid] = 0U;
    }
    __syncthreads();

    for (int stride = 1; stride < kBatchCtaThreads; stride <<= 1) {
      if ((tid & ((stride << 1) - 1)) == 0 && (tid + stride) < kBatchCtaThreads) {
        s_crc[tid] = crc32_combine_dev(s_crc[tid], s_crc[tid + stride], s_clen[tid + stride]);
        s_clen[tid] += s_clen[tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0 && s_crc[0] != d_expected_crcs[page]) {
      atomicAdd(d_crc_errors, 1);
    }
  }
}

}  // namespace

int32_t gkv1_batch_ws_create_launch(
    int32_t max_pages,
    int32_t max_raw_bytes_per_page,
    int32_t num_lanes,
    Gkv1BatchGpuWorkspace** out_ws) {
  if (!out_ws || max_pages <= 0 || max_raw_bytes_per_page <= 0 ||
      num_lanes < 1 || num_lanes > 128) {
    return -22;
  }
  cudaError_t lut_err = ensure_crc32_lut();
  if (lut_err != cudaSuccess) return static_cast<int32_t>(lut_err);
  Gkv1BatchGpuWorkspace* ws = new Gkv1BatchGpuWorkspace();
  ws->max_pages = max_pages;
  ws->max_raw_bytes_per_page = max_raw_bytes_per_page;
  ws->num_lanes = num_lanes;
  ws->max_words_per_lane = (max_raw_bytes_per_page / num_lanes) + 32;
  ws->pkt_stride = max_raw_bytes_per_page * 2 + 4096;

  auto fail_cleanup = [&]() -> int32_t {
    gkv1_batch_ws_destroy_launch(ws);
    *out_ws = nullptr;
    return -12;
  };
  if (cudaMalloc(&ws->d_planes_batch,
                 static_cast<size_t>(max_pages) * max_raw_bytes_per_page) != cudaSuccess)
    return fail_cleanup();
  if (cudaMalloc(&ws->d_lane_words_batch,
                 static_cast<size_t>(max_pages) * num_lanes * ws->max_words_per_lane *
                     sizeof(uint16_t)) != cudaSuccess)
    return fail_cleanup();
  if (cudaMalloc(&ws->d_pkt_scratch,
                 static_cast<size_t>(max_pages) * ws->pkt_stride) != cudaSuccess)
    return fail_cleanup();
  if (cudaMalloc(&ws->d_total_bytes, sizeof(int32_t)) != cudaSuccess) return fail_cleanup();
  if (cudaMalloc(&ws->d_crc_errors, sizeof(int32_t)) != cudaSuccess) return fail_cleanup();

  *out_ws = ws;
  return 0;
}

int32_t gkv1_batch_ws_destroy_launch(Gkv1BatchGpuWorkspace* ws) {
  if (!ws) return 0;
  if (ws->d_planes_batch) cudaFree(ws->d_planes_batch);
  if (ws->d_lane_words_batch) cudaFree(ws->d_lane_words_batch);
  if (ws->d_pkt_scratch) cudaFree(ws->d_pkt_scratch);
  if (ws->d_total_bytes) cudaFree(ws->d_total_bytes);
  if (ws->d_crc_errors) cudaFree(ws->d_crc_errors);
  delete ws;
  return 0;
}

int32_t gkv1_batch_encode_kv_gpu_launch(
    Gkv1BatchGpuWorkspace* ws,
    const uint16_t* d_kv_u16,
    int32_t num_pages,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    uint16_t* d_pivots_out,
    uint8_t* d_packed_out,
    int32_t packed_capacity,
    int32_t* d_pkt_offs_out,
    int32_t* d_pkt_lens_out,
    uint32_t* d_crcs_out,
    int32_t* h_total_packed_bytes_out,
    uintptr_t stream_handle) {
  if (!ws || num_pages <= 0 || num_pages > ws->max_pages || num_rows <= 0 || num_cols <= 0 ||
      num_pivots < 1 || num_pivots > 64) {
    return -22;
  }
  const int32_t raw_bytes = num_rows * num_cols * 2;
  if (raw_bytes > ws->max_raw_bytes_per_page) return -22;
  cudaError_t lut_err = ensure_crc32_lut();
  if (lut_err != cudaSuccess) return static_cast<int32_t>(lut_err);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);

  vml2_gkv1_batch_encode_fused_kernel<<<num_pages, kBatchCtaThreads, 0, stream>>>(
      d_kv_u16, num_pages, num_rows, num_cols, num_pivots, ws->num_lanes,
      ws->max_words_per_lane, ws->pkt_stride,
      ws->d_planes_batch, ws->d_lane_words_batch, ws->d_pkt_scratch,
      d_pivots_out, d_pkt_lens_out, d_crcs_out);

  vml2_gkv1_batch_prefix_offsets_kernel<<<1, 1, 0, stream>>>(
      d_pkt_lens_out, num_pages, d_pkt_offs_out, ws->d_total_bytes);

  vml2_gkv1_batch_compact_kernel<<<num_pages, kBatchCtaThreads, 0, stream>>>(
      ws->d_pkt_scratch, d_pkt_offs_out, d_pkt_lens_out,
      num_pages, ws->pkt_stride, packed_capacity, d_packed_out);

  if (h_total_packed_bytes_out != nullptr) {
    int32_t total_b = 0;
    cudaMemcpyAsync(&total_b, ws->d_total_bytes, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    *h_total_packed_bytes_out = total_b;
    if (total_b > packed_capacity) return -28;
  }
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t gkv1_batch_decode_kv_gpu_launch(
    Gkv1BatchGpuWorkspace* ws,
    const uint8_t* d_packed_in,
    const int32_t* d_pkt_offs_in,
    const int32_t* d_pkt_lens_in,
    const uint16_t* d_pivots_in,
    const uint32_t* d_expected_crcs_in,
    int32_t num_pages,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    uint16_t* d_kv_out,
    int32_t* h_crc_errors_out,
    uintptr_t stream_handle) {
  if (!ws || num_pages <= 0 || num_pages > ws->max_pages || num_rows <= 0 || num_cols <= 0 ||
      num_pivots < 1 || num_pivots > 64) {
    return -22;
  }
  const int32_t raw_bytes = num_rows * num_cols * 2;
  if (raw_bytes > ws->max_raw_bytes_per_page) return -22;
  cudaError_t lut_err = ensure_crc32_lut();
  if (lut_err != cudaSuccess) return static_cast<int32_t>(lut_err);
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);

  cudaMemsetAsync(ws->d_crc_errors, 0, sizeof(int32_t), stream);
  vml2_gkv1_batch_decode_fused_kernel<<<num_pages, kBatchCtaThreads, 0, stream>>>(
      d_packed_in, d_pkt_offs_in, d_pkt_lens_in, d_pivots_in, d_expected_crcs_in,
      num_pages, num_rows, num_cols, num_pivots,
      ws->d_planes_batch, d_kv_out, ws->d_crc_errors);

  if (h_crc_errors_out != nullptr) {
    int32_t errs = 0;
    cudaMemcpyAsync(&errs, ws->d_crc_errors, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    *h_crc_errors_out = errs;
  }
  return static_cast<int32_t>(cudaGetLastError());
}

}  // namespace vml2
