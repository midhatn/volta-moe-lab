// SPDX-License-Identifier: Apache-2.0
// Host DDR4 W4A16 (symmetric uint4b8, q - 8, FP16 group scales) AVX2/FMA3/F16C
// cold-expert GEMV & fused SwiGLU MLP kernel for Volta MoE Lab.
//
// Physics motivation (Dual-Xeon HGCA-Exact finding):
//   Physical non-SMT core count (e.g. 36C -> 30.81 GB/s) avoids the hyperthread
//   cache/memory-controller thrashing cliff (72T SMT -> 22.09 GB/s). Thread count
//   therefore defaults strictly to physical cores (overridable via
//   VOLTA_AVX2_THREADS or the explicit `num_threads` parameter).
//
// Weight layout (row-major [N, K], packed along K):
//   w_q      : uint32_t [N, ceil(K / 8)]
//              nibble j in [0..7] at (word >> (4 * j)) & 0xF, k = word_idx * 8 + j
//   scales   : uint16_t [N, ceil(K / group_size)]  (IEEE-754 binary16)
//   Dequant  : w = (float(nibble) - 8.0f) * fp16_to_fp32(scale)
//
// SwiGLU expert weights:
//   w1_q / w1_s : [2 * I, H]  (rows [0..I-1] = gate, rows [I..2*I-1] = up)
//   w2_q / w2_s : [H, I]      (down projection)
//   out[t, :]   = weight[t] * ((silu(x[t] @ gate^T) * (x[t] @ up^T)) @ down^T)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__linux__)
#include <dirent.h>
#include <fstream>
#include <unistd.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <thread>
#endif

#if defined(_WIN32)
#define VML_AVX2_API __declspec(dllexport)
#else
#define VML_AVX2_API __attribute__((visibility("default")))
#endif

namespace {

constexpr int32_t kAvx2AbiVersion = 20261207;

// Portable IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, zero, inf, NaN).
static inline float fp16_to_fp32_scalar(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    const uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal binary16 -> normal binary32
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
            bits = sign | f_exp | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        // Inf or NaN
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t f_exp = (exp + 112u) << 23;
        bits = sign | f_exp | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Portable IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even).
static inline uint16_t fp32_to_fp16_scalar(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        uint16_t qmant = static_cast<uint16_t>(mant >> 13);
        if (qmant == 0u) {
            qmant = 1u;
        }
        return static_cast<uint16_t>(sign | 0x7C00u | qmant);
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        // Overflow to Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (unbiased < -24) {
        // Underflow to signed zero
        return sign;
    }
    if (unbiased < -14) {
        // Subnormal binary16 with round-to-nearest-even
        const uint32_t full_mant = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased) + 13u;
        uint32_t sub = full_mant >> shift;
        const uint32_t rem = full_mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }

    // Normal binary16 with round-to-nearest-even
    uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 0x1Fu) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

static inline float fp16_to_fp32_fast(uint16_t h) noexcept {
#if defined(__AVX2__) && defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return fp16_to_fp32_scalar(h);
#endif
}

static inline void convert_fp16_to_fp32_buf(const uint16_t* src, float* dst, size_t n) noexcept {
    size_t i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256 vf = _mm256_cvtph_ps(vh);
        _mm256_storeu_ps(dst + i, vf);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = fp16_to_fp32_scalar(src[i]);
    }
}

static inline void convert_fp32_to_fp16_buf(const float* src, uint16_t* dst, size_t n) noexcept {
    size_t i = 0;
#if defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        __m256 vf = _mm256_loadu_ps(src + i);
        __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), vh);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = fp32_to_fp16_scalar(src[i]);
    }
}

static inline float silu_f32(float x) noexcept {
    // Clamp extreme negative inputs to avoid redundant subnormal expf stalls.
    if (x < -80.0f) {
        return 0.0f;
    }
    return x / (1.0f + std::exp(-x));
}

#if defined(__linux__)
static bool read_int_file(const std::string& path, int32_t& out) noexcept {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        return false;
    }
    int32_t val = 0;
    if (!(ifs >> val)) {
        return false;
    }
    out = val;
    return true;
}

static int32_t detect_physical_cores_linux() noexcept {
    std::set<std::pair<int32_t, int32_t>> cores;
    if (DIR* dir = opendir("/sys/devices/system/cpu")) {
        while (struct dirent* ent = readdir(dir)) {
            const char* name = ent->d_name;
            if (std::strncmp(name, "cpu", 3) != 0) {
                continue;
            }
            const char* p = name + 3;
            if (*p == '\0') {
                continue;
            }
            bool digits = true;
            for (; *p != '\0'; ++p) {
                if (*p < '0' || *p > '9') {
                    digits = false;
                    break;
                }
            }
            if (!digits) {
                continue;
            }
            const std::string base = std::string("/sys/devices/system/cpu/") + name;
            int32_t online = 1;
            if (read_int_file(base + "/online", online) && online == 0) {
                continue;
            }
            int32_t pkg = 0;
            int32_t core = -1;
            const bool has_core = read_int_file(base + "/topology/core_id", core);
            read_int_file(base + "/topology/physical_package_id", pkg);
            if (has_core && core >= 0) {
                cores.insert({pkg, core});
            }
        }
        closedir(dir);
    }
    if (!cores.empty()) {
        return static_cast<int32_t>(cores.size());
    }

    // Fallback: parse /proc/cpuinfo for unique (physical id, core id) pairs.
    std::ifstream cpuinfo("/proc/cpuinfo");
    if (cpuinfo.is_open()) {
        std::string line;
        int32_t cur_pkg = 0;
        int32_t cur_core = -1;
        while (std::getline(cpuinfo, line)) {
            if (line.empty()) {
                if (cur_core >= 0) {
                    cores.insert({cur_pkg, cur_core});
                }
                cur_pkg = 0;
                cur_core = -1;
                continue;
            }
            const auto colon = line.find(':');
            if (colon == std::string::npos) {
                continue;
            }
            const std::string key = line.substr(0, colon);
            const char* val_str = line.c_str() + colon + 1;
            if (key.find("physical id") == 0) {
                cur_pkg = std::atoi(val_str);
            } else if (key.find("core id") == 0) {
                cur_core = std::atoi(val_str);
            }
        }
        if (cur_core >= 0) {
            cores.insert({cur_pkg, cur_core});
        }
    }
    if (!cores.empty()) {
        return static_cast<int32_t>(cores.size());
    }

    const long logical = sysconf(_SC_NPROCESSORS_ONLN);
    if (logical > 1) {
        return static_cast<int32_t>(logical / 2);
    }
    return 1;
}
#elif defined(_WIN32)
static int32_t detect_physical_cores_windows() noexcept {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len > 0) {
        std::vector<uint8_t> buf(len);
        auto* ptr = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, ptr, &len)) {
            int32_t count = 0;
            DWORD offset = 0;
            while (offset < len) {
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + offset);
                if (info->Relationship == RelationProcessorCore) {
                    ++count;
                }
                if (info->Size == 0) {
                    break;
                }
                offset += info->Size;
            }
            if (count > 0) {
                return count;
            }
        }
    }
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    const int32_t logical = static_cast<int32_t>(si.dwNumberOfProcessors);
    return (logical > 1) ? (logical / 2) : 1;
}
#endif

static int32_t detect_physical_cores_impl() noexcept {
    static const int32_t cached = []() noexcept -> int32_t {
#if defined(__linux__)
        return std::max<int32_t>(1, detect_physical_cores_linux());
#elif defined(_WIN32)
        return std::max<int32_t>(1, detect_physical_cores_windows());
#else
        const unsigned int logical = std::thread::hardware_concurrency();
        return (logical > 1u) ? static_cast<int32_t>(logical / 2u) : 1;
#endif
    }();
    return cached;
}

static int32_t resolve_num_threads(int32_t requested) noexcept {
    if (requested > 0) {
        return requested;
    }
    if (const char* env = std::getenv("VOLTA_AVX2_THREADS")) {
        char* endp = nullptr;
        const long parsed = std::strtol(env, &endp, 10);
        if (endp != env && parsed > 0 && parsed <= 4096) {
            return static_cast<int32_t>(parsed);
        }
    }
    return detect_physical_cores_impl();
}

#if defined(__AVX2__)
static inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

static inline __m256 decode_u4b8_word_avx2(
    uint32_t word,
    __m256i shifts,
    __m256i mask_f,
    __m256i bias_8) noexcept {
    const __m256i vw = _mm256_set1_epi32(static_cast<int32_t>(word));
    const __m256i vs = _mm256_srlv_epi32(vw, shifts);
    const __m256i vn = _mm256_and_si256(vs, mask_f);
    const __m256i vq = _mm256_sub_epi32(vn, bias_8);
    return _mm256_cvtepi32_ps(vq);
}

static inline __m256 fmadd_ps_compat(__m256 a, __m256 b, __m256 c) noexcept {
#if defined(__FMA__)
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}

// Compute dot product for 1 token (decode GEMV hot path): 4-way unrolled + cache-line prefetch.
static inline float dot_row_u4b8_t1_avx2(
    const float* __restrict__ x_row,
    const uint32_t* __restrict__ w_row,
    const uint16_t* __restrict__ s_row,
    int32_t K,
    int32_t group_size) noexcept {
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i mask_f = _mm256_set1_epi32(0x0F);
    const __m256i bias_8 = _mm256_set1_epi32(8);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    float scalar_acc = 0.0f;

    const int32_t num_groups = (K + group_size - 1) / group_size;
    const int32_t k_words = (K + 7) / 8;

    for (int32_t g = 0; g < num_groups; ++g) {
        const int32_t k_start = g * group_size;
        const int32_t k_end = std::min(K, k_start + group_size);
        const float scale = fp16_to_fp32_fast(s_row[g]);
        const __m256 vscale = _mm256_set1_ps(scale);

        int32_t k = k_start;
        // Handle unaligned start (only possible if group_size is not a multiple of 8).
        if ((k & 7) != 0) {
            float g_part = 0.0f;
            while (k < k_end && (k & 7) != 0) {
                const uint32_t word = w_row[k >> 3];
                const int32_t q = static_cast<int32_t>((word >> (4 * (k & 7))) & 0xFu) - 8;
                g_part += static_cast<float>(q) * x_row[k];
                ++k;
            }
            scalar_acc += g_part * scale;
        }

        __m256 g0 = _mm256_setzero_ps();
        __m256 g1 = _mm256_setzero_ps();
        __m256 g2 = _mm256_setzero_ps();
        __m256 g3 = _mm256_setzero_ps();

        for (; k + 32 <= k_end; k += 32) {
            const int32_t wi = k >> 3;
            if (wi + 16 < k_words) {
                _mm_prefetch(reinterpret_cast<const char*>(w_row + wi + 16), _MM_HINT_T0);
            }
            const __m256 w0 = decode_u4b8_word_avx2(w_row[wi + 0], shifts, mask_f, bias_8);
            const __m256 w1 = decode_u4b8_word_avx2(w_row[wi + 1], shifts, mask_f, bias_8);
            const __m256 w2 = decode_u4b8_word_avx2(w_row[wi + 2], shifts, mask_f, bias_8);
            const __m256 w3 = decode_u4b8_word_avx2(w_row[wi + 3], shifts, mask_f, bias_8);

            g0 = fmadd_ps_compat(w0, _mm256_loadu_ps(x_row + k + 0), g0);
            g1 = fmadd_ps_compat(w1, _mm256_loadu_ps(x_row + k + 8), g1);
            g2 = fmadd_ps_compat(w2, _mm256_loadu_ps(x_row + k + 16), g2);
            g3 = fmadd_ps_compat(w3, _mm256_loadu_ps(x_row + k + 24), g3);
        }

        for (; k + 8 <= k_end; k += 8) {
            const __m256 w0 = decode_u4b8_word_avx2(w_row[k >> 3], shifts, mask_f, bias_8);
            g0 = fmadd_ps_compat(w0, _mm256_loadu_ps(x_row + k), g0);
        }

        acc0 = fmadd_ps_compat(_mm256_add_ps(g0, g2), vscale, acc0);
        acc1 = fmadd_ps_compat(_mm256_add_ps(g1, g3), vscale, acc1);

        if (k < k_end) {
            float g_tail = 0.0f;
            for (; k < k_end; ++k) {
                const uint32_t word = w_row[k >> 3];
                const int32_t q = static_cast<int32_t>((word >> (4 * (k & 7))) & 0xFu) - 8;
                g_tail += static_cast<float>(q) * x_row[k];
            }
            scalar_acc += g_tail * scale;
        }
    }

    return hsum256_ps(_mm256_add_ps(acc0, acc1)) + scalar_acc;
}

// Compute dot products for 4 tokens simultaneously, reading each DDR4 weight word ONCE.
static inline void dot_row_u4b8_t4_avx2(
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ x3,
    const uint32_t* __restrict__ w_row,
    const uint16_t* __restrict__ s_row,
    int32_t K,
    int32_t group_size,
    float out4[4]) noexcept {
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i mask_f = _mm256_set1_epi32(0x0F);
    const __m256i bias_8 = _mm256_set1_epi32(8);

    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;

    const int32_t num_groups = (K + group_size - 1) / group_size;
    const int32_t k_words = (K + 7) / 8;

    for (int32_t g = 0; g < num_groups; ++g) {
        const int32_t k_start = g * group_size;
        const int32_t k_end = std::min(K, k_start + group_size);
        const float scale = fp16_to_fp32_fast(s_row[g]);
        const __m256 vscale = _mm256_set1_ps(scale);

        int32_t k = k_start;
        if ((k & 7) != 0) {
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            while (k < k_end && (k & 7) != 0) {
                const uint32_t word = w_row[k >> 3];
                const float w = static_cast<float>(static_cast<int32_t>((word >> (4 * (k & 7))) & 0xFu) - 8);
                p0 += w * x0[k];
                p1 += w * x1[k];
                p2 += w * x2[k];
                p3 += w * x3[k];
                ++k;
            }
            s0 += p0 * scale;
            s1 += p1 * scale;
            s2 += p2 * scale;
            s3 += p3 * scale;
        }

        __m256 g0 = _mm256_setzero_ps();
        __m256 g1 = _mm256_setzero_ps();
        __m256 g2 = _mm256_setzero_ps();
        __m256 g3 = _mm256_setzero_ps();

        for (; k + 8 <= k_end; k += 8) {
            const int32_t wi = k >> 3;
            if ((wi & 15) == 0 && wi + 16 < k_words) {
                _mm_prefetch(reinterpret_cast<const char*>(w_row + wi + 16), _MM_HINT_T0);
            }
            const __m256 wv = decode_u4b8_word_avx2(w_row[wi], shifts, mask_f, bias_8);
            g0 = fmadd_ps_compat(wv, _mm256_loadu_ps(x0 + k), g0);
            g1 = fmadd_ps_compat(wv, _mm256_loadu_ps(x1 + k), g1);
            g2 = fmadd_ps_compat(wv, _mm256_loadu_ps(x2 + k), g2);
            g3 = fmadd_ps_compat(wv, _mm256_loadu_ps(x3 + k), g3);
        }

        acc0 = fmadd_ps_compat(g0, vscale, acc0);
        acc1 = fmadd_ps_compat(g1, vscale, acc1);
        acc2 = fmadd_ps_compat(g2, vscale, acc2);
        acc3 = fmadd_ps_compat(g3, vscale, acc3);

        if (k < k_end) {
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            for (; k < k_end; ++k) {
                const uint32_t word = w_row[k >> 3];
                const float w = static_cast<float>(static_cast<int32_t>((word >> (4 * (k & 7))) & 0xFu) - 8);
                p0 += w * x0[k];
                p1 += w * x1[k];
                p2 += w * x2[k];
                p3 += w * x3[k];
            }
            s0 += p0 * scale;
            s1 += p1 * scale;
            s2 += p2 * scale;
            s3 += p3 * scale;
        }
    }

    out4[0] = hsum256_ps(acc0) + s0;
    out4[1] = hsum256_ps(acc1) + s1;
    out4[2] = hsum256_ps(acc2) + s2;
    out4[3] = hsum256_ps(acc3) + s3;
}
#endif  // defined(__AVX2__)

static inline float dot_row_u4b8_scalar(
    const float* __restrict__ x_row,
    const uint32_t* __restrict__ w_row,
    const uint16_t* __restrict__ s_row,
    int32_t K,
    int32_t group_size) noexcept {
    float acc = 0.0f;
    const int32_t num_groups = (K + group_size - 1) / group_size;
    for (int32_t g = 0; g < num_groups; ++g) {
        const int32_t k_start = g * group_size;
        const int32_t k_end = std::min(K, k_start + group_size);
        const float scale = fp16_to_fp32_scalar(s_row[g]);
        float gsum = 0.0f;
        for (int32_t k = k_start; k < k_end; ++k) {
            const uint32_t word = w_row[k >> 3];
            const int32_t q = static_cast<int32_t>((word >> (4 * (k & 7))) & 0xFu) - 8;
            gsum += static_cast<float>(q) * x_row[k];
        }
        acc += gsum * scale;
    }
    return acc;
}

static inline float dot_row_u4b8_t1(
    const float* __restrict__ x_row,
    const uint32_t* __restrict__ w_row,
    const uint16_t* __restrict__ s_row,
    int32_t K,
    int32_t group_size) noexcept {
#if defined(__AVX2__)
    return dot_row_u4b8_t1_avx2(x_row, w_row, s_row, K, group_size);
#else
    return dot_row_u4b8_scalar(x_row, w_row, s_row, K, group_size);
#endif
}

static inline void dot_row_u4b8_t4(
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    const float* __restrict__ x2,
    const float* __restrict__ x3,
    const uint32_t* __restrict__ w_row,
    const uint16_t* __restrict__ s_row,
    int32_t K,
    int32_t group_size,
    float out4[4]) noexcept {
#if defined(__AVX2__)
    dot_row_u4b8_t4_avx2(x0, x1, x2, x3, w_row, s_row, K, group_size, out4);
#else
    out4[0] = dot_row_u4b8_scalar(x0, w_row, s_row, K, group_size);
    out4[1] = dot_row_u4b8_scalar(x1, w_row, s_row, K, group_size);
    out4[2] = dot_row_u4b8_scalar(x2, w_row, s_row, K, group_size);
    out4[3] = dot_row_u4b8_scalar(x3, w_row, s_row, K, group_size);
#endif
}

static void run_gemv_f32_core(
    const float* __restrict__ x,
    const uint32_t* __restrict__ w_q,
    const uint16_t* __restrict__ scales_f16,
    float* __restrict__ y,
    const float* __restrict__ row_weights,
    int32_t T,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t num_threads) noexcept {
    const size_t k_words = static_cast<size_t>((K + 7) / 8);
    const size_t n_groups = static_cast<size_t>((K + group_size - 1) / group_size);
    const size_t k_stride = static_cast<size_t>(K);
    const size_t n_stride = static_cast<size_t>(N);
    const int32_t nt = std::min(num_threads, std::max<int32_t>(1, N));

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int32_t n = 0; n < N; ++n) {
        const uint32_t* w_row = w_q + static_cast<size_t>(n) * k_words;
        const uint16_t* s_row = scales_f16 + static_cast<size_t>(n) * n_groups;

        int32_t t = 0;
        for (; t + 4 <= T; t += 4) {
            float vals[4];
            dot_row_u4b8_t4(
                x + static_cast<size_t>(t + 0) * k_stride,
                x + static_cast<size_t>(t + 1) * k_stride,
                x + static_cast<size_t>(t + 2) * k_stride,
                x + static_cast<size_t>(t + 3) * k_stride,
                w_row, s_row, K, group_size, vals);
            if (row_weights != nullptr) {
                vals[0] *= row_weights[t + 0];
                vals[1] *= row_weights[t + 1];
                vals[2] *= row_weights[t + 2];
                vals[3] *= row_weights[t + 3];
            }
            y[static_cast<size_t>(t + 0) * n_stride + n] = vals[0];
            y[static_cast<size_t>(t + 1) * n_stride + n] = vals[1];
            y[static_cast<size_t>(t + 2) * n_stride + n] = vals[2];
            y[static_cast<size_t>(t + 3) * n_stride + n] = vals[3];
        }
        for (; t < T; ++t) {
            float v = dot_row_u4b8_t1(
                x + static_cast<size_t>(t) * k_stride,
                w_row, s_row, K, group_size);
            if (row_weights != nullptr) {
                v *= row_weights[t];
            }
            y[static_cast<size_t>(t) * n_stride + n] = v;
        }
    }
    (void)nt;
}

static void run_swiglu_f32_core(
    const float* __restrict__ x,
    const uint32_t* __restrict__ w1_q,
    const uint16_t* __restrict__ w1_s_f16,
    const uint32_t* __restrict__ w2_q,
    const uint16_t* __restrict__ w2_s_f16,
    float* __restrict__ out,
    const float* __restrict__ routing_weights,
    float* __restrict__ act_scratch,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t group_size,
    int32_t num_threads) noexcept {
    const size_t h_words = static_cast<size_t>((H + 7) / 8);
    const size_t h_groups = static_cast<size_t>((H + group_size - 1) / group_size);
    const size_t h_stride = static_cast<size_t>(H);
    const size_t i_stride = static_cast<size_t>(I);
    const int32_t nt_up = std::min(num_threads, std::max<int32_t>(1, I));

    // Stage 1: Fused gate_proj (row i) + up_proj (row I + i) + SiLU(gate) * up -> act_scratch[T, I]
#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(nt_up)
#endif
    for (int32_t i = 0; i < I; ++i) {
        const uint32_t* wg_row = w1_q + static_cast<size_t>(i) * h_words;
        const uint16_t* sg_row = w1_s_f16 + static_cast<size_t>(i) * h_groups;
        const uint32_t* wu_row = w1_q + static_cast<size_t>(I + i) * h_words;
        const uint16_t* su_row = w1_s_f16 + static_cast<size_t>(I + i) * h_groups;

        int32_t t = 0;
        for (; t + 4 <= T; t += 4) {
            float gv[4], uv[4];
            const float* x0 = x + static_cast<size_t>(t + 0) * h_stride;
            const float* x1 = x + static_cast<size_t>(t + 1) * h_stride;
            const float* x2 = x + static_cast<size_t>(t + 2) * h_stride;
            const float* x3 = x + static_cast<size_t>(t + 3) * h_stride;
            dot_row_u4b8_t4(x0, x1, x2, x3, wg_row, sg_row, H, group_size, gv);
            dot_row_u4b8_t4(x0, x1, x2, x3, wu_row, su_row, H, group_size, uv);
            act_scratch[static_cast<size_t>(t + 0) * i_stride + i] = silu_f32(gv[0]) * uv[0];
            act_scratch[static_cast<size_t>(t + 1) * i_stride + i] = silu_f32(gv[1]) * uv[1];
            act_scratch[static_cast<size_t>(t + 2) * i_stride + i] = silu_f32(gv[2]) * uv[2];
            act_scratch[static_cast<size_t>(t + 3) * i_stride + i] = silu_f32(gv[3]) * uv[3];
        }
        for (; t < T; ++t) {
            const float* xt = x + static_cast<size_t>(t) * h_stride;
            const float g = dot_row_u4b8_t1(xt, wg_row, sg_row, H, group_size);
            const float u = dot_row_u4b8_t1(xt, wu_row, su_row, H, group_size);
            act_scratch[static_cast<size_t>(t) * i_stride + i] = silu_f32(g) * u;
        }
    }
    (void)nt_up;

    // Stage 2: down_proj [H, I] with optional fused routing weight multiplication.
    run_gemv_f32_core(
        act_scratch, w2_q, w2_s_f16, out, routing_weights,
        T, H, I, group_size, num_threads);
}

// Per-calling-thread monotonic scratch buffers (avoid per-call malloc/free on decode).
// OpenMP worker teams join before returning to caller, so thread_local is thread-safe.
struct CallerScratch {
    std::vector<float> x_f32;
    std::vector<float> act_f32;
    std::vector<float> y_f32;

    float* ensure_x(size_t n) {
        if (x_f32.size() < n) x_f32.resize(n);
        return x_f32.data();
    }
    float* ensure_act(size_t n) {
        if (act_f32.size() < n) act_f32.resize(n);
        return act_f32.data();
    }
    float* ensure_y(size_t n) {
        if (y_f32.size() < n) y_f32.resize(n);
        return y_f32.data();
    }
};

static inline CallerScratch& get_scratch() {
    thread_local CallerScratch scratch;
    return scratch;
}

}  // namespace

extern "C" {

VML_AVX2_API int32_t vml_avx2_abi_version(void) {
    return kAvx2AbiVersion;
}

VML_AVX2_API int32_t vml_avx2_has_avx2_isa(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

VML_AVX2_API int32_t vml_avx2_physical_core_count(void) {
    return detect_physical_cores_impl();
}

VML_AVX2_API int32_t vml_avx2_default_threads(void) {
    return resolve_num_threads(0);
}

VML_AVX2_API int32_t vml_avx2_w4a16_gemv_f32(
    const float* x_f32,
    const uint32_t* w_q,
    const uint16_t* scales_f16,
    float* y_f32,
    int32_t T,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t num_threads) {
    if (T < 0 || N <= 0 || K <= 0 || group_size <= 0) {
        return -1;
    }
    if (T == 0) {
        return 0;
    }
    if (!x_f32 || !w_q || !scales_f16 || !y_f32) {
        return -2;
    }
    const int32_t nt = resolve_num_threads(num_threads);
    run_gemv_f32_core(x_f32, w_q, scales_f16, y_f32, nullptr, T, N, K, group_size, nt);
    return 0;
}

VML_AVX2_API int32_t vml_avx2_w4a16_gemv_f16(
    const uint16_t* x_f16,
    const uint32_t* w_q,
    const uint16_t* scales_f16,
    uint16_t* y_f16,
    int32_t T,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t num_threads) {
    if (T < 0 || N <= 0 || K <= 0 || group_size <= 0) {
        return -1;
    }
    if (T == 0) {
        return 0;
    }
    if (!x_f16 || !w_q || !scales_f16 || !y_f16) {
        return -2;
    }
    try {
        CallerScratch& sc = get_scratch();
        const size_t x_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
        const size_t y_elems = static_cast<size_t>(T) * static_cast<size_t>(N);
        float* x_buf = sc.ensure_x(x_elems);
        float* y_buf = sc.ensure_y(y_elems);
        convert_fp16_to_fp32_buf(x_f16, x_buf, x_elems);
        const int32_t nt = resolve_num_threads(num_threads);
        run_gemv_f32_core(x_buf, w_q, scales_f16, y_buf, nullptr, T, N, K, group_size, nt);
        convert_fp32_to_fp16_buf(y_buf, y_f16, y_elems);
    } catch (...) {
        return -3;
    }
    return 0;
}

VML_AVX2_API int32_t vml_avx2_w4a16_swiglu_mlp_f32(
    const float* x_f32,
    const uint32_t* w1_q,
    const uint16_t* w1_s_f16,
    const uint32_t* w2_q,
    const uint16_t* w2_s_f16,
    float* out_f32,
    const float* routing_weights_f32,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t group_size,
    int32_t num_threads) {
    if (T < 0 || H <= 0 || I <= 0 || group_size <= 0) {
        return -1;
    }
    if (T == 0) {
        return 0;
    }
    if (!x_f32 || !w1_q || !w1_s_f16 || !w2_q || !w2_s_f16 || !out_f32) {
        return -2;
    }
    try {
        CallerScratch& sc = get_scratch();
        float* act_buf = sc.ensure_act(static_cast<size_t>(T) * static_cast<size_t>(I));
        const int32_t nt = resolve_num_threads(num_threads);
        run_swiglu_f32_core(
            x_f32, w1_q, w1_s_f16, w2_q, w2_s_f16, out_f32, routing_weights_f32,
            act_buf, T, H, I, group_size, nt);
    } catch (...) {
        return -3;
    }
    return 0;
}

VML_AVX2_API int32_t vml_avx2_w4a16_swiglu_mlp_f16(
    const uint16_t* x_f16,
    const uint32_t* w1_q,
    const uint16_t* w1_s_f16,
    const uint32_t* w2_q,
    const uint16_t* w2_s_f16,
    uint16_t* out_f16,
    const float* routing_weights_f32,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t group_size,
    int32_t num_threads) {
    if (T < 0 || H <= 0 || I <= 0 || group_size <= 0) {
        return -1;
    }
    if (T == 0) {
        return 0;
    }
    if (!x_f16 || !w1_q || !w1_s_f16 || !w2_q || !w2_s_f16 || !out_f16) {
        return -2;
    }
    try {
        CallerScratch& sc = get_scratch();
        const size_t x_elems = static_cast<size_t>(T) * static_cast<size_t>(H);
        const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(I);
        float* x_buf = sc.ensure_x(x_elems);
        float* act_buf = sc.ensure_act(act_elems);
        float* y_buf = sc.ensure_y(x_elems);
        convert_fp16_to_fp32_buf(x_f16, x_buf, x_elems);
        const int32_t nt = resolve_num_threads(num_threads);
        run_swiglu_f32_core(
            x_buf, w1_q, w1_s_f16, w2_q, w2_s_f16, y_buf, routing_weights_f32,
            act_buf, T, H, I, group_size, nt);
        convert_fp32_to_fp16_buf(y_buf, out_f16, x_elems);
    } catch (...) {
        return -3;
    }
    return 0;
}

}  // extern "C"
