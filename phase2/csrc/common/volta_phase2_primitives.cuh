#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

// Volta (sm_70) PTX 6.0+ primitives & C-ABI structures for Phase-2 extensions.
// Uses only sm_70-supported PTX qualifiers (no sm_80/90/100+ L1::no_allocate or cp.async).

#ifdef __cplusplus
extern "C" {
#endif

// Per-expert device/UVA pointer table entry (64 bytes, 16-byte aligned).
typedef struct alignas(16) {
  uint64_t w1_ptr;
  uint64_t w1_scale_ptr;
  uint64_t w2_ptr;
  uint64_t w2_scale_ptr;
  uint64_t w1_zp_ptr;
  uint64_t w2_zp_ptr;
  uint32_t is_hbm;
  int32_t slot_id;
  uint64_t generation;
} Sm70ExpertPtrEntry;

// Compute-engine patch request queued after swap DMA event completes (80 bytes).
typedef struct alignas(16) {
  int32_t expert_id;
  int32_t slot_id;
  uint32_t new_is_hbm;
  uint32_t pad0;
  uint64_t w1_ptr;
  uint64_t w1_scale_ptr;
  uint64_t w2_ptr;
  uint64_t w2_scale_ptr;
  uint64_t w1_zp_ptr;
  uint64_t w2_zp_ptr;
  uint64_t generation;
  uint64_t pad1;
} Sm70PtrPatchOp;

// Fixed virtual address arena descriptor for same-process multi-GPU TP (48 bytes).
typedef struct {
  int32_t num_ranks;
  int32_t pad0;
  uint64_t base_va;
  uint64_t stride_bytes;
  uint64_t map_bytes_per_rank;
  uint64_t granularity;
  int32_t p2p_verified;
  int32_t vmm_supported;
} VmmArenaProbeInfo;

#ifdef __cplusplus
static_assert(sizeof(Sm70ExpertPtrEntry) == 64, "Sm70ExpertPtrEntry ABI size mismatch");
static_assert(sizeof(Sm70PtrPatchOp) == 80, "Sm70PtrPatchOp ABI size mismatch");
static_assert(sizeof(VmmArenaProbeInfo) == 48, "VmmArenaProbeInfo ABI size mismatch");
#endif

#ifdef __cplusplus
}
#endif

#if defined(__CUDACC__)

__device__ __forceinline__ uint32_t vml2_atom_global_acq_rel_gpu_add_u32(
    uint32_t* ptr,
    uint32_t val) {
#if __CUDA_ARCH__ >= 700
  uint32_t old;
  asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(ptr), "r"(val)
               : "memory");
  return old;
#else
  __threadfence();
  return atomicAdd(reinterpret_cast<unsigned int*>(ptr), static_cast<unsigned int>(val));
#endif
}

__device__ __forceinline__ void vml2_st_release_gpu_u32(uint32_t* ptr, uint32_t val) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
  __threadfence();
  *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ void vml2_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
  __threadfence_system();
  *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ uint32_t vml2_ld_acquire_sys_u32(const uint32_t* ptr) {
  uint32_t val = 0;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
  val = *reinterpret_cast<const volatile uint32_t*>(ptr);
  __threadfence_system();
#endif
  return val;
}

__device__ __forceinline__ uint4 vml2_ld128_nc(const uint4* ptr) {
  uint4 v;
#if __CUDA_ARCH__ >= 350
  asm("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
#else
  v = *ptr;
#endif
  return v;
}

__device__ __forceinline__ void vml2_st_cg_f32(float* ptr, float val) {
  asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(ptr), "f"(val) : "memory");
}

__device__ __forceinline__ float vml2_ld_cg_f32(const float* ptr) {
  float val = 0.0f;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(ptr) : "memory");
  return val;
}

#endif  // __CUDACC__
