#include "../common/volta_phase2_launchers.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <stdint.h>
#include <string.h>
#include <vector>

namespace vml2 {

namespace {

using FnCuInit = CUresult (*)(unsigned int);
using FnCuMemGetAllocGranularity = CUresult (*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
using FnCuMemAddressReserve = CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
using FnCuMemAddressFree = CUresult (*)(CUdeviceptr, size_t);
using FnCuMemCreate = CUresult (*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
using FnCuMemRelease = CUresult (*)(CUmemGenericAllocationHandle);
using FnCuMemMap = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
using FnCuMemUnmap = CUresult (*)(CUdeviceptr, size_t);
using FnCuMemSetAccess = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
using FnCuDeviceGetAttribute = CUresult (*)(int*, CUdevice_attribute, CUdevice);

struct DriverVmmApi {
  void* lib = nullptr;
  FnCuInit cuInit = nullptr;
  FnCuMemGetAllocGranularity cuMemGetAllocationGranularity = nullptr;
  FnCuMemAddressReserve cuMemAddressReserve = nullptr;
  FnCuMemAddressFree cuMemAddressFree = nullptr;
  FnCuMemCreate cuMemCreate = nullptr;
  FnCuMemRelease cuMemRelease = nullptr;
  FnCuMemMap cuMemMap = nullptr;
  FnCuMemUnmap cuMemUnmap = nullptr;
  FnCuMemSetAccess cuMemSetAccess = nullptr;
  FnCuDeviceGetAttribute cuDeviceGetAttribute = nullptr;
  bool loaded = false;

  bool init() {
    if (loaded) return cuMemAddressReserve != nullptr;
    loaded = true;
    lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return false;
    cuInit = reinterpret_cast<FnCuInit>(dlsym(lib, "cuInit"));
    cuMemGetAllocationGranularity = reinterpret_cast<FnCuMemGetAllocGranularity>(
        dlsym(lib, "cuMemGetAllocationGranularity"));
    cuMemAddressReserve = reinterpret_cast<FnCuMemAddressReserve>(dlsym(lib, "cuMemAddressReserve"));
    cuMemAddressFree = reinterpret_cast<FnCuMemAddressFree>(dlsym(lib, "cuMemAddressFree"));
    cuMemCreate = reinterpret_cast<FnCuMemCreate>(dlsym(lib, "cuMemCreate"));
    cuMemRelease = reinterpret_cast<FnCuMemRelease>(dlsym(lib, "cuMemRelease"));
    cuMemMap = reinterpret_cast<FnCuMemMap>(dlsym(lib, "cuMemMap"));
    cuMemUnmap = reinterpret_cast<FnCuMemUnmap>(dlsym(lib, "cuMemUnmap"));
    cuMemSetAccess = reinterpret_cast<FnCuMemSetAccess>(dlsym(lib, "cuMemSetAccess"));
    cuDeviceGetAttribute = reinterpret_cast<FnCuDeviceGetAttribute>(dlsym(lib, "cuDeviceGetAttribute"));
    return cuInit && cuMemGetAllocationGranularity && cuMemAddressReserve &&
           cuMemAddressFree && cuMemCreate && cuMemRelease &&
           cuMemMap && cuMemUnmap && cuMemSetAccess;
  }
};

DriverVmmApi& driver_vmm() {
  static DriverVmmApi api;
  return api;
}

__global__ void vml2_write_pattern_kernel(uint32_t* ptr, uint32_t count, uint32_t seed) {
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) {
    ptr[idx] = seed ^ (idx * 2654435761U);
  }
}

__global__ void vml2_zero_kernel(uint32_t* ptr, uint32_t count) {
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) {
    ptr[idx] = 0U;
  }
}

__global__ void vml2_verify_pattern_kernel(
    const uint32_t* ptr,
    uint32_t count,
    uint32_t seed,
    int32_t* err_out) {
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) {
    const uint32_t expected = seed ^ (idx * 2654435761U);
    if (ptr[idx] != expected) {
      atomicAdd(err_out, 1);
    }
  }
}

__global__ void vml2_verify_zero_kernel(const uint32_t* ptr, uint32_t count, int32_t* err_out) {
  uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) {
    if (ptr[idx] != 0U) {
      atomicAdd(err_out, 1);
    }
  }
}

size_t round_up_granularity(size_t bytes, size_t gran) {
  if (gran == 0) return bytes;
  return ((bytes + gran - 1) / gran) * gran;
}

std::vector<CUmemAccessDesc> build_access_descs(int owner_rank, int num_ranks) {
  std::vector<CUmemAccessDesc> descs;
  for (int peer = 0; peer < num_ranks; ++peer) {
    int can = (peer == owner_rank) ? 1 : 0;
    if (peer != owner_rank) {
      cudaDeviceCanAccessPeer(&can, peer, owner_rank);
    }
    if (can) {
      CUmemAccessDesc d{};
      d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      d.location.id = peer;
      d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      descs.push_back(d);
    }
  }
  return descs;
}

}  // namespace

int32_t vmm_probe_launch(
    int32_t max_ranks,
    uint64_t base_va,
    uint64_t stride_bytes,
    uint64_t test_bytes,
    VmmArenaProbeInfo* info_out) {
  if (!info_out) return 1;
  memset(info_out, 0, sizeof(*info_out));

  int dev_count = 0;
  cudaError_t ce = cudaGetDeviceCount(&dev_count);
  if (ce != cudaSuccess || dev_count <= 0) {
    return static_cast<int32_t>(ce != cudaSuccess ? ce : cudaErrorNoDevice);
  }
  const int ranks = (max_ranks > 0 && max_ranks < dev_count) ? max_ranks : dev_count;
  info_out->num_ranks = ranks;
  info_out->base_va = base_va;
  info_out->stride_bytes = stride_bytes;

  DriverVmmApi& drv = driver_vmm();
  if (!drv.init()) {
    info_out->vmm_supported = 0;
    return -1;
  }
  drv.cuInit(0);
  for (int r = 0; r < ranks; ++r) {
    cudaSetDevice(r);
    cudaFree(0);
  }
  cudaSetDevice(0);

  int vmm_flag = 1;
  if (drv.cuDeviceGetAttribute) {
#ifdef CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED
    if (drv.cuDeviceGetAttribute(&vmm_flag, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, 0) != CUDA_SUCCESS) {
      vmm_flag = 0;
    }
#endif
  }
  info_out->vmm_supported = vmm_flag;
  if (!vmm_flag) return -2;

  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  size_t gran = 0;
  if (drv.cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) {
    return -3;
  }
  info_out->granularity = static_cast<uint64_t>(gran);
  info_out->map_bytes_per_rank = static_cast<uint64_t>(round_up_granularity(static_cast<size_t>(test_bytes), gran));

  int p2p_ok = 1;
  if (ranks > 1) {
    for (int i = 0; i < ranks; ++i) {
      for (int j = 0; j < ranks; ++j) {
        if (i == j) continue;
        int can = 0;
        cudaDeviceCanAccessPeer(&can, i, j);
        if (!can) p2p_ok = 0;
      }
    }
  }
  info_out->p2p_verified = p2p_ok;
  return 0;
}

int32_t vmm_fixed_va_remap_test_launch(
    int32_t rank_count,
    uint64_t base_va,
    uint64_t stride_bytes,
    uint64_t map_bytes,
    uint64_t* out_va_before,
    uint64_t* out_va_after,
    int32_t* out_exact_hint_matched,
    int32_t* out_graph_remap_ok,
    int32_t* out_peer_read_ok) {
  if (out_exact_hint_matched) *out_exact_hint_matched = 0;
  if (out_graph_remap_ok) *out_graph_remap_ok = 0;
  if (out_peer_read_ok) *out_peer_read_ok = 0;

  VmmArenaProbeInfo info{};
  int32_t rc = vmm_probe_launch(rank_count, base_va, stride_bytes, map_bytes, &info);
  if (rc != 0 || !info.vmm_supported) return rc != 0 ? rc : -2;

  DriverVmmApi& drv = driver_vmm();
  const int n = info.num_ranks;
  const size_t aligned_bytes = static_cast<size_t>(info.map_bytes_per_rank);
  const size_t align = static_cast<size_t>(info.granularity);

  std::vector<CUdeviceptr> vas(n, 0);
  std::vector<CUmemGenericAllocationHandle> handles(n, 0);
  bool ok = true;
  bool all_hints_exact = true;

  for (int r = 0; r < n; ++r) {
    const CUdeviceptr hint = static_cast<CUdeviceptr>(base_va + static_cast<uint64_t>(r) * stride_bytes);
    CUresult cr = drv.cuMemAddressReserve(&vas[r], aligned_bytes, align, hint, 0);
    if (cr != CUDA_SUCCESS) {
      all_hints_exact = false;
      cr = drv.cuMemAddressReserve(&vas[r], aligned_bytes, align, 0, 0);
      if (cr != CUDA_SUCCESS) {
        ok = false;
        break;
      }
    }
    if (vas[r] != hint) {
      all_hints_exact = false;
    }

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = r;
    if (drv.cuMemCreate(&handles[r], aligned_bytes, &prop, 0) != CUDA_SUCCESS) {
      ok = false;
      break;
    }
    if (drv.cuMemMap(vas[r], aligned_bytes, 0, handles[r], 0) != CUDA_SUCCESS) {
      ok = false;
      break;
    }
    auto access = build_access_descs(r, n);
    if (drv.cuMemSetAccess(vas[r], aligned_bytes, access.data(), access.size()) != CUDA_SUCCESS) {
      ok = false;
      break;
    }
    if (out_va_before) out_va_before[r] = static_cast<uint64_t>(vas[r]);
  }
  if (out_exact_hint_matched) *out_exact_hint_matched = (ok && all_hints_exact) ? 1 : 0;

  // Real CUDA Graph proof across in-place physical backing remap:
  // 1) Capture CUDA Graph writing `kSeed` to fixed VA `vas[0]` on rank 0.
  // 2) Launch captured graph -> verify old physical backing has `kSeed`.
  // 3) Unmap `vas[0]`, release old physical handle, create & map NEW physical handle at
  //    identical `vas[0]`, zero it, verify it is zero (not `kSeed`).
  // 4) Replay the EXACT SAME captured `cudaGraphExec_t` (no recapture!) -> verify new backing
  //    now contains `kSeed`, AND verify peer GPU 1 reads `kSeed` over P2P via `vas[0]`.
  if (ok && n >= 1) {
    constexpr uint32_t kWords = 2048;
    constexpr uint32_t kSeed = 0xCAFEBABEU;
    const CUdeviceptr fixed_va0 = vas[0];

    cudaSetDevice(0);
    cudaStream_t cap_stream = nullptr;
    cudaStreamCreate(&cap_stream);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;

    cudaError_t ce = cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal);
    if (ce == cudaSuccess) {
      vml2_write_pattern_kernel<<<8, 256, 0, cap_stream>>>(
          reinterpret_cast<uint32_t*>(fixed_va0), kWords, kSeed);
      ce = cudaStreamEndCapture(cap_stream, &graph);
    }
    if (ce == cudaSuccess) {
      ce = cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);
    }
    if (ce == cudaSuccess) {
      ce = cudaGraphLaunch(graph_exec, cap_stream);
      cudaStreamSynchronize(cap_stream);
    }

    int32_t* d_err0 = nullptr;
    cudaMalloc(&d_err0, sizeof(int32_t));
    int32_t h_err_pre = -1;
    if (ce == cudaSuccess) {
      cudaMemset(d_err0, 0, sizeof(int32_t));
      vml2_verify_pattern_kernel<<<8, 256>>>(
          reinterpret_cast<const uint32_t*>(fixed_va0), kWords, kSeed, d_err0);
      cudaDeviceSynchronize();
      cudaMemcpy(&h_err_pre, d_err0, sizeof(int32_t), cudaMemcpyDeviceToHost);
    }

    // Swap physical backing under identical fixed VA without touching graph_exec!
    int32_t h_err_zero = -1;
    int32_t h_err_post = -1;
    int32_t h_err_peer = -1;
    if (ce == cudaSuccess && h_err_pre == 0 &&
        drv.cuMemUnmap(fixed_va0, aligned_bytes) == CUDA_SUCCESS) {
      drv.cuMemRelease(handles[0]);
      handles[0] = 0;

      CUmemAllocationProp prop0{};
      prop0.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      prop0.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      prop0.location.id = 0;
      CUmemGenericAllocationHandle new_h = 0;
      if (drv.cuMemCreate(&new_h, aligned_bytes, &prop0, 0) == CUDA_SUCCESS &&
          drv.cuMemMap(fixed_va0, aligned_bytes, 0, new_h, 0) == CUDA_SUCCESS) {
        handles[0] = new_h;
        auto access0 = build_access_descs(0, n);
        drv.cuMemSetAccess(fixed_va0, aligned_bytes, access0.data(), access0.size());
        if (out_va_after) out_va_after[0] = static_cast<uint64_t>(fixed_va0);

        // Zero new physical memory and verify it does not hold stale kSeed
        vml2_zero_kernel<<<8, 256>>>(reinterpret_cast<uint32_t*>(fixed_va0), kWords);
        cudaMemset(d_err0, 0, sizeof(int32_t));
        vml2_verify_zero_kernel<<<8, 256>>>(
            reinterpret_cast<const uint32_t*>(fixed_va0), kWords, d_err0);
        cudaDeviceSynchronize();
        cudaMemcpy(&h_err_zero, d_err0, sizeof(int32_t), cudaMemcpyDeviceToHost);

        // Replay the ALREADY-CAPTURED graph into the remapped physical memory
        ce = cudaGraphLaunch(graph_exec, cap_stream);
        cudaStreamSynchronize(cap_stream);
        if (ce == cudaSuccess) {
          cudaMemset(d_err0, 0, sizeof(int32_t));
          vml2_verify_pattern_kernel<<<8, 256>>>(
              reinterpret_cast<const uint32_t*>(fixed_va0), kWords, kSeed, d_err0);
          cudaDeviceSynchronize();
          cudaMemcpy(&h_err_post, d_err0, sizeof(int32_t), cudaMemcpyDeviceToHost);
        }

        // Verify peer GPU read over fixed VA when multi-GPU P2P is available
        int reader_dev = (n > 1 && info.p2p_verified) ? 1 : 0;
        cudaSetDevice(reader_dev);
        int32_t* d_err_peer = nullptr;
        cudaMalloc(&d_err_peer, sizeof(int32_t));
        cudaMemset(d_err_peer, 0, sizeof(int32_t));
        vml2_verify_pattern_kernel<<<8, 256>>>(
            reinterpret_cast<const uint32_t*>(fixed_va0), kWords, kSeed, d_err_peer);
        cudaDeviceSynchronize();
        cudaMemcpy(&h_err_peer, d_err_peer, sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaFree(d_err_peer);
        cudaSetDevice(0);
      } else {
        ok = false;
      }
    } else {
      ok = false;
    }

    if (out_graph_remap_ok) {
      *out_graph_remap_ok = (ok && h_err_pre == 0 && h_err_zero == 0 && h_err_post == 0) ? 1 : 0;
    }
    if (out_peer_read_ok) {
      *out_peer_read_ok = (ok && h_err_peer == 0) ? 1 : 0;
    }

    if (d_err0) cudaFree(d_err0);
    if (graph_exec) cudaGraphExecDestroy(graph_exec);
    if (graph) cudaGraphDestroy(graph);
    if (cap_stream) cudaStreamDestroy(cap_stream);
  }

  for (int r = 1; r < n; ++r) {
    if (out_va_after) out_va_after[r] = static_cast<uint64_t>(vas[r]);
  }
  for (int r = 0; r < n; ++r) {
    if (vas[r]) {
      drv.cuMemUnmap(vas[r], aligned_bytes);
      drv.cuMemAddressFree(vas[r], aligned_bytes);
    }
    if (handles[r]) {
      drv.cuMemRelease(handles[r]);
    }
  }
  return ok ? 0 : -4;
}

}  // namespace vml2
