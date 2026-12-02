#include "../common/volta_phase2_launchers.h"

#include <inttypes.h>
#include <stdio.h>
#include <vector>

int main() {
  constexpr int kMaxRanks = 8;
  constexpr uint64_t kLinuxBase = 0x080000000000ULL;
  constexpr uint64_t kStride = (1ULL << 40);  // 1 TiB per rank (Hyperflare layout)
  constexpr uint64_t kTestBytes = 2ULL * 1024ULL * 1024ULL;

  VmmArenaProbeInfo info{};
  int32_t rc = vml2::vmm_probe_launch(kMaxRanks, kLinuxBase, kStride, kTestBytes, &info);
  printf(
      "VMM Probe: rc=%d ranks=%d vmm_supported=%d granularity=%" PRIu64 " map_bytes=%" PRIu64 " p2p_capable=%d\n",
      rc,
      info.num_ranks,
      info.vmm_supported,
      info.granularity,
      info.map_bytes_per_rank,
      info.p2p_verified);
  if (rc != 0 || !info.vmm_supported) {
    return 1;
  }

  std::vector<uint64_t> va_before(info.num_ranks, 0);
  std::vector<uint64_t> va_after(info.num_ranks, 0);
  int32_t exact_hint_matched = 0;
  int32_t graph_remap_ok = 0;
  int32_t peer_read_ok = 0;
  rc = vml2::vmm_fixed_va_remap_test_launch(
      info.num_ranks,
      kLinuxBase,
      kStride,
      info.map_bytes_per_rank,
      va_before.data(),
      va_after.data(),
      &exact_hint_matched,
      &graph_remap_ok,
      &peer_read_ok);
  printf(
      "VMM Fixed-VA CUDA-Graph Remap Test: rc=%d exact_hint_matched=%d graph_remap_ok=%d peer_read_ok=%d\n",
      rc, exact_hint_matched, graph_remap_ok, peer_read_ok);
  for (int r = 0; r < info.num_ranks; ++r) {
    printf("  rank %d: before=0x%012" PRIx64 " after=0x%012" PRIx64 "\n", r, va_before[r], va_after[r]);
  }
  return (rc == 0 && graph_remap_ok == 1 && peer_read_ok == 1) ? 0 : 2;
}
