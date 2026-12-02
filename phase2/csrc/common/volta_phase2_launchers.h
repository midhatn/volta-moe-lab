#pragma once

#include <stddef.h>
#include <stdint.h>
#include "volta_phase2_primitives.cuh"

namespace vml2 {

struct Gkv1GpuWorkspace;
struct Gkv1BatchGpuWorkspace;

int32_t patch_expert_ptr_table_launch(
    Sm70ExpertPtrEntry* d_table,
    uint64_t* d_hbm_mask,
    int32_t num_experts,
    int32_t mask_words,
    const Sm70PtrPatchOp* ops_host_or_dev,
    int32_t ops_are_device,
    int32_t num_ops,
    uintptr_t stream_handle);

int32_t verify_expert_ptr_table_launch(
    const Sm70ExpertPtrEntry* d_table,
    const uint64_t* d_hbm_mask,
    int32_t num_experts,
    int32_t mask_words,
    int32_t* d_error_count,
    uintptr_t stream_handle);

int32_t vmm_probe_launch(
    int32_t max_ranks,
    uint64_t base_va,
    uint64_t stride_bytes,
    uint64_t test_bytes,
    VmmArenaProbeInfo* info_out);

int32_t vmm_fixed_va_remap_test_launch(
    int32_t rank_count,
    uint64_t base_va,
    uint64_t stride_bytes,
    uint64_t map_bytes,
    uint64_t* out_va_before,
    uint64_t* out_va_after,
    int32_t* out_exact_hint_matched,
    int32_t* out_graph_remap_ok,
    int32_t* out_peer_read_ok);

int32_t gkv1_pivot_delta_encode_launch(
    const uint16_t* d_in,
    const uint16_t* d_pivots,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    uint8_t* d_planes_out,  // [hi_bytes (N), lo_bytes (N)] matching Python pivot_delta_encode_u16
    uintptr_t stream_handle);

int32_t gkv1_pivot_delta_decode_launch(
    const uint8_t* d_planes_in,
    const uint16_t* d_pivots,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    uint16_t* d_out,
    uintptr_t stream_handle);

int32_t gkv1_ws_create_launch(
    int32_t max_raw_bytes,
    int32_t num_lanes,
    Gkv1GpuWorkspace** out_ws);

int32_t gkv1_ws_destroy_launch(Gkv1GpuWorkspace* ws);

int32_t gkv1_encode_gpu_launch(
    Gkv1GpuWorkspace* ws,
    const uint8_t* d_in,
    int32_t num_bytes,
    uint8_t* d_pkt_out,
    int32_t pkt_capacity,
    int32_t* h_pkt_len_out,
    uint32_t* h_crc_in_out,
    uintptr_t stream_handle);

int32_t gkv1_decode_gpu_launch(
    Gkv1GpuWorkspace* ws,
    const uint8_t* d_pkt_in,
    int32_t pkt_len,
    uint8_t* d_raw_out,
    int32_t raw_capacity,
    int32_t* h_raw_len_out,
    uint32_t* h_crc_out,
    uintptr_t stream_handle);

int32_t gkv1_crc32_launch(
    const uint8_t* d_data,
    int32_t num_bytes,
    uint32_t* d_crc_out,
    uintptr_t stream_handle);

int32_t gkv1_batch_ws_create_launch(
    int32_t max_pages,
    int32_t max_raw_bytes_per_page,
    int32_t num_lanes,
    Gkv1BatchGpuWorkspace** out_ws);

int32_t gkv1_batch_ws_destroy_launch(Gkv1BatchGpuWorkspace* ws);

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
    uintptr_t stream_handle);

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
    uintptr_t stream_handle);

int32_t last_arriver_gate_topk_launch(
    const half* d_hidden,       // [batch_size, hidden_dim]
    const half* d_gate_weight,  // [num_experts, hidden_dim]
    const float* d_gate_bias,   // [num_experts] or nullptr
    float* d_logits,            // [batch_size, num_experts]
    uint32_t* d_barriers,       // [batch_size]
    int32_t* d_topk_ids,        // [batch_size, top_k]
    float* d_topk_weights,      // [batch_size, top_k]
    int32_t batch_size,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    uintptr_t stream_handle);

int32_t w4a16_streaming_gemv_launch(
    const half* d_a,
    const uint32_t* d_wq,
    const half* d_scales,
    half* d_out,
    int32_t out_features,
    int32_t in_features,
    int32_t group_size,
    int32_t use_nc_cache,
    uintptr_t stream_handle);

}  // namespace vml2
