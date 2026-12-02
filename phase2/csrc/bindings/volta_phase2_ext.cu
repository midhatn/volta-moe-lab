#include "../common/volta_phase2_launchers.h"

extern "C" {

int32_t vml2_get_abi_version(void) {
  return 20261204;
}

int32_t vml2_patch_expert_ptr_table(
    void* d_table,
    void* d_hbm_mask,
    int32_t num_experts,
    int32_t mask_words,
    const void* ops_host_or_dev,
    int32_t ops_are_device,
    int32_t num_ops,
    uintptr_t stream_handle) {
  return vml2::patch_expert_ptr_table_launch(
      reinterpret_cast<Sm70ExpertPtrEntry*>(d_table),
      reinterpret_cast<uint64_t*>(d_hbm_mask),
      num_experts,
      mask_words,
      reinterpret_cast<const Sm70PtrPatchOp*>(ops_host_or_dev),
      ops_are_device,
      num_ops,
      stream_handle);
}

int32_t vml2_verify_expert_ptr_table(
    const void* d_table,
    const void* d_hbm_mask,
    int32_t num_experts,
    int32_t mask_words,
    void* d_error_count,
    uintptr_t stream_handle) {
  return vml2::verify_expert_ptr_table_launch(
      reinterpret_cast<const Sm70ExpertPtrEntry*>(d_table),
      reinterpret_cast<const uint64_t*>(d_hbm_mask),
      num_experts,
      mask_words,
      reinterpret_cast<int32_t*>(d_error_count),
      stream_handle);
}

int32_t vml2_vmm_probe(
    int32_t max_ranks,
    uint64_t base_va,
    uint64_t stride_bytes,
    uint64_t test_bytes,
    VmmArenaProbeInfo* info_out) {
  return vml2::vmm_probe_launch(max_ranks, base_va, stride_bytes, test_bytes, info_out);
}

int32_t vml2_vmm_fixed_va_remap_test(
    int32_t rank_count,
    uint64_t base_va,
    uint64_t stride_bytes,
    uint64_t map_bytes,
    uint64_t* out_va_before,
    uint64_t* out_va_after,
    int32_t* out_exact_hint_matched,
    int32_t* out_graph_remap_ok,
    int32_t* out_peer_read_ok) {
  return vml2::vmm_fixed_va_remap_test_launch(
      rank_count, base_va, stride_bytes, map_bytes,
      out_va_before, out_va_after, out_exact_hint_matched,
      out_graph_remap_ok, out_peer_read_ok);
}

int32_t vml2_gkv1_pivot_delta_encode(
    const void* d_in,
    const void* d_pivots,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    void* d_planes_out,
    uintptr_t stream_handle) {
  return vml2::gkv1_pivot_delta_encode_launch(
      reinterpret_cast<const uint16_t*>(d_in),
      reinterpret_cast<const uint16_t*>(d_pivots),
      num_rows, num_cols, num_pivots,
      reinterpret_cast<uint8_t*>(d_planes_out),
      stream_handle);
}

int32_t vml2_gkv1_pivot_delta_decode(
    const void* d_planes_in,
    const void* d_pivots,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    void* d_out,
    uintptr_t stream_handle) {
  return vml2::gkv1_pivot_delta_decode_launch(
      reinterpret_cast<const uint8_t*>(d_planes_in),
      reinterpret_cast<const uint16_t*>(d_pivots),
      num_rows, num_cols, num_pivots,
      reinterpret_cast<uint16_t*>(d_out),
      stream_handle);
}

int32_t vml2_gkv1_ws_create(
    int32_t max_raw_bytes,
    int32_t num_lanes,
    void** out_ws) {
  return vml2::gkv1_ws_create_launch(
      max_raw_bytes,
      num_lanes,
      reinterpret_cast<vml2::Gkv1GpuWorkspace**>(out_ws));
}

int32_t vml2_gkv1_ws_destroy(void* ws) {
  return vml2::gkv1_ws_destroy_launch(reinterpret_cast<vml2::Gkv1GpuWorkspace*>(ws));
}

int32_t vml2_gkv1_encode_gpu(
    void* ws,
    const void* d_in,
    int32_t num_bytes,
    void* d_pkt_out,
    int32_t pkt_capacity,
    int32_t* h_pkt_len_out,
    uint32_t* h_crc_in_out,
    uintptr_t stream_handle) {
  return vml2::gkv1_encode_gpu_launch(
      reinterpret_cast<vml2::Gkv1GpuWorkspace*>(ws),
      reinterpret_cast<const uint8_t*>(d_in),
      num_bytes,
      reinterpret_cast<uint8_t*>(d_pkt_out),
      pkt_capacity,
      h_pkt_len_out,
      h_crc_in_out,
      stream_handle);
}

int32_t vml2_gkv1_decode_gpu(
    void* ws,
    const void* d_pkt_in,
    int32_t pkt_len,
    void* d_raw_out,
    int32_t raw_capacity,
    int32_t* h_raw_len_out,
    uint32_t* h_crc_out,
    uintptr_t stream_handle) {
  return vml2::gkv1_decode_gpu_launch(
      reinterpret_cast<vml2::Gkv1GpuWorkspace*>(ws),
      reinterpret_cast<const uint8_t*>(d_pkt_in),
      pkt_len,
      reinterpret_cast<uint8_t*>(d_raw_out),
      raw_capacity,
      h_raw_len_out,
      h_crc_out,
      stream_handle);
}

int32_t vml2_gkv1_crc32(
    const void* d_data,
    int32_t num_bytes,
    uint32_t* d_crc_out,
    uintptr_t stream_handle) {
  return vml2::gkv1_crc32_launch(
      reinterpret_cast<const uint8_t*>(d_data), num_bytes, d_crc_out, stream_handle);
}

int32_t vml2_gkv1_batch_ws_create(
    int32_t max_pages,
    int32_t max_raw_bytes_per_page,
    int32_t num_lanes,
    void** out_ws) {
  return vml2::gkv1_batch_ws_create_launch(
      max_pages,
      max_raw_bytes_per_page,
      num_lanes,
      reinterpret_cast<vml2::Gkv1BatchGpuWorkspace**>(out_ws));
}

int32_t vml2_gkv1_batch_ws_destroy(void* ws) {
  return vml2::gkv1_batch_ws_destroy_launch(reinterpret_cast<vml2::Gkv1BatchGpuWorkspace*>(ws));
}

int32_t vml2_gkv1_batch_encode_kv_gpu(
    void* ws,
    const void* d_kv_u16,
    int32_t num_pages,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    void* d_pivots_out,
    void* d_packed_out,
    int32_t packed_capacity,
    void* d_pkt_offs_out,
    void* d_pkt_lens_out,
    void* d_crcs_out,
    int32_t* h_total_packed_bytes_out,
    uintptr_t stream_handle) {
  return vml2::gkv1_batch_encode_kv_gpu_launch(
      reinterpret_cast<vml2::Gkv1BatchGpuWorkspace*>(ws),
      reinterpret_cast<const uint16_t*>(d_kv_u16),
      num_pages,
      num_rows,
      num_cols,
      num_pivots,
      reinterpret_cast<uint16_t*>(d_pivots_out),
      reinterpret_cast<uint8_t*>(d_packed_out),
      packed_capacity,
      reinterpret_cast<int32_t*>(d_pkt_offs_out),
      reinterpret_cast<int32_t*>(d_pkt_lens_out),
      reinterpret_cast<uint32_t*>(d_crcs_out),
      h_total_packed_bytes_out,
      stream_handle);
}

int32_t vml2_gkv1_batch_decode_kv_gpu(
    void* ws,
    const void* d_packed_in,
    const void* d_pkt_offs_in,
    const void* d_pkt_lens_in,
    const void* d_pivots_in,
    const void* d_expected_crcs_in,
    int32_t num_pages,
    int32_t num_rows,
    int32_t num_cols,
    int32_t num_pivots,
    void* d_kv_out,
    int32_t* h_crc_errors_out,
    uintptr_t stream_handle) {
  return vml2::gkv1_batch_decode_kv_gpu_launch(
      reinterpret_cast<vml2::Gkv1BatchGpuWorkspace*>(ws),
      reinterpret_cast<const uint8_t*>(d_packed_in),
      reinterpret_cast<const int32_t*>(d_pkt_offs_in),
      reinterpret_cast<const int32_t*>(d_pkt_lens_in),
      reinterpret_cast<const uint16_t*>(d_pivots_in),
      reinterpret_cast<const uint32_t*>(d_expected_crcs_in),
      num_pages,
      num_rows,
      num_cols,
      num_pivots,
      reinterpret_cast<uint16_t*>(d_kv_out),
      h_crc_errors_out,
      stream_handle);
}

int32_t vml2_last_arriver_gate_topk(
    const void* d_hidden,
    const void* d_gate_weight,
    const void* d_gate_bias,
    void* d_logits,
    void* d_barriers,
    void* d_topk_ids,
    void* d_topk_weights,
    int32_t batch_size,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    uintptr_t stream_handle) {
  return vml2::last_arriver_gate_topk_launch(
      reinterpret_cast<const half*>(d_hidden),
      reinterpret_cast<const half*>(d_gate_weight),
      reinterpret_cast<const float*>(d_gate_bias),
      reinterpret_cast<float*>(d_logits),
      reinterpret_cast<uint32_t*>(d_barriers),
      reinterpret_cast<int32_t*>(d_topk_ids),
      reinterpret_cast<float*>(d_topk_weights),
      batch_size,
      hidden_dim,
      num_experts,
      top_k,
      stream_handle);
}

int32_t vml2_w4a16_streaming_gemv(
    const void* d_a,
    const void* d_wq,
    const void* d_scales,
    void* d_out,
    int32_t out_features,
    int32_t in_features,
    int32_t group_size,
    int32_t use_nc_cache,
    uintptr_t stream_handle) {
  return vml2::w4a16_streaming_gemv_launch(
      reinterpret_cast<const half*>(d_a),
      reinterpret_cast<const uint32_t*>(d_wq),
      reinterpret_cast<const half*>(d_scales),
      reinterpret_cast<half*>(d_out),
      out_features,
      in_features,
      group_size,
      use_nc_cache,
      stream_handle);
}

}  // extern "C"
