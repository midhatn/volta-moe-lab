"""Idea 1: V100 W4A16 vs Blackwell Roofline Model & Exact W4A16 Packer/GEMM Helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    tflops: float
    hbm_gbps: float
    link_unidir_gbps: float

    @property
    def device_flop_per_byte_link(self) -> float:
        return (self.tflops * 1e12) / (self.link_unidir_gbps * 1e9)

    @property
    def device_flop_per_byte_hbm(self) -> float:
        return (self.tflops * 1e12) / (self.hbm_gbps * 1e9)


HARDWARE_SPECS: Dict[str, HardwareSpec] = {
    "GB300_NVFP4": HardwareSpec("GB300 (NVFP4, NVLink5)", tflops=15000.0, hbm_gbps=8000.0, link_unidir_gbps=900.0),
    "V100_2X_NV6_W4A16": HardwareSpec("2x V100-SXM2 OC (W4A16, NV6)", tflops=106.0, hbm_gbps=1088.0, link_unidir_gbps=145.4),
    "V100_8X_1BRICK_W4A16": HardwareSpec("8x V100-SXM2 (W4A16, 1-brick)", tflops=105.0, hbm_gbps=1075.0, link_unidir_gbps=25.0),
    "V100_PCIE_NVDRIVER_W4A16": HardwareSpec("V100 PCIe + nvdriver BAR1 (W4A16)", tflops=105.0, hbm_gbps=1040.0, link_unidir_gbps=12.0),
}


def expert_weight_bytes(hidden: int, intermediate: int, bits: float = 4.0, group_size: int = 128) -> int:
    """Bytes for one SwiGLU expert (gate, up, down): 3 * hidden * intermediate weights + FP16 scale/zero."""
    params = 3 * hidden * intermediate
    w_bytes = int(params * (bits / 8.0))
    if bits <= 8.0:
        num_groups = params // group_size
        w_bytes += num_groups * 4
    return w_bytes


def analyze_expert_overlap(
    hw: HardwareSpec,
    hidden: int = 4096,
    intermediate: int = 2048,
    tokens_list: List[int] | None = None,
    bits: float = 4.0,
    sustained_util: float = 0.75,
) -> List[dict]:
    """Compute wire transfer time vs compute time across token counts."""
    if tokens_list is None:
        tokens_list = [1, 32, 128, 512, 1024, 4096, 8192]
    w_bytes = expert_weight_bytes(hidden, intermediate, bits=bits)
    wire_us = (w_bytes / (hw.link_unidir_gbps * 1e9)) * 1e6
    hbm_read_us = (w_bytes / (hw.hbm_gbps * 1e9)) * 1e6
    eff_tflops = hw.tflops * sustained_util
    rows = []
    for t in tokens_list:
        flops = 6.0 * t * hidden * intermediate
        compute_us = (flops / (eff_tflops * 1e12)) * 1e6
        layer_floor_us = max(compute_us, hbm_read_us)
        rows.append({
            "hardware": hw.name,
            "tokens": t,
            "expert_mb": round(w_bytes / (1024 * 1024), 2),
            "wire_us": round(wire_us, 1),
            "hbm_read_us": round(hbm_read_us, 1),
            "compute_us": round(compute_us, 1),
            "overlap_ratio_compute_vs_wire": round(compute_us / wire_us, 2),
            "hides_copy": compute_us >= wire_us,
            "local_hbm_cheaper_than_copy": hbm_read_us < wire_us and t <= 64,
            "layer_floor_us": round(layer_floor_us, 1),
        })
    return rows


def pack_w4a16(weights_fp16, group_size: int = 128):
    """Pack [..., N, K] FP16 weights into uint32 [..., N, K//8] + FP16 scales/zeros [..., N, K//group_size]."""
    import torch

    assert weights_fp16.shape[-1] % group_size == 0
    assert weights_fp16.shape[-1] % 8 == 0
    prefix = weights_fp16.shape[:-2]
    N, K = weights_fp16.shape[-2], weights_fp16.shape[-1]
    ng = K // group_size

    w = weights_fp16.float().reshape(*prefix, N, ng, group_size)
    w_min = w.amin(dim=-1, keepdim=True)
    w_max = w.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / 15.0).clamp(min=1e-6)
    zero = (-w_min / scale).round().clamp(0.0, 15.0)
    q = (w / scale + zero).round().clamp(0, 15).to(torch.int32)

    q_flat = q.reshape(*prefix, N, K // 8, 8)
    packed = torch.zeros((*prefix, N, K // 8), dtype=torch.int32, device=weights_fp16.device)
    for j in range(8):
        packed |= (q_flat[..., j] & 0xF) << (4 * j)

    return packed, scale.squeeze(-1).to(torch.float16), zero.squeeze(-1).to(torch.float16)


def unpack_w4a16(packed_int32, scales_fp16, zeros_fp16, group_size: int = 128):
    """Inverse of pack_w4a16 for exact numerical reference checks."""
    import torch

    prefix = packed_int32.shape[:-2]
    N, k8 = packed_int32.shape[-2], packed_int32.shape[-1]
    K = k8 * 8
    ng = K // group_size

    nibbles = []
    for j in range(8):
        nibbles.append(((packed_int32 >> (4 * j)) & 0xF).to(torch.float16))
    q = torch.stack(nibbles, dim=-1).reshape(*prefix, N, ng, group_size)
    dq = (q - zeros_fp16.unsqueeze(-1)) * scales_fp16.unsqueeze(-1)
    return dq.reshape(*prefix, N, K)
