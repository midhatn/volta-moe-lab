"""Idea 3: Cross-Layer Shared Foreign Slots (Double-Buffered shared_banks, CUDA Graph Safe)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .idea1_roofline import expert_weight_bytes
from .native_lib import VML_MAX_FOREIGN_SLOTS, VoltaMoeNative


@dataclass
class ForeignSlotBudgetReport:
    num_layers: int
    slots_per_rank: int
    expert_mb: float
    per_layer_resident_mb: float
    shared_banks_2_mb: float
    vram_saved_mb: float
    vram_savings_ratio: float


def compute_vram_savings(
    num_layers: int = 43,
    slots_per_rank: int = 2,
    hidden: int = 4096,
    intermediate: int = 2048,
    bits: float = 4.0,
    num_banks: int = 2,
) -> ForeignSlotBudgetReport:
    """Compare per-layer permanent EPLB copies vs double-buffered shared_banks on 16 GB V100."""
    exp_mb = expert_weight_bytes(hidden, intermediate, bits=bits) / (1024 * 1024)
    per_layer = num_layers * slots_per_rank * exp_mb
    shared = num_banks * slots_per_rank * exp_mb
    return ForeignSlotBudgetReport(
        num_layers=num_layers,
        slots_per_rank=slots_per_rank,
        expert_mb=round(exp_mb, 2),
        per_layer_resident_mb=round(per_layer, 2),
        shared_banks_2_mb=round(shared, 2),
        vram_saved_mb=round(per_layer - shared, 2),
        vram_savings_ratio=round(per_layer / max(shared, 1e-6), 2),
    )


class SharedForeignSlotPool:
    """Allocates fixed-address double-buffered foreign slots shared across all MoE layers.

    Because addresses never change across layers or forward steps, tensors remain
    100% compatible with P2P peer registration and CUDA Graphs.
    """

    def __init__(
        self,
        device_id: int,
        num_slots: int,
        N: int,
        K: int,
        group_size: int = 128,
        num_banks: int = 2,
        native: VoltaMoeNative | None = None,
    ) -> None:
        import torch

        assert num_banks >= 2, "Use at least 2 banks to avoid inter-layer write/read hazards"
        assert 1 <= num_slots <= VML_MAX_FOREIGN_SLOTS
        self.device = torch.device(f"cuda:{device_id}")
        self.num_slots = num_slots
        self.num_banks = num_banks
        self.N = N
        self.K = K
        self.group_size = group_size
        self.native = native

        self.wq_banks = [
            torch.empty((num_slots, N, K // 8), dtype=torch.int32, device=self.device)
            for _ in range(num_banks)
        ]
        self.scale_banks = [
            torch.empty((num_slots, N, K // group_size), dtype=torch.float16, device=self.device)
            for _ in range(num_banks)
        ]
        self.zero_banks = [
            torch.empty((num_slots, N, K // group_size), dtype=torch.float16, device=self.device)
            for _ in range(num_banks)
        ]
        self.ready_flags_banks = [
            torch.zeros((num_slots,), dtype=torch.int32, device=self.device)
            for _ in range(num_banks)
        ]
        self.tile_counters_banks = [
            torch.zeros((1 + VML_MAX_FOREIGN_SLOTS,), dtype=torch.int32, device=self.device)
            for _ in range(num_banks)
        ]
        self.last_epoch_per_bank: Dict[int, int] = {b: 0 for b in range(num_banks)}

    def bank_index(self, layer_id: int) -> int:
        return layer_id % self.num_banks

    def acquire_bank_for_layer(self, layer_id: int, step_epoch: int, stream=None) -> tuple[int, dict]:
        """Prepare bank (layer_id % num_banks) on GPU without host synchronization."""
        b = self.bank_index(layer_id)
        prev_guard = self.last_epoch_per_bank[b]
        if self.native is not None:
            self.native.prepare_shared_slot_bank(
                bank_ready_flags=self.ready_flags_banks[b],
                tile_work_counters=self.tile_counters_banks[b],
                num_slots=self.num_slots,
                prev_epoch_guard=prev_guard,
                stream=stream,
            )
        else:
            self.tile_counters_banks[b].zero_()
        self.last_epoch_per_bank[b] = step_epoch
        return b, {
            "wq": self.wq_banks[b],
            "scales": self.scale_banks[b],
            "zeros": self.zero_banks[b],
            "ready_flags": self.ready_flags_banks[b],
            "tile_counters": self.tile_counters_banks[b],
        }

    def memory_footprint_bytes(self) -> int:
        total = 0
        for b in range(self.num_banks):
            for t in (
                self.wq_banks[b],
                self.scale_banks[b],
                self.zero_banks[b],
                self.ready_flags_banks[b],
                self.tile_counters_banks[b],
            ):
                total += int(t.numel() * t.element_size())
        return total
