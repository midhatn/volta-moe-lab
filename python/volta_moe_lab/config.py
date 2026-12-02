"""Topology and hardware profile loader for 2x V100-SXM2 NV6 and 8x V100-SXM2 Hybrid Cube-Mesh."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from .native_lib import TopologyConfigC, VML_MAX_RANKS

ENV_DIR = Path(__file__).resolve().parents[2] / "env"


def _parse_scalar(val: str):
    v = val.strip()
    if not v:
        return ""
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        return v[1:-1]
    if v.lower() == "true":
        return True
    if v.lower() == "false":
        return False
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(x) for x in inner.split(",")]
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def _fallback_yaml_load(text: str) -> dict:
    """Minimal dependency-free YAML parser covering env/*.yaml even without PyYAML."""
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    current_list_key: str | None = None

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if stripped.startswith("- "):
            item = _parse_scalar(stripped[2:])
            parent = stack[-1][1]
            if current_list_key and current_list_key in parent and isinstance(parent[current_list_key], list):
                parent[current_list_key].append(item)
            continue

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if ":" in stripped:
            k_raw, v_raw = stripped.split(":", 1)
            k = _parse_scalar(k_raw)
            v_str = v_raw.strip()
            if not v_str:
                parent[k] = {}
                current_list_key = None
                stack.append((indent, parent[k]))
            else:
                parent[k] = _parse_scalar(v_str)
                current_list_key = None

    return root


def _load_yaml(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore
        return yaml.safe_load(text)
    except ImportError:
        data = _fallback_yaml_load(text)
        lines = text.splitlines()
        for idx, raw in enumerate(lines):
            stripped = raw.split("#", 1)[0].strip()
            if stripped.endswith(":") and idx + 1 < len(lines):
                nxt = lines[idx + 1].split("#", 1)[0].strip()
                if nxt.startswith("- "):
                    k = _parse_scalar(stripped[:-1])
                    items = []
                    j = idx + 1
                    while j < len(lines):
                        ns = lines[j].split("#", 1)[0].strip()
                        if not ns:
                            j += 1
                            continue
                        if ns.startswith("- "):
                            items.append(_parse_scalar(ns[2:]))
                            j += 1
                        else:
                            break
                    data[k] = items
        return data


@dataclass
class LabTopologyConfig:
    profile_name: str
    world_size: int
    gpu_arch: str
    vram_gb_per_gpu: int
    sm_count: int
    interconnect: str
    hbm_gbps: List[float]
    fp16_tflops: List[float]
    adjacency_1hop: Dict[int, List[int]]
    max_relay_hops: int = 1
    shared_foreign_slots: int = 2
    num_banks: int = 2
    min_spill_tokens: int = 128
    capacity_factor: float = 1.15
    comm_sms: int = 8
    default_prefill_strategy: str = "mini_megamoe_w4a16"
    default_decode_strategy: str = "tp2_p2p_custom_allreduce"
    raw: dict = field(default_factory=dict)

    def to_c_struct(self) -> TopologyConfigC:
        cfg = TopologyConfigC()
        cfg.world_size = self.world_size
        cfg.max_relay_hops = self.max_relay_hops
        for r in range(VML_MAX_RANKS):
            mask = 0
            for nbr in self.adjacency_1hop.get(r, []):
                if 0 <= int(nbr) < VML_MAX_RANKS:
                    mask |= 1 << int(nbr)
            cfg.neighbor_mask[r] = mask
        return cfg


def load_topology_config(profile: str | Path = "2x_v100_nv6") -> LabTopologyConfig:
    if isinstance(profile, Path) or str(profile).endswith(".yaml"):
        path = Path(profile)
    elif profile == "2x_v100_nv6":
        path = ENV_DIR / "2x_v100_nv6.yaml"
    elif profile == "8x_v100_sxm2":
        path = ENV_DIR / "8x_v100_sxm2.yaml"
    else:
        candidate = ENV_DIR / f"{profile}.yaml"
        if candidate.is_file():
            path = candidate
        else:
            raise ValueError(f"Unknown topology profile: {profile}")

    raw = _load_yaml(path)
    adj_raw = raw.get("adjacency_1hop", {})
    adj = {int(k): [int(x) for x in v] for k, v in adj_raw.items()}
    return LabTopologyConfig(
        profile_name=str(raw.get("profile_name") or raw.get("machine_name", path.stem)),
        world_size=int(raw["world_size"]),
        gpu_arch=str(raw["gpu_arch"]),
        vram_gb_per_gpu=int(raw["vram_gb_per_gpu"]),
        sm_count=int(raw["sm_count"]),
        interconnect=str(raw["interconnect"]),
        hbm_gbps=[float(x) for x in raw["hbm_gbps"]],
        fp16_tflops=[float(x) for x in raw["fp16_tflops"]],
        adjacency_1hop=adj,
        max_relay_hops=int(raw.get("max_relay_hops", 1)),
        shared_foreign_slots=int(raw.get("shared_foreign_slots", 2)),
        num_banks=int(raw.get("num_banks", 2)),
        min_spill_tokens=int(raw.get("min_spill_tokens", 128)),
        capacity_factor=float(raw.get("capacity_factor", 1.15)),
        comm_sms=int(raw.get("comm_sms", 8)),
        default_prefill_strategy=str(raw.get("default_prefill_strategy", "mini_megamoe_w4a16")),
        default_decode_strategy=str(raw.get("default_decode_strategy", "tp2_p2p_custom_allreduce")),
        raw=raw,
    )
