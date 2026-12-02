# Volta MoE Lab — Multi-V100 Fused Load Balancing & Inference Suite

Kernel, runtime, and load-balancing suite for **multi-V100 (`sm_70` GV100) Mixture-of-Experts (MoE) inference and training**. Targets **2× Tesla V100-SXM2-16GB (NVLink 2.0 NV6)** and **8× Tesla V100-SXM2 (Hybrid Cube-Mesh or PCIe + `nvdriver` BAR1 P2P)**.

---

## Architecture: 3-Layer Volta Software/Hardware Stack

| Layer | Component | Role |
| :--- | :--- | :--- |
| **1. Driver & Hardware Control** | NVIDIA R580+ (optional `v100-unlock-exp`) or [`QuixiAI/nvdriver`](https://github.com/QuixiAI/nvdriver) | Manages HBM2/GPC clocks, ECC state, and P2P/BAR1 access (including Dynamic BAR1 P2P on PCIe V100 boards via `nvdriver`). |
| **2. CUDA 13 Compatibility** *(optional)* | [`nbald/volta-forever`](https://github.com/nbald/volta-forever) | Intercepts `libcuda.so.1`, retargets PTX / `sm_75` / select `sm_80` kernels down to `sm_70`, and runs CUDA 13+ Python/PyTorch stacks cleanly on Volta. |
| **3. Native Volta (`sm_70`) Silicon** | 80 SMs, FP16 `hmma.884` Tensor Cores (125 TFLOPS peak), Independent Thread Scheduling, `.sys`-scope PTX memory ordering | Compiled directly via `-arch=sm_70` into `build/libvolta_moe.so`, `build/volta_silicon_probe`, and `build/w4a16_wire_bench`, alongside `1Cat-vLLM`'s `sm70_marlin` kernels. |

---

## Modules (Ideas 1–6)

| Idea | Native `sm_70` CUDA C++ (`csrc/`) | Python Runtime (`python/volta_moe_lab/`) | Test (`tests/`) |
| :--- | :--- | :--- | :--- |
| **1. W4A16 Roofline & Wire-vs-Compute** | `idea1_roofline_w4a16/` (`volta_w4a16_grouped_gemm_fp16`, `volta_swiglu_fp16`, `w4a16_wire_bench`) | `idea1_roofline.py` (GB300 vs V100 NV6/1-brick/PCIe roofline model + W4A16 packer) | `test_idea1_w4a16_roofline.py` |
| **2. Volta Mini-MegaMoE** | `idea2_mini_megamoe/` (on-GPU LLEP planner, Option A dual-stream `.sys` overlap, Option B persistent split-SM megakernel) | `idea2_mini_megamoe.py` (Dual-Stream + Persistent Split-SM wrappers + exact PyTorch parity ref) | `test_idea2_mini_megamoe.py` |
| **3. Cross-Layer Shared Foreign Slots** | `idea3_shared_foreign_slots/` (`shared_banks` double-buffered static P2P slot pool, CUDA Graph safe) | `idea3_foreign_slots.py` (`SharedForeignSlotPool`, VRAM savings calculator, CUDA Graph helper) | `test_idea3_foreign_slots.py` |
| **4. 1-Hop & 2-Step Relay (No Multicast)** | `idea4_topology_relay/` (topology-masked 1-hop & binomial 2-step P2P relay broadcast) | `idea4_topology_relay.py` (`TopologyPlanner` + 2×/8× V100 simulation) | `test_idea4_topology_relay.py` |
| **5. Decode P2P AR, Hybrid TP/EP & EasyBalance** | `idea5_decode_p2p_ar/` (`1shot`/`2shot` FP16 P2P AllReduce + `hot_tp`/`cold_ep` partition) | `idea5_decode_hybrid.py` (`VoltaP2PAllReduce`, `HybridHotTPColdEPMoE`, `EasyBalanceScheduler`) | `test_idea5_decode_hybrid.py` |
| **6. Hybrid `vf` Control Plane + `sm_70` Leaf Stack** | Integrates `build/libvolta_moe.so` & `1Cat-vLLM` `sm70_marlin` | `idea6_hybrid_stack.py`, `marlin_megamoe.py`, `option2_hybrid_offload.py` | `test_idea6_vf_stack_bridge.py`, `test_option1_marlin_optionA.py`, `test_option2_hybrid_offload.py` |

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the mathematical roofline analysis and [`BENCHMARKS.md`](BENCHMARKS.md) for measured `2× Tesla V100-SXM2-16GB NV6` verification results.

---

## Repository Layout

```text
volta-moe-lab/
├── README.md
├── ARCHITECTURE.md
├── BENCHMARKS.md               # Measured verification & A/B benchmark results
├── env/
│   ├── volta_env.sh            # Portable env setup (auto-detects CUDA_HOME, VF_BIN, PYTHONPATH)
│   ├── 2x_v100_nv6.yaml        # 2x Tesla V100-SXM2 NV6 topology profile
│   ├── 8x_v100_sxm2.yaml       # 8x Tesla V100 Hybrid Cube-Mesh (+ PCIe+nvdriver override) profile
│   └── detect_stack.py         # Static & runtime stack verifier
├── csrc/                       # Native sm_70 CUDA C++ kernels + C-ABI Makefile
├── python/volta_moe_lab/       # Typed ctypes bindings + Idea 1..6 & Option 1/2 modules
├── scripts/
│   ├── setup_third_party.sh    # Optional local bridges (bin/vf link & static check)
│   ├── build_all.sh            # Compiles libvolta_moe.so, volta_silicon_probe, w4a16_wire_bench
│   ├── package_bundle.sh       # Packages portable source tarball into dist/
│   ├── run_tests.sh            # Full 10-stage GPU test & verification suite
│   ├── bench_all_ideas.py      # Microbenchmarks across Ideas 1–6
│   └── bench_options_1_and_2.py # Production Option 1 (Marlin Option A) & Option 2 (Hybrid Offload)
└── tests/                      # Per-idea & option test suite
```

---

## Quick Start

```bash
# 1. Configure environment (optionally override CUDA_HOME, PYTHON_BIN, VF_BIN)
source env/volta_env.sh

# 2. Build native sm_70 library & probes
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" ./scripts/build_all.sh

# 3. Run full test suite
./scripts/run_tests.sh

# 4. Run benchmarks
python3 scripts/bench_all_ideas.py
python3 scripts/bench_options_1_and_2.py
```

Or run individual checks directly:

```bash
./build/volta_silicon_probe
./build/w4a16_wire_bench
PYTHONPATH=python python3 tests/test_idea2_mini_megamoe.py
```

Optional environment variables:
- `CUDA_HOME` (or `CUDA129_HOME`): path to CUDA toolkit with `sm_70` `nvcc` support (default `/usr/local/cuda`).
- `PYTHON_BIN`: Python interpreter (defaults to `python3` in `PATH`).
- `VF_BIN` / `CU13_PYTHON`: path to `volta-forever` `vf` wrapper and a CUDA 13+ Python venv for hybrid control-plane tests.
- `VOLTA_DS4_PROFILE_DIR` / `VOLTA_QWEN38_PROFILE_DIR`: optional directories containing real MoE routing traces (`expert-profile.bin` / `native_experts.txt`); deterministic Zipf synthetic profiles are used automatically when unset.
