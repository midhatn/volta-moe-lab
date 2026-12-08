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

## Phase-2 Extrapolation Modules (Ideas 7–13, `phase2/`)

Built from architectural extrapolations of [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) and [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) onto Tesla V100 (`sm_70`), validated with **`0` spills across all 23 compiled `sm_70` kernels** (`ptxas -v` + `cuobjdump --dump-sass`):

| Idea | Native `sm_70` CUDA C++ (`phase2/csrc/`) | Python Runtime (`phase2/python/volta_phase2/`) | Live Dual-V100 Verified Outcome |
| :--- | :--- | :--- | :--- |
| **7. 1-CTA `expert_ptr_table` + LFU Shadow Pool** | `idea7_ptr_table/expert_ptr_table_patch.cu` (`kMaxInlineOps=32`, 24–26 regs) | `idea7_ptr_table_lfu.py` + `phase2/pr1669_v2_patch/` | `0` Copy-Engine traffic; `1Cat-vLLM#1672` equal-VRAM (`835.3 MiB`, `delta=+0.00 MiB`) **`3.41×`** `Decode_T1` / **`1.81×`** `Decode_T16` (`parity <= 0.000244`) |
| **8. Starvation-Bounded `CopyEngineGate`** | — | `idea8_copy_engine_gate.py` (`MAX_PEER_STREAK=4`, `120 s` guard) | 4×2 multi-thread stress (`0` violations) + 2×2 GPU stream contention (`waves=5`) |
| **9. Same-Process TP Fixed-VA CUDA VMM** | `idea9_vmm_tp/vmm_fixed_va_arena.cu`, `vmm_arena_probe.cu` | `idea9_same_process_vmm.py` (`VmmAddressLayout` TP2/4/8) | `vmm_supported=1`, `2 MiB` gran, `p2p_capable=1`, **`graph_remap_ok=1`**, **`peer_read_ok=1`** (`va_before == va_after`) |
| **10. `ZKV1` CPU + 80-SM Batched `GKV1-128L`** *(negative result on real FP16 KV)* | `idea10_kv_codec/gkv1_sm70_codec.cu` (128-lane GM rANS + GF(2) CRC32, 40 regs) | `idea10_kv_codec.py` (`Gkv1BatchSm70GpuCodec`, `MIN_GPU_BATCH_PAGES=128`) | Synthetic smooth-delta (`2.11×`): `1.08×–1.09×` D2H / `1.36×` H2D. **Real `Qwen3.5-9B` FP16 KV (`H=5.73/7.99 b`, `1.17×` Shannon ceil): `1.023×` ratio, `0.63×` D2H / `0.76×` H2D (slower — not recommended for FP16 KV)** |
| **11. Host-Filtered Prefill Ring + Neg-Ctrl** | — | `idea11_prefill_ring.py` (`run_gpu_3arm_verification`, `#1550` NegCtrl) | Live CUDA parity `0.000000`: **`RollingRing` (`9.46 ms`) = `1.60×` vs `Sync` (`15.15 ms`), `6.98×` vs `BlindNegCtrl` (`66.03 ms`)** |
| **12. Batched Last-Arriver Router + SASS Audit** | `idea12_sm70_micro/last_arriver_router_nc.cu` (`M=1..16`, `ld.global.nc`) | `idea12_sm70_audit.py` (`ptxas` + `cuobjdump` unit-clean auditor) | `0` spills / 23 kernels; `M=1/8/16 × 20` zero-memset parity `0.000000`, NC GEMV `err=0.000004` |
| **13. Graph-Quantum Scheduler + MultiMetricGate** | — | `idea13_graph_scheduler.py` (`simulate_discrete_event`, `1.5%` noise floor) | Zero-starvation discrete-event sim; rejects `<1.5%` noise and C1 or C8/TTFT regressions |

See [`phase2/README.md`](phase2/README.md) and [`phase2/IDEAS_TABLE.md`](phase2/IDEAS_TABLE.md) for build & test instructions.

---

## Offload, Memory & Peer-Cache Additions (PRs #3–#5)

| PR | Module(s) | Key Capability & Verified Outcome |
|---|---|---|
| **PR #3** | `python/volta_moe_lab/pinned_alloc.py`, `router_fusion.py`, `csrc/common/volta_sys_primitives.cuh`, `tests/test_pinned_and_router_fusion.py` | Exact `256 B`-aligned `cudaHostRegister` pinned slabs (`16.0 → 9.0 GiB`, **`−43.7%` locked host RAM**, `3.87×` faster alloc vs PyTorch pow2 pinning at equal H2D BW); bit-exact `BF16→FP16×2^e` fused `[router; shared_gate]` GEMM (`2.35×–4.33×`); bounded `%globaltimer` + `abort_flag` spin-wait watchdog (`+3.2 ns`, `0` spills across `24` `sm_70` kernels). |
| **PR #4** | `python/volta_moe_lab/disjoint_peer_cache.py`, `tests/test_disjoint_peer_cache.py` | `DisjointPeerExpertCache` (`peer_holds`, hybrid `replicate_top_k`) using `0%`-SM Copy Engine NVLink-6 DMA (`135.0 GB/s` unidir / `268.6 GB/s` bidir); on real `DeepSeek-V4.1-Flash` routes (`428.5M`): `L20 1.163×`, `L20→L35 1.177×`, `L42` hotspot `h=8` **`2.500×`** (`109.4 → 43.8 ms`, `−74.4%` PCIe). |
| **PR #5** | `python/volta_moe_lab/disjoint_peer_cache.py`, `tests/test_disjoint_peer_cache.py` | Pure-stdlib loop-aware dynamic compute-buffer split DP (`plan_physical_block_split()` / `evaluate_physical_block_split()`) and `plan_hybrid_expert_offload()` (`30/30` tests across Python 3.11/3.12, `ruff` `0` errors). |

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
├── python/volta_moe_lab/       # Typed ctypes bindings, Idea 1..6, Option 1/2, pinned_alloc, router_fusion & disjoint_peer_cache
├── scripts/
│   ├── setup_third_party.sh    # Optional local bridges (bin/vf link & static check)
│   ├── build_all.sh            # Compiles libvolta_moe.so, volta_silicon_probe, w4a16_wire_bench
│   ├── package_bundle.sh       # Packages portable source tarball into dist/
│   ├── run_tests.sh            # Full 10-stage GPU test & verification suite
│   ├── bench_all_ideas.py      # Microbenchmarks across Ideas 1–6
│   └── bench_options_1_and_2.py # Production Option 1 (Marlin Option A) & Option 2 (Hybrid Offload)
├── tests/                      # Per-idea & option test suite
└── phase2/                     # Phase-2 sm_70 suite (Ideas 7–13, 80-SM GKV1-128L, PR #1669 v2 patch)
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
