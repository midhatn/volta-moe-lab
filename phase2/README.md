# Volta Phase-2 Extrapolation Lab (`sm_70` / `volta-forever` / `nvdriver`)

Self-contained CUDA (`-arch=sm_70`) kernels, Python orchestration modules, PR `#1669` v2 LFU + `CopyEngineGate` integration patch, and live A/B benchmark suites extrapolating systems techniques from [`tobi/dgx-station-autoresearch`](https://github.com/tobi/dgx-station-autoresearch) and [`NVIDIA/hyperflare-inference`](https://github.com/NVIDIA/hyperflare-inference) onto NVIDIA Tesla V100 (`sm_70`, dual NVLink 2.0 NV6 and 8-GPU SXM2/PCIe topologies).

## Implemented Prototypes & Verified Dual Tesla V100-SXM2-16GB Results (Ideas 7–13)

All **23 compiled `sm_70` kernels** in `libvolta_phase2.so` pass static `ptxas -v` + `cuobjdump --dump-sass` auditing with **`0` stack bytes, `0` spill bytes, and `0` SASS `STL`/`LDL` ops**.

| ID | Component | Source Inspiration | Live Dual-V100 Measured Result |
| :--- | :--- | :--- | :--- |
| **Idea 7** | 1-CTA Compute-Engine `expert_ptr_table` Patching + LFU Shadow Pool | `autoresearch` (`ds_patch_expert_tables`, `#48`, `ExpertHotSwap.tla`) | `E=384` multi-chunk 1-CTA patch (`24–26` regs, `0` spills, `0` Copy-Engine traffic); `1Cat-vLLM` PR `#1669` v2 equal-VRAM (`835.3 MiB`, `delta=+0.00 MiB`) **`3.41×`** `Decode_T1` / **`1.81×`** `Decode_T16` (`parity <= 0.000244`) |
| **Idea 8** | Bounded `CopyEngineGate` (Peer-Copy vs Host-Offload Arbitration) | `hyperflare` (`helios/src/offload/copy_gate.rs`) | 4×2 multi-thread stress (`max_streak <= 4`, `0` violations) + 2×2 GPU stream contention (`peer_dma=24`, `offload_dma=12`, `waves=5`) |
| **Idea 9** | Same-Process TP via Fixed-VA CUDA VMM Arenas (`cuMemCreate`/`cuMemMap`) | `hyperflare` (`docs/same-process-tp.md`) | `vmm_supported=1`, `granularity=2 MiB`, `p2p_capable=1`, **`graph_remap_ok=1`**, **`peer_read_ok=1`** (`va_before == va_after` without recapturing `cudaGraphExec_t`) |
| **Idea 10** | Lossless KV Compression (`ZKV1` CPU + 80-SM Batched `GKV1-128L` rANS) | `hyperflare` (`docs/prefix-cache-offload.md`, `gpu_codec.rs`) | `40` regs / `0` spills; `2.11×` ratio, bit-exact `GPU↔CPU` cross-codec + parallel GF(2) CRC32; `16.8 MB` (`256×64 KiB`): **`15.4 GB/s` enc / `24.2 GB/s` dec**, **`1.08×` D2H**, **`1.36×` H2D** (`1.20×` roundtrip vs raw PCIe Gen3; auto-threshold `>= 128` pages) |
| **Idea 11** | Host-Filtered Multi-Bank Prefill Ring + Dead-Layer Skip & Neg-Ctrl | `autoresearch` (`Campaign #469`, `#1550` negative control) | Live 3-arm CUDA FP16 parity `0.000000`: **`RollingRing` (`9.46 ms`) = `1.60×` vs `Sync` (`15.15 ms`) and `6.98×` vs `BlindNegCtrl` (`66.03 ms`)** |
| **Idea 12** | `sm_70` Batched Last-Arriver Router, `ld.global.nc`, & SASS Audit | `autoresearch` (`ds_megakernel.cu`, `#43/#52`, `sm103_static_audit`) | `0` spills / 23 kernels; batched `M=1/8/16 × 20` zero-memset `max_w_err=0.000000`; NC GEMV parity `0.000004`, `group_size % 32` guard |
| **Idea 13** | Nonpreemptible Graph-Quantum Scheduler + Multi-Metric Gate | `hyperflare` (`scheduling-theory.md`) + `autoresearch` governance note | Discrete-event zero-starvation sim + `MultiMetricGate` (`1.5%` noise floor; rejects single-metric C1 or C8/TTFT regressions) |

See [IDEAS_TABLE.md](IDEAS_TABLE.md) for the full technical matrix and `pr1669_v2_patch/` for the `1Cat-vLLM` PR `#1669` v2 unified patch (`pr1669_v2_lfu_copygate.patch`) and live A/B benchmark harness (`bench_pr1669_v1_vs_v2_ab.py`).

## Quick Build & Test

```bash
source env/volta_phase2_env.sh
./scripts/build_phase2.sh
./scripts/run_phase2_tests_later.sh
PYTHONPATH=python python3 scripts/bench_phase2_ideas.py
```

Pure-CPU unit tests in `tests/` also run standalone anywhere Python is installed (`PYTHONPATH=python python3 tests/test_idea7_ptr_table_lfu.py`).
