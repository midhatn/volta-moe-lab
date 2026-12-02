# Volta MoE Lab — Measured Verification & Benchmark Report

**Test System:** `2× Tesla V100-SXM2-16GB` (`NVLink 2.0 NV6`, `1147/1174 MHz` HBM2, `1530 MHz` max GPC, `300 W` PL, ECC Disabled, Ubuntu 26.04.1 LTS, Kernel `7.0.0-44-generic`, Driver `580.196.07`)  
**Interconnect:** 6-link NVLink 2.0 (`NV6`, `access=1`, `perf_rank=0`, `native_atomic=1`)

---

## 1. End-to-End Test Suite Status (`./scripts/run_tests.sh`)

All 10 stages (`[0/9]` through `[9/9]`) exited cleanly with code **`0`**:

| Stage | Target | Result |
| :--- | :--- | :--- |
| `[0/9]` | `env/detect_stack.py --full` (`build/volta_silicon_probe`) | **PASS** — CC `7.0`, `80` SMs, WMMA `hmma.884` `max_abs_err=0.000000` on both GPUs, `.sys` release/acquire + 1 MiB `int4` P2P `flag_ok=1 data_ok=PASS` |
| `[1/9]` | `./build/w4a16_wire_bench` & `tests/test_idea1_w4a16_roofline.py` | **PASS** — Grouped W4A16 WMMA `max_abs_err=0.000977`, SwiGLU `max_abs_err=0.000000` |
| `[2/9]` | `tests/test_idea2_mini_megamoe.py` | **PASS** — GPU LLEP loads `[813, 435]` matched CPU reference `[813, 435]`; Persistent Split-SM & Dual-Stream Overlap both hit `max_err=0.000977` |
| `[3/9]` | `tests/test_idea3_foreign_slots.py` | **PASS** — Static pointer invariant & CUDA Graph capture/replay verified |
| `[4/9]` | `tests/test_idea4_topology_relay.py` | **PASS** — 2× NV6 (`1.742x -> 1.343x`) & 8× Cube-Mesh simulation (`2.851x -> 1.179x`) verified |
| `[5/9]` | `tests/test_idea5_decode_hybrid.py` | **PASS** — Hot-TP/Cold-EP partition `hot=3 cold=3`; 1-shot & 2-shot P2P AllReduce both `err0=0.00000`, `err1=0.00000`; EasyBalance `PASS` |
| `[6/9]` | `tests/test_idea6_vf_stack_bridge.py` (`CUDA 12.8 / 1Cat-vLLM` Python env) | **PASS** — Selected `1cat_vllm_sm70_marlin`; `Host->ForeignSlot` async pinned prefetch `PASS` |
| `[7/9]` | `tests/test_option1_marlin_optionA.py` | **PASS** — `MarlinOptionAMegaMoELayer` (`H=4096,I=2048` & `H=5120,I=2304`), `max_err=(0.000000, 0.000000)` |
| `[8/9]` | `tests/test_option2_hybrid_offload.py` | **PASS** — `DeepSeek-V4.1-Flash` & `Qwen3.8-Flash-Next` routing specs, `EvenMoE` 43-layer summary, and `HybridV100OffloadEngine` (`sync_err=0.000488`, `ovlp_err=0.000244`) |
| `[9/9]` | `tests/test_idea6_vf_stack_bridge.py` (`vf` + `CUDA 13.5 / PyTorch 2.14.1` env) | **PASS** — Selected `libvolta_moe_sm70_wmma`; `Host->ForeignSlot` async pinned prefetch `PASS` |

---

## 2. Measured Microbenchmark Results (`scripts/bench_all_ideas.py`)

### Idea 1: NV6 P2P Expert Wire Copy vs. `1Cat-vLLM` `sm_70` Marlin W4A16 & `libvolta_moe` WMMA
- **Measured 13.0 MiB W4A16 Expert P2P Copy (`GPU 0 -> GPU 1`):** **`105.6–105.9 µs` (`119.9–120.2 GB/s`)**
- **`1Cat-vLLM` `fused_marlin_moe` (`sm_70`, `H=4096, I=2048` SwiGLU):**
  - `T = 32`: `403.4 µs` (`4.0 TFLOPS`)
  - `T = 256`: `437.0 µs` (`29.5 TFLOPS`) — `4.1×` compute-to-wire headroom
  - `T = 1024`: `1,580.6 µs` (`32.6 TFLOPS`) — `15.0×` compute-to-wire headroom
  - `T = 4096`: `5,456.8 µs` (`37.8 TFLOPS`) — `51.7×` compute-to-wire headroom
  - `T = 8192`: `11,071.3 µs` (`37.2 TFLOPS`) — `104.8×` compute-to-wire headroom
- **Reference `libvolta_moe` WMMA (`1× [4096×4096]`):** `296.3 µs` (`T=32`), `2,070.1 µs` (`T=256`), `7,724.9 µs` (`T=1024`), `30,535.1 µs` (`T=4096`). (Simple un-pipelined WMMA reference; production serving should dispatch via `1Cat-vLLM`'s `sm70_marlin` leaf.)

### Idea 2: Skewed 2-GPU Prefill MoE (`85%` tokens → Expert 0 on GPU 0, `2048×2048`, `E=16`)
- **Loads:** Unbalanced `[3760, 336]` → GPU LLEP Balanced `[2635, 1461]`
- **Static Unbalanced EP:** `7.05 ms`
- **Option A (Dual-Stream Overlap):** **`5.29 ms` (`1.33×` speedup over static unbalanced EP)**
- **Option B (Persistent Split-SM, 8 comm SMs / 72 compute SMs):** `7.72 ms` (`0.91×` — dedicating 8 SMs and running 1 block/SM reduced occupancy vs Option A's 80-SM 2-block/SM compute stream, showing Option A is the superior pattern on Volta without hardware TMA warp specialization).

### Idea 3: Cross-Layer Shared Foreign Slots (`shared_banks`)
- **VRAM Footprint (43 layers × 2 W4A16 slots, `H=4096, I=2048`):** `1,096.5 MB` (per-layer resident) → **`51.0 MB`** (`shared_banks`, **`21.5×` reduction**, `1,045.5 MB` saved per GPU).
- **CUDA Graph Replay Overhead:** **`5.45 µs`** per `acquire_bank_for_layer` replay.

### Idea 4: `8× V100-SXM2 Hybrid Cube-Mesh` Topology & Binomial Relay Simulation
- **`moderate_zipf`:** `1.000× -> 1.000×` (`0` unnecessary spills)
- **`skew_80pct_4exp`:** `4.387× -> 1.443×` (`stage1=21`, `stage2_relay=1`, `max_fanout=7`)
- **`extreme_1hot`:** `6.596× -> 1.321×` (`stage1=4`, `stage2_relay=1`, `max_owner_fanout: 5 -> 4`)

### Idea 5: Decode P2P Custom AllReduce vs. NCCL & `EasyBalance`
| Payload | Mode | `VoltaP2PAllReduce` (µs / Bus BW) | `torch.cuda.nccl.all_reduce` (µs) |
| :--- | :--- | :--- | :--- |
| `4 KiB` | `1shot` | `46.6 µs` (`0.09 GB/s`) | **`23.3 µs`** |
| `16 KiB` | `1shot` | `46.1 µs` (`0.36 GB/s`) | **`24.2 µs`** |
| `64 KiB` | `1shot` | `46.7 µs` (`1.40 GB/s`) | **`24.7 µs`** |
| `256 KiB` | `1shot` | `48.2 µs` (`5.44 GB/s`) | **`25.5 µs`** |
| `512 KiB` | `2shot` | `49.0 µs` (`10.70 GB/s`) | **`32.1 µs`** |
| `2048 KiB` | `2shot` | `144.7 µs` (`14.49 GB/s`) | **`48.0 µs`** |
| `8192 KiB` | `2shot` | `630.0 µs` (`13.31 GB/s`) | **`109.8 µs`** |

- **Takeaway:** On NVLink 2.0 NV6 with driver `580.196.07`, NVIDIA **NCCL** outperforms our scalar-loop `2shot` / sequential-Python `1shot` kernel across all sizes (`2×–5.7×`), so NV6 decode TP should keep NCCL or `1Cat-vLLM`'s vectorized `CustomAllreduce`; `VoltaP2PAllReduce` serves as a verified zero-NCCL / PCIe BAR1 P2P fallback.
- **`EasyBalanceScheduler` (8-rank cross-layer pairing):** Reduced imbalance from **`5.45× -> 2.91×`** with `0` bytes copied.

### Idea 6: `volta-forever` Hybrid Stack & Pinned Host-RAM → ForeignSlot Prefetch
- **`HybridStackStatus`:** `vf_bin` present, `evenmoe_available=True`, `llep_available=True`, `cat1_vllm_marlin_sm70=True`, `native_lib_loaded=True`, `abi_version=20261202`.
- **Host → ForeignSlot (`8.50 MiB` W4A16 weight + scale/zero async PCIe transfer):** **`1,456.5 µs` (`6.12 GB/s` over PCIe Gen3 x8)**.

---

## 3. Option 1 & Option 2 Production Integration Results (`scripts/bench_options_1_and_2.py`)

### Option 1: `MarlinOptionAMegaMoELayer` — Option A Dual-Stream + GPU LLEP over `1Cat-vLLM` `sm_70` Marlin (`fused_marlin_moe`)
- **Native 4-Tensor Marlin P2P Kernel (`vml_push_marlin_expert_p2p`):** Pushes `(w1_q, w1_s, w2_q, w2_s)` into double-buffered `MarlinSharedForeignSlotPool` with `.sys` release/acquire epoch gating.
- **Per-Expert Footprint:** `12.38 MiB` (`H=4096, I=2048`), `17.40 MiB` (`H=5120, I=2304`). 2-bank `MarlinSharedForeignSlotPool`: `49.5 MiB/GPU` and `69.6 MiB/GPU`.

| Shape | Regime (`T`/GPU) | Token Loads (Before -> After) | `UnbalKern` vs `OptAKern+P2P` | `UnbalE2E` vs `OptAE2E` | Max Abs Error |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `H=4096, I=2048, E=16` | `skew_85pct_hot0` (`T=2048`) | `[5610, 2582] -> [5144, 3048]` | `8.05 ms` vs **`7.60 ms` (`1.06×`)** | `16.27 ms` vs **`13.76 ms` (`1.18×`)** | `0.00000` |
| `H=4096, I=2048, E=16` | `skew_85pct_hot0` (`T=4096`) | `[11286, 5098] -> [10363, 6021]` | `15.50 ms` vs **`14.40 ms` (`1.08×`)** | `28.89 ms` vs **`22.05 ms` (`1.31×`)** | `0.00000` |
| `H=4096, I=2048, E=16` | `real_ds41_L42_skew` (`T=2048`) | `[8192, 0] -> [5564, 2628]` | `11.30 ms` vs **`7.91 ms` (`1.43×`)** | `14.40 ms` vs **`12.86 ms` (`1.12×`)** | `0.00000` |
| `H=5120, I=2304, E=16` | `skew_85pct_hot0` (`T=2048`) | `[5704, 2488] -> [5194, 2998]` | `11.17 ms` vs **`10.46 ms` (`1.07×`)** | `21.30 ms` vs **`16.88 ms` (`1.26×`)** | `0.00000` |
| `H=5120, I=2304, E=16` | `skew_85pct_hot0` (`T=4096`) | `[11414, 4970] -> [10393, 5991]` | `21.77 ms` vs **`20.03 ms` (`1.09×`)** | `38.49 ms` vs **`28.37 ms` (`1.36×`)** | `0.00000` |
| `H=5120, I=2304, E=16` | `real_ds41_L42_skew` (`T=2048`) | `[8192, 0] -> [5564, 2628]` | `15.75 ms` vs **`10.95 ms` (`1.44×`)** | `19.12 ms` vs **`16.49 ms` (`1.16×`)** | `0.00000` |

### Option 2: MoE Routing Traces (`DeepSeek-V4.1-Flash` & `Qwen3.8-Flash-Next`), `EvenMoE`, & `HybridV100OffloadEngine`
- **2A. Model Profiles & Hot-Tier Coverage:**
  - `Qwen3.8-Flash-Next` (`E=512, L=48`): `39.38 GiB` total expert weights.
  - `DeepSeek-V4.1-Flash` (`H=5120, I=2304, E=384, L=40, top_k=6`, `43×384` routing profile):

| Hot Tier Fraction | Hot Experts / Layer | Measured Route Hit Rate | Total W4A16 Hot Tier | `2× TP=2` (`GiB/GPU`) | `8× Cube-Mesh` (`GiB/GPU`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `5%` | `19 / 384` | `24.8%` | `12.94 GiB` | `6.47 GiB` | `1.62 GiB` |
| `10%` | `38 / 384` | `35.4%` | `25.89 GiB` | `12.94 GiB` | `3.24 GiB` |
| `15%` | `58 / 384` | `43.9%` | `39.51 GiB` | `19.76 GiB` | `4.94 GiB` |
| `25%` | `96 / 384` | `56.6%` | `65.40 GiB` | `32.70 GiB` | `8.18 GiB` |
| `35%` | `134 / 384` | `66.8%` | `91.29 GiB` | `45.64 GiB` | `11.41 GiB` |

- **2B. 43-Layer Balance Comparison (`EvenMoEBenchmarkBridge`, `redundant_slots_per_rank=4`):**
  - `EP=2`: `RawMean = 1.125×` (`Max = 2.000×`) → **`EvenMoE EPLB = 1.000×`** | `EasyBalance = 1.015×` | `GPU LLEP = 1.117×`
  - `EP=8`: `RawMean = 1.443×` (`Max = 4.119×`) → **`EvenMoE EPLB = 1.000×`** | `EasyBalance = 1.131×` | `GPU LLEP = 1.312×`

- **2C. 384-Expert 2-Tier `HybridV100OffloadEngine` (`H=5120, I=2304 -> I_tp=1152`, `96` Hot `TP=2` in HBM2 + `288` Cold in Pinned RAM -> `MarlinSharedForeignSlotPool`):**
  - **1-Layer Footprint (`384` experts):** Tier 1 Hot-TP = `835.3 MiB/GPU`, Tier 2 Cold Pinned RAM = `5,011.9 MiB`, 2-bank `SharedForeignPool` = `278.4 MiB`.
  - **Parity Check (`test_option2_hybrid_offload.py`, `T=128, top_k=4`):** `sync_err = 0.000488`, `ovlp_err = 0.000244` vs full-VRAM reference.

| Regime | Hot Route Hits | Unique Cold Experts | Synchronous Baseline | Async Dual-Bank Overlap | Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Decode_T1` | `1 / 6` (`16.7%`) | `5` | `19.60 ms` | **`18.52 ms`** | `1.06×` |
| `Decode_T16` | `59 / 96` (`61.5%`) | `35` | `119.89 ms` | **`109.14 ms`** | `1.10×` |
| `Prefill_T256` | `907 / 1536` (`59.0%`) | `226` | `761.41 ms` | **`700.51 ms`** | `1.09×` |
| `Prefill_T1024` | `3619 / 6144` (`58.9%`) | `284` | `968.23 ms` | **`882.03 ms`** | `1.10×` |

- **Engineering Takeaways:**
  1. `EvenMoE` EPLB cuts mean layer skew all the way to **`1.000×`** on the 43-layer MoE trace, while `GPU LLEP + Option A` handles sudden microbatch collapse (such as Layer 42 `[8192, 0] -> [5564, 2628]`) dynamically at **`1.43×–1.44×`** kernel+P2P speedup (`1.18×–1.36×` end-to-end) with exact `0.00000` parity over `1Cat-vLLM`'s `sm_70` Marlin kernel.
  2. For 384-expert × 40-layer models (`17.40 MiB/expert` W4A16), `2× 16 GB` GPUs cannot keep even `10%` of hot experts statically resident across all 40 layers (`12.94 GiB/GPU` before KV cache), making `2-tier Hot-TP HBM2 + Cold Pinned-RAM -> ForeignSlot` offloading + PCIe prefetch essential on 2× 16 GB setups (whereas `8× 16 GB = 128 GB` holds `25%–35%` hot tier at `8.18–11.41 GiB/GPU`).
  3. Over PCIe `Gen3 x8` (`6.12 GB/s`), double-buffered async H2D prefetch gives `1.06×–1.10×` layer speedup even in Python-scheduled chunks; moving multi-chunk cold prefill onto a batched resident layer / host-DMA pipeline + higher expert reuse (batching across requests) is the clear next win once `T >= 256` touches >200 cold experts.
---

## Phase-2 Verified Benchmarks (`2× Tesla V100-SXM2-16GB`, CUDA 12.9 `sm_70`, Driver `580.196.07`)

### 1. Static `sm_70` PTXAS + `cuobjdump --dump-sass` Gate (`phase2/build/libvolta_phase2.so`)
- **`AUDIT PASS: 0 spills across 23 sm_70 kernels`** (`0 B` stack frame, `0 B` ptxas spills, `0` SASS `STL`/`LDL` ops across every kernel; fused 80-SM `GKV1-128L` encode & decode kernels both compile to `40` registers).

### 2. Idea 10 — 80-SM Multi-Page Batched `GKV1-128L` PCIe Gen3 Crossover Sweep (`64 KiB` / KV page, 100% bit-exact + GPU GF(2) CRC32)

| Pages (`B`) | Raw KV | Ratio | GPU Enc | GPU Dec + CRC | Offload D2H (Raw → GKV1) | Restore H2D (Raw → GKV1) | Net Roundtrip |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `16` | `1.0 MB` | `2.10×` | `2.6 GB/s` | `3.4 GB/s` | `0.16 → 0.53 ms` (`0.30×`) | `0.17 → 0.41 ms` (`0.43×`) | `0.35×` |
| `32` | `2.1 MB` | `2.10×` | `5.2 GB/s` | `6.9 GB/s` | `0.32 → 0.62 ms` (`0.52×`) | `0.34 → 0.49 ms` (`0.71×`) | `0.59×` |
| `64` | `4.2 MB` | `2.11×` | `8.1 GB/s` | `11.9 GB/s` | `0.64 → 0.88 ms` (`0.73×`) | **`0.68 → 0.68 ms` (`1.00×`)** | `0.85×` |
| `128` | `8.4 MB` | `2.11×` | `12.2 GB/s` | `18.4 GB/s` | `1.28 → 1.36 ms` (`0.94×`) | **`1.36 → 1.11 ms` (`1.23×`)** | **`1.07×`** |
| **`256`** | **`16.8 MB`** | **`2.11×`** | **`15.4–15.9 GB/s`** | **`24.2 GB/s`** | **`2.55 → 2.34–2.37 ms` (`1.08×–1.09×`)** | **`2.72 → 2.01 ms` (`1.36×`)** | **`1.20×`** |

- **Empirical auto-bypass policy (`MIN_GPU_BATCH_PAGES = 128`):** Enable 80-SM GPU `GKV1-128L` at `>= 128` pages (`>= 8 MiB`); bypass to raw DMA or zero-VRAM CPU `ZKV1` below `64` pages.

> **Important Real-Model Negative Result (`Qwen3.5-9B` FP16 KV Cache, 2048 real tokens, 8 full-attention layers, `64 KiB` vLLM pages):**
> The `2.11×` table above uses a synthetic smooth-delta generator (`±6 ULP` mantissa drift). When evaluated on **live FP16 KV cache tensors captured from a real `Qwen3.5-9B` FP16 prefill**, the 10-bit FP16 mantissa behaves as near-uniform noise (`H(raw hi/lo) = 5.73 / 7.99 bits`), imposing a **hard `1.17×` lossless Shannon entropy ceiling** (`zlib -1 = 1.071×`, `GKV1-128L = 1.023×`; even BF16-cast reaches only `1.48×` ceiling / `1.234×` `zlib -1` / `1.185×` `GKV1`).
>
> | Real `Qwen3.5-9B` FP16 KV Pages | Raw MiB | Uncompressed D2H | `GKV1-128L` D2H | Uncompressed H2D | `GKV1-128L` H2D | Ratio |
> | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
> | 128 | 8.0 | `1.62 ms` | `2.63 ms` (**`0.62×`**) | `1.72 ms` | `2.35 ms` (**`0.73×`**) | `1.02×` |
> | 256 | 16.0 | `3.02 ms` | `4.45 ms` (**`0.68×`**) | `3.21 ms` | `4.02 ms` (**`0.80×`**) | `1.02×` |
> | 512 | 32.0 | `5.80 ms` | `9.23 ms` (**`0.63×`**) | `6.18 ms` | `8.16 ms` (**`0.76×`**) | `1.03×` |
>
> **Engineering conclusion:** Lossless bit-plane entropy coding is **net slower (`0.62×–0.80×`)** and saves only `~2–3%` host RAM on real V100 FP16 KV caches while consuming SMs and scratch VRAM. Idea 10 is retained here solely as a verified negative-result reference; practical PCIe KV offload acceleration on Volta requires lossy/quantized representations (e.g., INT8/FP8 KV quantization) rather than lossless FP16 entropy coding.

### 3. Idea 7 + 8 — `1Cat-vLLM` PR `#1669` v2 (`#1672`) Persistent HBM2 LFU + Zero-PCIe D2D Promotion (`E=128, H=5120, I=2304, top_k=6, g=128`)

**A. Strict Equal-VRAM Budget (`v1 hot=48+0` vs `v2 hot=32+16`, identical `835.3 MiB` HBM2, `delta = +0.00 MiB`):**

| Regime (Domain Shift) | v1 Static Hot (`48+0`) | v2 Dynamic LFU (`32+16`) | Speedup | LFU Hit Rate | FP16 Parity |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `EqVRAM_Decode_T1_Shift` | `15.17 ms` | **`4.45 ms`** | **`3.41×`** | **`87.7%`** (`100/114`) | **`0.000000`** |
| `EqVRAM_Decode_T16_Shift` | `64.09 ms` | **`35.41 ms`** | **`1.81×`** | **`56.6%`** (`347/613`) | `0.000122` |
| `EqVRAM_Prefill_T256_Shift` | `205.85 ms` | **`206.83 ms`** | **`1.00×`** (`-0.48%`) | `18.8%` (`379/2016`) | `0.000244` |

**B. Add-On LFU (`v1 hot=32+0` vs `v2 hot=32+24`, `+417.7 MiB` LFU slab):**

| Regime | v1 AsyncOverlap (`32+0`) | v2 LFU+D2D+Gate (`32+24`) | Speedup | LFU Hit Rate | FP16 Parity |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `Decode_T1_DomainShift` | `13.59 ms` | **`3.81 ms`** | **`3.57×`** | **`90.7%`** (`88/97`) | `0.000122` |
| `Decode_T16_ZipfTail` | `75.57 ms` | **`23.52 ms`** | **`3.21×`** | **`72.2%`** (`428/593`) | `0.000183` |
| `Decode_T16_DomainShift` | `80.50 ms` | **`23.05 ms`** | **`3.49×`** | **`74.4%`** (`470/632`) | `0.000244` |
| `Prefill_T256_ZipfTail` | `236.46 ms` | **`167.35 ms`** | **`1.41×`** | **`29.8%`** (`560/1881`) | `0.000244` |

### 4. Idea 9 (CUDA VMM) & Idea 11 (Host-Filtered Prefill Ring vs `#1550` Negative Control)
- **Idea 9 (`vmm_arena_probe`):** `ranks=2, vmm_supported=1, granularity=2 MiB, p2p_capable=1, graph_remap_ok=1, peer_read_ok=1` (`va_before == va_after` across physical remap without recapturing `cudaGraphExec_t`; Linux driver allocates contiguous 2 MiB-aligned VAs with `exact_hint_matched=0`).
- **Idea 11 (`run_gpu_3arm_verification`, FP16 parity `0.000000`):** `Sync = 15.15 ms` (`50.3 MB`), `BlindPreRoutingDMA_NegCtrl = 66.03 ms` (`402.7 MB`, `4.36×` slower), **`HostFilteredRollingRing = 9.46 ms` (`1.60×` vs `Sync`, `6.98×` vs `BlindNegCtrl`)**.
