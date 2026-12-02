# Architecture & Roofline Blueprint — Multi-V100 MoE Lab

## 1. Roofline Reality: Why W4A16 Hot-Expert Streaming Works on V100 Prefill (and Loses in Low-Batch Decode)

Compare the compute-to-interconnect ratio (`math / comm`):

| Hardware & Precision | Peak Compute | Interconnect (Unidir) | Device Ratio (`FLOP / byte`) |
| :--- | :--- | :--- | :--- |
| **NVIDIA GB300 (NVFP4)** | `15,000 TFLOPS` | `900 GB/s` (NVLink 5) | **16,667 FLOP/B** |
| **2× V100-SXM2 (W4A16 -> FP16 TC, NV6)** | `103.6–110.8 TFLOPS` sustained (`125` peak) | `145.4 GB/s` (NVLink 2.0 NV6) | **~712–860 FLOP/B** |
| **8× V100-SXM2 (Hybrid Cube-Mesh, 1 brick)** | `100–125 TFLOPS` | `25 GB/s` per brick (`50–150 GB/s` per peer set) | **~833–4,000 FLOP/B** |
| **V100 PCIe + `nvdriver` BAR1 P2P** | `100–125 TFLOPS` | `~12–13 GB/s` (PCIe Gen3 x16) | **~8,000–9,600 FLOP/B** |

**Concrete payload for a fine-grained SwiGLU expert** (`H = 4096, I = 2048`, 3 matrices × `4096 × 2048` = `25,165,824` params):
- **BF16/FP16:** `~50.3 MB`
- **W4A16 (4-bit weights + FP16 group-128 scales/zeros):** `25.17M * 0.5 + scales ≈ 13.0 MB`
- **Transfer time of 1 hot W4A16 expert (`13 MB`):**
  - 2× V100 NV6 (`145.4 GB/s` uni): **`~89 µs`**
  - 8× V100 single NVLink brick (`25 GB/s`): **`~520 µs`**
  - PCIe Gen3 + `nvdriver` BAR1 (`12 GB/s`): **`~1,083 µs`**
- **Compute time on V100 FP16 WMMA (`80 TFLOPS` sustained):**
  - `T = 4096` tokens (`~206.1 GFLOPs` per expert): **`~2.58 ms`** (easily hides NV6/1-brick/PCIe copy!)
  - `T = 32` decode tokens (`~1.61 GFLOPs` per expert): **`~20 µs` compute / `~12 µs` local HBM2 read (`1,076–1,102 GB/s`)** — here NVLink/PCIe weight copying (`89–1,083 µs`) is 7–90× slower than just reading from local HBM2.

### Resulting Dual-Regime Strategy
1. **Prefill / Batched Training / RL (`T >= 512–1024` tokens/expert):** Use **Volta Mini-MegaMoE** (on-GPU LLEP planner + `.sys`-synchronized overlapped W4A16 weight streaming into cross-layer `shared_banks` foreign slots + `1-hop`/`2-step` relay on 8× V100).
2. **Low-Batch Decode (`T = 1..64`):** Never stream expert weights across GPUs. On 2–4 V100s, use **TP (`--tp 2`/`4`) + AllReduce** (`N × 1.04–1.10 TB/s` combined HBM2). For larger EP deployments, use **Hybrid Hot-TP / Cold-EP** or zero-copy **EasyBalance** cross-layer scheduling, and for 100B+ models exceeding GPU VRAM, prefetch cold experts asynchronously from **Pinned Host RAM → Cross-Layer Shared Foreign Slots** overlapped behind shared/hot-expert compute.

---

## 2. Design of the 6 Modules

### Idea 1: W4A16 → FP16 WMMA (`sm_70`) Kernel & Roofline Analyzer
- Packing: 8× 4-bit unsigned weights (`0..15`) packed per `uint32_t` in `[out_features, in_features / 8]` (or grouped `[E, N, K/8]`), plus FP16 scale & zero-point per `group_size = 128`.
- Kernel: `volta_w4a16_grouped_gemm_fp16` unpacks nibbles in registers using bitmasks/shifts (`__hfma` with FP16 scale/zero), loads `16×16` tiles into shared memory, and executes `nvcuda::wmma::mma_sync` (`16×16×16`, FP16 inputs, FP32 accumulation, FP16 store). Paired with `volta_swiglu_fp16`.

### Idea 2: Volta Mini-MegaMoE (Without Hopper TMA)
- **Stage 1 (`volta_exchange_counts_p2p_kernel` + `volta_llep_plan_kernel`):** Each rank writes its `[E]` token counts directly to peer P2P buffers (`st.release.sys.global.u32`). One CTA deterministically sorts experts hottest-first and builds a static-shape `ExpertRoutePlan` respecting `capacity`, `min_spill_tokens`, `shared_foreign_slots`, and 1-hop topology constraints.
- **Stage 2 — Option A (Dual-Stream Overlap):** Compute stream launches shared expert + native local experts; parallel high-priority copy stream executes `volta_push_foreign_weights_p2p_kernel` (vectorized `int4` P2P writes) + `.sys` release READY flag. Compute stream waits on lightweight `volta_wait_foreign_slot_kernel` before executing borrowed slots.
- **Stage 2 — Option B (Persistent Split-SM Megakernel):** `volta_persistent_split_sm_megamoe_kernel` reserves `num_comm_sms` (e.g., 8 SMs) for P2P weight pushes + `.sys` flag publication while `num_compute_sms` (72 SMs) execute native-expert tile queues first via `atomicAdd` work-stealing, then spin on `.sys` READY flags for borrowed-expert tiles before finishing.

### Idea 3: Cross-Layer Shared Foreign Slots (`shared_banks`)
- Allocates `num_banks = 2` banks × `S` W4A16 expert slots once at initialization (e.g. `2 × 2 × 13 MB = 52 MB` on 2× V100 or `2 × 4 × 13 MB = 104 MB` on 8× V100 — vs `6–10 GB` for per-layer EPLB).
- Layer `l` targets `bank = l & 1` with monotonic epoch `step * L + l + 1`, maintaining fixed P2P addresses across all layers for **CUDA Graph compatibility**.

### Idea 4: 1-Hop Adjacency & 2-Step Binomial Relay (Replacing NVSwitch Multicast)
- Explicit 8-bit neighbor bitmask `uint8_t neighbor_mask[8]` models both 2× V100 (`0 <-> 1` NV6) and 8× V100-SXM2 (`Hybrid Cube-Mesh`, degree 4 per GPU).
- When `k >= 2` replicas are required on an 8× Cube-Mesh, Stage 1 sends `owner -> helper_1` (setting `.sys` READY), then Stage 2 runs `owner -> helper_2` concurrently with `helper_1 -> helper_3`, halving owner link saturation without NVSwitch hardware multicast.

### Idea 5: Decode Custom P2P AllReduce, Hybrid Hot-TP/Cold-EP, and EasyBalance
- **1-Shot FP16 P2P AllReduce (`<= 256 KB`):** `.sys` barrier + direct `half2` / `int4` peer reads across P2P-mapped buffers (over NVLink or `nvdriver` BAR1 P2P on PCIe).
- **2-Shot FP16 P2P AllReduce (`> 256 KB`):** Ring/scatter-reduce phase + all-gather phase across `2..8` ranks.
- **Hybrid Hot-TP / Cold-EP (`volta_partition_hot_cold_kernel`):** Splits tokens per batch into hot TP experts (shared + top-H hottest) and cold EP experts.
- **EasyBalance (`EasyBalanceScheduler`):** Pairs Layer `L` and Layer `L+1` micro-batches greedily across ranks to equalize total work per step with **0 weight copies and 0 extra VRAM**.

### Idea 6: Clean Split Stack (`volta-forever` Control Plane + `sm_70` Leaf Kernels)
- Control plane (`EvenMoE` EPLB/LPLB/METRO/UltraEP, `LeastLoadedEP`, upstream `vLLM` / `SGLang` Python) runs optionally under `vf` (`volta-forever`).
- Compute & transfer leaves bind directly to native `sm_70` (`1Cat-vLLM`'s `ops.moe_wna16_marlin_gemm` or `build/libvolta_moe.so`, plus `HostToForeignSlotPrefetcher` for 100B+ MoE checkpoints on 16 GB V100 setups).
