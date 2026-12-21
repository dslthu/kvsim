# kvsim

**C++20 Roofline-Guided KV-Cache, RadixTree & EAGLE-3 Simulator for Multi-Turn Agent & RL Workloads**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![Build & Sanitizers](https://img.shields.io/badge/ASan%20%2B%20UBSan-0%20Errors-059669)](.github/workflows/ci.yml)
[![Model Basis](https://img.shields.io/badge/Roofline-Public%20Datasheets%20%2B%20CSV%20Fit-0284c7)](include/kvsim/roofline.hpp)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

`kvsim` is a zero-dependency, cache-line-conscious **C++20 discrete-event inference systems simulator** purpose-built for **multi-turn Coding Agents** (`Plan -> Edit -> Verify` loops with 0.5s–25s container tool pauses) and **tree-structured RL rollouts** (GRPO shared-prefix group sampling). It models the coupled dynamics of **dual-tier HBM/DRAM paged KV allocation**, **compressed Arena RadixTree prefix caching**, **full-duplex PCIe Gen4/Gen5 DMA prefetching**, **page-aligned context compaction**, and **Roofline-guided dynamic EAGLE-3 speculative tree verification**.

> **Analytical Model Transparency:** All default timing projections are computed strictly from an ***Analytical Roofline Model (H100-SXM5 / A100-SXM4 public datasheets & HuggingFace `config.json` architectures)*** — zero proprietary code and zero fabricated GPU measurements. For empirical hardware alignment, `kvsim` provides a built-in segmented ordinary least-squares fitting pipeline (`--calibrate-csv`) that fits $(\eta_{\text{comp}}, \eta_{\text{mem}}, \tau_0)$ against real profiler CSV traces.

---

## Key Systems Findings & Reproducible Ablations

All three figures below are generated directly from the compiled `./build/kvsim sweep` C++20 binary via [`scripts/plot_ablations.py`](scripts/plot_ablations.py).

### 1. Container Sandbox Eviction Collapse vs. `Sandbox-Lease` + Async PCIe Prefetch

![Sandbox Eviction Ablation](docs/assets/sandbox_eviction_ablation.svg)

* **Phenomenon:** While a SWE-bench Coding Agent pauses inference for **0.8s–22.0s** waiting on Docker container tools (`pytest`, `cargo check`, test suites), co-located requests cycle through the remaining **12 GiB HBM3 KV pool** (768 pages of 16 MiB on an 80 GiB H100 serving `Qwen2.5-Coder-32B` in BF16).
* **Result:** Standard `LRU` post-sandbox direct HBM hit rate collapses from **69.3% (0.8s)** down to **8.0% (22.0s)**, inflating post-sandbox P95 TTFT to **1,425.4 ms**. `Sandbox-Lease + Async PCIe Prefetch` protects imminent returns in HBM, parks long-wait private pages in Host DRAM, and schedules asynchronous PCIe Gen5 H2D DMA **160 ms before container completion**—sustaining **65.6% direct HBM hit rate (8.2$\times$ over LRU)** and cutting P95 TTFT to **145.6 ms (9.8$\times$ faster than LRU; 36.5% lower than reactive swap)**.

### 2. The Compaction Prefix Paradox: Rolling Summary vs. Page-Aligned Anchor

![Compaction Prefix Paradox](docs/assets/compaction_prefix_paradox.svg)

* **Phenomenon:** Naive context compaction summarizes oldest turns into a variable-length block right after an unaligned system prompt once context crosses a high watermark (`9,216` tokens). Because paged KV block hashes are chained ($H_i = \text{Hash}(H_{i-1}, \text{page}_i)$), unaligned mid-history insertion shifts every surviving turn off the `64`-token page grid, invalidating ~95% of downstream prefix blocks (~`8.2k–8.8k` recomputed prefill tokens **every turn** after saturation).
* **Result:** Across a 22-turn repair trajectory, `Page-Aligned Anchor + Amortized Checkpoint` aligns immutable system/repo anchors and milestone checkpoints strictly to `64`-token page boundaries, slashing cumulative recomputed prefill compute by **4.01$\times$** (**27.1 kTok vs. 108.5 kTok**) while bounding peak context $\le 8,960$ tokens.

### 3. GRPO Concurrent Rollouts & EAGLE-3 Roofline Phase-Transition Crossover

![EAGLE-3 Roofline Crossover](docs/assets/eagle3_roofline_crossover.svg)

* **Phenomenon:** Static EAGLE-3 ($D=5, K=20$ verified draft tree nodes, $\mathbb{E}[\tau]=4.72$ accepted tokens/step) exploits idle Tensor Core FLOPs in the memory-bandwidth-bound regime ($B=1$: **3.94$\times$ goodput**, `5.45 ms` vs. `23.70 ms` TPOT). However, under GRPO concurrent rollouts ($B \in [1, 96]$ sharing a 4k prompt in RadixTree), verifying $20B$ tokens pushes arithmetic intensity past the H100 Roofline ridge point ($I_{\text{ridge}} \approx 281\ \text{FLOPs/Byte}$), wasting >75% of Tensor Core FLOPs on rejected speculative branches.
* **Result:** Static EAGLE-3 **crosses below Standard Decode at $B=64$** (`2,416.1` vs. `2,508.6 tok/s`) and degrades to `37.0 ms` TPOT at $B=96$. `Roofline-Guided Dynamic EAGLE-3` monotonically backs off tree size ($K: 20 \to 12 \to 7$), achieving **4,488.9 tok/s at $B=96$ (+83.1% over Static EAGLE-3, +22.0% over Standard Decode)** at **19.5 ms P95 TPOT**.

---

## Architecture

```mermaid
flowchart LR
  Trace["JSONL Workload Trace\nMulti-Turn Agent + GRPO DAG"] --> Comp["ContextCompactor\nNaive vs. Page-Aligned Anchor"]
  Comp --> Engine["O(log N) Discrete-Event Engine\nContinuous Batching + Chunked Prefill"]
  Engine <--> Radix["alignas(64) Arena RadixTree\nCompressed Edges | Pin-Safe\nLRU vs. Sandbox-Lease"]
  Radix <--> Slab["O(1) Dual-Tier Slab Allocator\nIntrusive Free-List | CoW ref_count\nHBM3 Pool <-> Host DRAM Pool"]
  Radix <--> DMA["Full-Duplex PCIe Gen4/5 DMA\nIndependent H2D & D2H Lanes\nPre-Return Async Prefetch FSM"]
  Engine --> Roof["Analytical Roofline & EAGLE-3\nExact GQA Bytes + Ragged FLOPs\nDynamic Tree K* + OLS Calibrate"]
  Roof --> Metrics["HDR Latency Histograms\nTTFT / TPOT p50..p999 + CSV/JSON"]
```

| Module | Header / Implementation | Key Engineering Properties |
| :--- | :--- | :--- |
| **Domain Specs** | `include/kvsim/types.hpp` | `SplitMix64` chained `BlockHash`, `Plan/Edit/Verify` phases, `H100-SXM5` & `A100-SXM4` public specs, `Qwen2.5-Coder-32B` & `Llama-3.1-70B` GQA architectures |
| **Paged KV Slab** | `page_allocator.{hpp,cpp}` | O(1) intrusive free-list `Allocate`/`Release`, zero hot-path `new`/`delete`, Copy-on-Write (`Retain`/`CowDetach`), dual-tier HBM/DRAM conservation audit |
| **Arena RadixTree** | `radix_tree.{hpp,cpp}` | `static_assert(sizeof(RadixNode) == 64)` cache-line arena nodes, O(1) in-place compressed edge splitting, strict Pin-safety, 3-tier `Sandbox-Lease` scoring |
| **PCIe Full-Duplex** | `pcie_dma.{hpp,cpp}` | Independent H2D & D2H differential link serialization, per-transfer descriptor setup overhead, sleeping-agent async `PrefetchState` FSM |
| **Compaction** | `compaction.{hpp,cpp}` | Token-stream chained block hashing under rolling mid-history summarization vs. page-grid-aligned frozen prefix anchors |
| **Roofline & EAGLE-3** | `roofline.{hpp,cpp}` | Exact GQA KV + weight traffic, ragged causal + speculative tree FLOPs, monotonic EAGLE-3 tree controller, 2D-grid + partitioned 3x3 OLS `Calibrate()` |
| **Tail Histograms** | `hdr_histogram.hpp` | Zero-allocation sub-logarithmic bucket indexing via C++20 `std::bit_width` (`p50`, `p95`, `p99`, `p999`, `max`) |
| **Event Engine** | `engine.{hpp,cpp}`, `main.cpp` | Causal DAG scheduler (`parent_step_id` + `sandbox_wait_ms`), Chunked Prefill + Continuous Batching, `replay` / `sweep` / `calibrate` CLI |

---

## Analytical Roofline Model & Public Datasheet Formulation

*Model basis: **Analytical Roofline Model (NVIDIA H100-SXM5-80GB / A100-SXM4-80GB public datasheets)**.*

For a ragged continuous batch processing $P$ chunked-prefill tokens and $B$ decoding sequences each verifying an EAGLE-3 draft tree of $K$ nodes ($Q = P + B \cdot K$ total target tokens) across tensor-parallel degree $\text{TP}$:

1. **GQA Memory Traffic per Forward Step:**
   $$W_{\text{bytes}} = \frac{b_w}{\text{TP}}\left[L\left(d(d_q + 2 d_{kv}) + d_q d + 3 d \cdot d_{ff}\right) + d \cdot V\right]$$
   $$\text{KV}_{\text{bytes}} = \frac{2 \cdot L \cdot n_{kv} \cdot d_h \cdot b_{kv}}{\text{TP}} \cdot \left(N_{\text{unique\_kv}} + Q\right), \quad \text{Bytes}_{\text{step}} = W_{\text{bytes}} + \text{KV}_{\text{bytes}} + \text{Act}_{\text{bytes}}(Q)$$
   where $N_{\text{unique\_kv}}$ reflects physical HBM KV deduplication across RadixTree shared prefixes (e.g., GRPO group rollouts).

2. **Ragged Causal & Tree-Verification FLOPs:**
   $$\text{FLOPs}_{\text{step}} = \frac{2 P_{\text{active}}}{\text{TP}} Q + \frac{4 L n_q d_h}{\text{TP}}\left[P \bar{C}_p + \frac{P(P/S_p + 1)}{2} + K C_d + B\frac{K(K+1)}{2}\right]$$

3. **Roofline Step Time & Hardware Calibration (`--calibrate-csv`):**
   $$T_{\text{step}}(\eta_{\text{comp}}, \eta_{\text{mem}}, \tau_0) = \tau_0 + \max\!\left(\frac{\text{FLOPs}_{\text{step}}}{\text{PeakFLOPS} \cdot \eta_{\text{comp}}},\; \frac{\text{Bytes}_{\text{step}}}{\text{BW}_{\text{HBM}} \cdot \eta_{\text{mem}}}\right) + T_{\text{draft}}(D)$$
   Given empirical profiler samples $\{(Q_i, B_i, N_{\text{kv},i}, K_i, T_{\text{meas},i})\}$, `RooflineModel::Calibrate` solves the piecewise-linear least-squares problem in $(c_1 = \eta_{\text{comp}}^{-1}, c_2 = \eta_{\text{mem}}^{-1}, \tau_0)$ via coarse 2D grid initialization followed by alternating partitioned $3 \times 3$ normal equations.

| Preset | Peak Dense FP16/BF16 | HBM Capacity / BW | Unidirectional PCIe Payload | Ridge Intensity ($\eta_c=0.78, \eta_m=0.82$) |
| :--- | :---: | :---: | :---: | :---: |
| **`H100-SXM5-80GB`** | `989.5 TFLOPS` | `80 GiB` / `3,350 GB/s` | Gen5 x16 (`56 GB/s` eff / `64 GB/s` raw) | `280.9 FLOPs/Byte` |
| **`A100-SXM4-80GB`** | `312.0 TFLOPS` | `80 GiB` / `2,039 GB/s` | Gen4 x16 (`26 GB/s` eff / `32 GB/s` raw) | `145.4 FLOPs/Byte` |

---

## Microbenchmark Results (`bench_radix`)

Measured locally on **Apple M4 Pro (macOS arm64, AppleClang 21.0.0, `-O3 -DNDEBUG`)** via `./build/bench_radix`:

| Microbenchmark Kernel | Throughput / Latency | Notes |
| :--- | :---: | :--- |
| **O(1) Slab `Allocate + Release`** | **`4.03 ns/op`** | Intrusive free-list roundtrip, zero heap allocation |
| **O(1) Slab `CoW Retain + Detach + Release`** | **`3.79 ns/op`** | Shared prefix clone + reference release |
| **`alignas(64)` RadixTree Lookup (64 pages / 4k tok)** | **`51.15 ns/op`** | 16-branch compressed arena Patricia trie |
| **`alignas(64)` RadixTree Lookup (256 pages / 16k tok)** | **`198.73 ns/op`** | Deep contiguous compressed edge scan |
| **HDR Histogram `Record` (`std::bit_width`)** | **`0.71 ns/op`** | Fixed 704-bucket sub-logarithmic latency tracker |
| **Full Discrete-Event Engine Replay** | **`15,765 steps/s`** | **`38,231 batch_ticks/s`** across 20 multi-turn trajectories |

---

## Quick Start & One-Command Reproduction

### 1. Build Release, Run Invariant Unit Tests & Microbenchmarks

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/bench_radix
```

### 2. Verify Zero Memory/UB Errors with ASan + UBSan

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DKVSIM_ENABLE_ASAN=ON
cmake --build build-asan --parallel
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ASAN_OPTIONS=halt_on_error=1 ctest --test-dir build-asan --output-on-failure
```

### 3. Replay SWE-bench Multi-Turn + GRPO Trace & Fit Calibration CSV

```bash
# Replay 322-step multi-turn Coding Agent + GRPO tree trace
./build/kvsim replay \
  --trace traces/swebench_multi_turn.jsonl \
  --hw h100 --model qwen32b \
  --policy lease-prefetch --compaction page-aligned --eagle dynamic

# Fit analytical Roofline efficiencies (eta_comp, eta_mem, launch_us) to profiler CSV
./build/kvsim calibrate --emit-sample-csv build/sample_profile.csv --calibrate-csv build/sample_profile.csv
```

### 4. Reproduce All 3 SVG Ablation Figures

```bash
python3 scripts/plot_ablations.py
```

---

## Core Verified Invariants (`tests/test_invariants.cpp`)

1. **Dual-Tier Page Conservation & Zero Leak:** `allocated(tier) + free_list_len(tier) == capacity(tier)` holds across 3,000 randomized `Allocate`, `Retain`, `CowDetach`, `MigrateTier`, and `Release` operations with 0 leaked slabs.
2. **Pin Safety & Active-Path Protection:** Pages with `pin_count > 0` (active batch execution or in-flight DMA) and active insertion paths are provably immune to eviction or pruning under 10$\times$ HBM oversubscription.
3. **Page-Aligned Prefix Invalidation Determinism:** `PageAlignedAnchor` bit-exactly preserves 100% of frozen anchor/trunk `BlockHash`es across repeated compactions, reducing recomputed prefill by $>2\times$–$4\times$ over unaligned rolling summaries.
4. **Full-Duplex PCIe Bandwidth Upper Bound:** Concurrent H2D prefetches and D2H demotions execute independently on full-duplex lanes while strictly satisfying $\text{Bytes}_{\text{dir}} / \Delta t \le \text{BW}_{\text{dir}}$ on Gen4 and Gen5 links.
5. **EAGLE-3 Roofline Monotonic Backoff & OLS Calibration Accuracy:** Selected tree size $K^*(B)$ is monotonically non-increasing across $B \in [1, 96]$, and `Calibrate()` recovers ground-truth $(\eta_{\text{comp}}, \eta_{\text{mem}})$ with $R^2 > 0.999$ and $\text{MAPE} < 1.5\%$.

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Songlin Du.
