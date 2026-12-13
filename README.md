# CertSplash

**Unified $\alpha$-Entmax Flash Attention & Split-K Exact / GQA Paged KV Decode**

CertSplash is a unified Triton kernel library for $\alpha$-entmax adaptive sparse attention covering **training**, **long-context prefill**, **vLLM-compatible paged KV-cache decoding**, and **1D row-wise entmax**, engineered for **real post-RoPE LLM workloads** without relying on synthetic key clustering.

---

## Key Innovations

1. **1-Pass Fused Threshold+Mask Prefill & Sparse Training (`certsplash_attn`)**:
   - Replaces AdaSplash-2's 3–4 full dense $O(N^2)$ `QK^T` threshold passes with a single fused threshold+mask kernel using native 32-bit `uint32` (4×8-bit) block histograms widened to 8×16-bit `(h0, h1)` `uint64` (1 KB persistent register state vs AdaSplash-2's 32 KB) and conditional histogram shifting.
   - Dynamic `NEED_BACKWARD` skips `out2` completely during inference, and runtime block loops keyed only on `H_DIM` eliminate AdaSplash-2's multi-minute per-seqlen compilation stalls.
   - Full feature parity: **causal & non-causal**, **GQA**, **varlen**, **ALiBi**, arbitrary non-power-of-2 sequence lengths, IEEE FP32 support when TF32 is disabled, and $\alpha \in \{1.5, 2.0, 4/3\}$ + generic $\alpha \in (1, 2]$.
   - Defaults to `use_bound_pruning=False` (zero metadata overhead on real post-RoPE keys, where Box/Sphere block bounds are loose due to RoPE rotation), with optional `use_bound_pruning=True` (exact Active-Set Box pruning, matching unpruned FP32 within solver tolerance) for spatially clustered KV workloads.

2. **2-Launch Fused Split-K Exact FlashEntmax Decode (`certsplash_decode`, `mode="exact"`)**:
   - Exploits the exact mathematical identity $\tau^* \ge \max(z) - 1$ for all $\alpha > 1$ in scaled score units $z = (\alpha - 1)\,\frac{q \cdot k}{\sqrt{d}}$ (equivalently $\frac{q \cdot k}{\sqrt{d}} > \max\!\left(\frac{q \cdot k}{\sqrt{d}}\right) - \frac{1}{\alpha - 1}$ in unscaled logit units), with a **lazy** register-resident Active-Set split-max lower bound $\tau^*(\text{split\_max}) \le \tau^*$ (`use_split_max_lb=True`, default):
     - **Launch 1**: Grid `(B, H_kv, NUM_SPLITS)` scans `K` pages ONCE per KV head via Tensor Cores (0 `V` reads, 0 metadata bytes), storing scaled scores $z$ (plus scaled ALiBi bias if enabled) and per-split maxima.
     - **Launch 2**: Grid `(B, H_q)` scans `SCORES_BUF` once for `z > max(z) - 1`. On typical heads (`<= 1024` candidates), it pays **zero** split-max LB overhead, solves exact $\tau^*$ in registers (early-exit safeguarded Halley, up to 12 steps), and gathers **only the truly active `V` rows**. On flat-logit overflow (`> 1024` candidates), it lazily tightens `t_lo` via the certified split-max lower bound, compacts surviving `(z, pos)` in-place with a 16-bin histogram warm-start, returns to the register path if `<= 1024` survive, or runs histogram-warm-started Halley + 16-row-batched active-`V` gather strictly over the compacted candidates — preserving exactness with **no approximation beyond FP16/FP32 rounding**.
     - *Realistic HBM ceiling:* Launch 1 moves `K` + `SCORES_BUF` writes at ~198 GB/s vs ~227 GB/s for FlashDecoding SDPA on L4, giving a realistic ceiling of **~1.6–1.7×** on sparse heads (achieved **1.49×–1.57×** from 16K–128K and `B=1..8`), while extremely flat generic-`pow` fallback regimes with tens of thousands of active `V` rows (e.g., $\sigma=0.3, \alpha=1.25$) run slower than dense SDPA (~`1.9×` slower at 64K).
   - **CUDA-Graph capturability**: `CertPagedKVCache.append()` uses a single zero-sync fixed-grid fused append + conditional metadata refresh kernel with an in-kernel capacity overflow guard (writes beyond `capacity_tokens` are dropped safely, `seq_lens` is clamped, and `overflow_flag` is set). With preallocated `max_seq_len` and static I/O buffers, Split-K `mode="exact"` (`live_pages > 32`) reads `seq_lens` dynamically from GPU and captures/replays with both `append_cache=True` and `append_cache=False` (call `cache.sync_host()` after graph replays to sync host `seq_lens_host` and check `overflow_flag`); short-context exact (`live_pages <= 32`), `mode="topk"`, and `mode="certified"` capture with `append_cache=False`.
   - Also provides `mode="topk"` (GQA-grouped page scoring + register-SRAM decode) and `mode="certified"` (per-head Exact Support Certificate repair for clustered KV / Needle-in-a-Haystack).

3. **Fast 1D/Row Triton Entmax (`cert_entmax`, `cert_entmax15`, `cert_sparsemax`)**:
   - Single-pass online 16-bin SRAM histogram + safeguarded Halley-Newton-Bisection (`~1e-7` FP32 accuracy vs FP64 oracle).

---

## Installation

Requires Python $\ge 3.10$, PyTorch $\ge 2.4$, Triton $\ge 3.0$, and a CUDA GPU.

```bash
uv pip install -e .
```

---

## Quick Start

```python
import torch
from certsplash import CertPagedKVCache, certsplash_attn, certsplash_decode

# 1. Prefill / Training Attention (real post-RoPE default: niter=2, use_bound_pruning=False)
out = certsplash_attn(q, k, v, alpha=1.5, is_causal=True)
out.sum().backward()

# 2. Paged KV-Cache Decode (vLLM layout)
cache = CertPagedKVCache(page_size=16, max_seq_len=65536)
cache.initialize(k_prefill, v_prefill)  # [B, H_kv, S, D]

# Exact global entmax (no approximation beyond FP16 rounding, 0 metadata; zero-sync append & CUDA-Graphable with preallocated max_seq_len)
out_exact = certsplash_decode(q_step, cache, k_new, v_new, alpha=1.5, mode="exact")

# Fixed-budget GQA Top-K mode
out_topk = certsplash_decode(q_step, cache, alpha=1.5, mode="topk", topk_pages=32, append_cache=False)
```

---

## Verified NVIDIA L4 GPU Benchmarks

Measured on a single **NVIDIA L4** GPU (SM 8.9, 48 MB L2, ~300 GB/s HBM2e peak, PyTorch 2.14.1+cu130, Triton 3.8.0) against `adasplash==0.2.2`, `entmaxkv==0.2.0`, and PyTorch FlashAttention-2 / FlashDecoding SDPA (`pytorch_flash::flash_fwd_splitkv_kernel`). Multi-GPU / Hopper–Ampere (A100/H100) scaling is not yet measured. Real-LLM evaluations cover all 28 layers of softmax-trained `Qwen/Qwen2.5-1.5B` (with drop-in quality/PPL metrics) and a 16-layer $\alpha = 4/3$ continual-pretrained Llama-1B checkpoint.

### 1. Cold-L2 (128 MB Flushed) Synthetic-Gaussian Unclustered Llama-3-8B Decode (`Hq=32, Hkv=8, D=128, page=16, topk=32`)

**A. `B = 1` vs. Baselines (`4K–64K`, CUDA-Graph medians with 128 MB L2 flush; `torch.profiler` for L1/L2 breakdown & EntmaxKV-Gaussian):**

| `SEQ_LEN` | `K` / `K+V` | Dense SDPA ms (GB/s) | **CertSplash-Exact ms (L1 / L2)** | Exact vs SDPA | EntmaxKV-TopK ms | **CertSplash-TopK ms** | EntmaxKV-Gaus (Prof) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 8.4 / 16.8 MB | 0.108 (155.6) | **0.085** (0.067 / 0.015) | **1.27×** | 0.076 | 0.092 | 0.123 ms |
| 16,384 | 33.6 / 67.1 MB | 0.375 (179.0) | **0.244** (0.214 / 0.023) | **1.54×** | 0.113 | 0.130 | 0.280 ms |
| 32,768 | 67.1 / 134.2 MB | 0.676 (198.6) | **0.455** (0.418 / 0.030) | **1.49×** | 0.149 | 0.159 | 0.398 ms |
| 65,536 | 134.2 / 268.4 MB | 1.184 (226.7) | **0.780** (0.716 / 0.055) | **1.52×** | 0.208 | 0.214 | 0.507 ms |

**B. Long-Context (`128K`) and Batched (`B > 1`, including `SCORES_BUF` L2 spill > 48 MB), apples-to-apples CUDA-Graph cold-L2 (`σ=2.5, α=1.5`):**

| `B` | `S` | `K+V` (MB) | `SCORES_BUF` (MB) | Dense SDPA ms | **CertSplash-Exact ms (L1 / L2)** | Exact vs SDPA |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 65,536 | 268.4 | 8.4 | 1.186 | **0.796** (0.697 / 0.074) | **1.49×** |
| 1 | 131,072 | 536.9 | 16.8 | 2.192 | **1.440** (1.291 / 0.120) | **1.52×** |
| 4 | 16,384 | 268.4 | 8.4 | 1.184 | **0.767** (0.702 / 0.039) | **1.54×** |
| 8 | 16,384 | 536.9 | 16.8 | 2.195 | **1.434** (1.296 / 0.087) | **1.53×** |
| 16 | 16,384 | 1,073.7 | 33.6 | 5.212 | **2.587** (2.387 / 0.162) | **2.02×** |
| 4 | 65,536 | 1,073.7 | 33.6 | 4.223 | **2.697** (2.507 / 0.151) | **1.57×** |
| 8 | 65,536 | 2,147.5 | **67.1 *(>48 MB L2)*** | 8.263 | **5.284** (4.859 / 0.322) | **1.56×** |

*Even when `SCORES_BUF` spills L2 completely (`67.1 MB > 48 MB` at `B=8, S=65K`), Launch 2 stays at 6% of total time (`0.322 ms`) and exact speedup holds at **1.56×**, because `SCORES_BUF` is only `3.1%` of `K+V` bytes (`6.25%` round-trip write+read at GQA=4). Launch 1 reaches 198–235 GB/s vs SDPA's 227–260 GB/s, placing the realistic L4 speedup ceiling around **1.6–1.7×**.*

### 2. Fallback-Regime & Lazy Split-Max LB Benchmark (`S=65,536, Hq=32, Hkv=8, D=128`, Cold-L2 `torch.profiler` L1 + L2)

In-place candidate compaction + 16-bin histogram warm-start + 16-row-batched active-`V` gather + single-`log2/exp2` generic moments eliminate the old 1.1–1.4 ms uncompacted fallback penalty (Launch 2 drops **3.8×–7.8×**), while lazy `use_split_max_lb=True` adds **0.0 µs** on peaked heads:

| `σ` | `α` | `LB` | `fb` / `max_c` (`max_act`) | Old L2 → **New L2 ms** | Old Total → **New Total ms** | vs Dense SDPA (`1.18 ms`) |
|---:|---:|---|---|---:|---:|---:|
| 2.5 | 1.50 | False / **True (lazy)** | `0/32` / `79` | — / **0.073 vs 0.074** | — / **0.771 vs 0.770** | **1.53× faster** *(0 µs LB tax)* |
| 1.0 | 1.50 | False | `7/32` / `2,069` (`49`) | 1.165 → **0.182** *(6.4×)* | 1.863 → **0.879** | **1.34× faster** |
| 1.0 | 1.50 | **True (lazy)** | `0/32` / `1,018` (`49`) | 0.081 → **0.160** | 0.780 → **0.858** | **1.38× faster** |
| 0.3 | 1.50 | False | `32/32` / `65,381` (`296`) | 1.389 → **0.363** *(3.8×)* | 2.087 → **1.061** | **1.11× faster** |
| 0.3 | 1.50 | **True (lazy)** | `32/32` / `6,684` (`296`) | 1.343 → **0.171** *(7.8×)* | 2.040 → **0.869** | **1.36× faster** *(2.1× faster L2 vs noLB)* |
| 0.3 | 2.00 | False | `31/32` / `19,990` (`22`) | 1.257 → **0.202** *(6.2×)* | 1.956 → **0.900** | **1.31× faster** |
| 0.3 | 2.00 | **True (lazy)** | `0/32` / `989` (`22`) | 0.066 → **0.112** | 0.765 → **0.809** | **1.46× faster** |
| 0.3 | 1.25 | **True (lazy)** | `32/32` / `65,536` (`20,723`) | 4.472 → **1.596** *(2.8×)* | 5.171 → **2.295** | **1.94× slower** *(32% V rows active + `pow`)* |

*Note:* Every flat-logit $\alpha \in \{1.5, 2.0\}$ full-fallback case now beats dense SDPA (`0.81–1.06 ms` vs `1.18 ms`). On extreme generic-`pow` flat heads with huge active support (`σ=0.3, α=1.25`, `20,723` active `V` rows/head), exact mode remains ~**1.94× slower** than dense SDPA (`2.30 ms` vs `1.18 ms`).

### 3. Broadened Real-LLM Decode Audit (All 28 Layers of `Qwen/Qwen2.5-1.5B`, Entmax-4/3 CPT 1B, & Drop-In Quality)

**A. All 28 layers (336 heads) of `Qwen/Qwen2.5-1.5B` (`Hq=12, Hkv=2, D=128`) across code, prose, and passkey retrieval (`16K–64K`), plus flatter-head probes:**

| Model / Prompt | `S` | `α` | `cand` `p50/p95/p99/max` (`noLB max`) | `fb` (`noLB→lazyLB`) | `act` `p50/p99/max` | Err vs FP64 (`abs` / `rel_inf` / `rel_L2`) | `cos(em, sm)` mean | Cold-L2 `L2/L14/L25` ms (`SDPA` → `noLB` / `lazyLB`) |
|---|---:|---:|---|---:|---|---|---:|---|
| `Qwen2.5` code | 16K | 1.50 | `2 / 24 / 66 / 306` (`306`) | `0 → 0 / 336` | `2 / 19 / 26` | `3.91e-3 / 9.71e-4 / 5.53e-4` | 0.758 | — |
| `Qwen2.5` prose | 16K | 1.50 | `2 / 14 / 24 / 43` (`43`) | `0 → 0 / 336` | `2 / 12 / 19` | `5.86e-3 / 1.76e-3 / 6.92e-4` | 0.700 | `0.118` → `0.087 / 0.087` (**1.35×**) |
| `Qwen2.5` prose | 16K | 1.25 | `9 / 50 / 164 / 957` (`1,564`) | `1 → 0 / 336` | `8 / 46 / 286` | `3.74e-3 / 4.11e-4 / 2.56e-4` | 0.810 | — |
| `Qwen2.5` prose | 16K | 2.00 | `1 / 7 / 11 / 13` (`13`) | `0 → 0 / 336` | `1 / 4 / 5` | `1.17e-2 / 3.52e-3 / 1.26e-3` | 0.622 | — |
| `Qwen2.5` retrieval | 16K | 1.50 | `3 / 14 / 22 / 148` (`148`) | `0 → 0 / 336` | `3 / 11 / 21` | `3.91e-3 / 8.89e-4 / 5.20e-4` | 0.686 | `0.119` → `0.090 / 0.088` (**1.35×**) |
| `Qwen2.5` prose | 32K | 1.50 | `3 / 23 / 47 / 75` (`75`) | `0 → 0 / 336` | `3 / 15 / 19` | `3.72e-3 / 4.50e-4 / 2.18e-4` | 0.630 | `0.207` → `0.154 / 0.154` (**1.34×**) |
| `Qwen2.5` retrieval | 64K | 1.50 | `3 / 22 / 182 / 302` (`302`) | `0 → 0 / 336` | `2 / 17 / 20` | `3.91e-3 / 8.89e-4 / 5.44e-4` | 0.589 | `0.409` → `0.286 / 0.285` (**1.43×**) |
| `Qwen2.5` `logits/2` | 64K | 1.50 | `14 / 188 / 498 / 825` | `6 → 0 / 336` | — | — | — | *(simulated flatter heads)* |
| `Qwen2.5` `logits/4` | 64K | 1.50 | `140 / 856 / 1,473 / 3,619` | `90 → 5 / 336` | — | — | — | *(simulated flatter heads)* |
| `entmax43-1B` CPT (`D=64`, 512h) | 16K | 4/3 | `10 / 409 / 657 / 786` (`2,805`) | `6 → 0 / 512` | `8 / 124 / 219` | `rel_L2 = 2.41e-4` | — | `std p50=1.93` *(flatter than Qwen2.5)* |

**B. Drop-in Quality Caution (Unadapted Softmax-Trained `Qwen/Qwen2.5-1.5B`, 2,048-token prose, no fine-tuning):**

CertSplash computes **exact** $\alpha$-entmax, which is a *different attention operator* than softmax. Dropping $\alpha \ge 1.25$ directly into an unadapted softmax-trained checkpoint degrades perplexity and shifts head outputs (`cos(em, sm) = 0.59–0.76` at $\alpha = 1.5$); production use requires entmax pretraining or continual fine-tuning:

| Attention Operator | Native Softmax | Drop-in $\alpha = 1.05$ | Drop-in $\alpha = 1.10$ | Drop-in $\alpha = 1.25$ | Drop-in $\alpha = 1.50$ | Drop-in $\alpha = 2.00$ |
|---|---:|---:|---:|---:|---:|---:|
| Prose PPL (2,048 tok) | **3.15** | 3.22 | 3.43 | 4.15 | 5.77 | 14.81 |
| Next-token Top-1 Agreement | 100.0% | 94.5% | 90.5% | 81.9% | 71.5% | 52.0% |

### 4. Real `Qwen/Qwen2.5-1.5B` Layer 14 Prefill & Training (`B=1, Hq=12, Hkv=2, D=128, fp16, causal, alpha=1.5`)

| `N_CTX` | `bmask` Active Tiles | Prefill: SDPA / AS2(`n=2`) / **CS(`n=2`)** | Prefill vs AS2 | Training: SDPA / AS2(`n=2`) / **CS(`n=2`)** | Train vs AS2 / SDPA |
|---:|---:|---:|---:|---:|---:|
| 1,024 | — | 0.097 / 0.461 / **0.338 ms** | **1.36×** | 0.620 / 1.439 / **1.302 ms** | **1.11×** / 0.48× |
| 2,048 | — | 0.239 / 1.032 / **0.799 ms** | **1.29×** | 0.994 / 2.116 / **2.041 ms** | **1.04×** / 0.49× |
| 4,096 | 24.54% | 0.782 / 3.184 / **1.736 ms** | **1.83×** | 4.083 / 5.516 / **4.204 ms** | **1.31×** / 0.97× |
| 8,192 | 13.30% | 3.219 / 11.164 / **5.127 ms** | **2.18×** | 14.912 / 17.269 / **10.985 ms** | **1.57×** / **1.36×** |
| 16,384 | 8.19% | 14.447 / 42.202 / **18.076 ms** | **2.33×** | 56.300 / *(>3m compile)* / **31.067 ms** | — / **1.81×** |

---

## Reproducing Verification & Benchmarks

```bash
python benchmarks/verify_correctness.py
python benchmarks/bench_vs_baselines.py
```

For a full audit log of post-v0.4 kernel fixes, flat-logit & fallback benchmarks, and manuscript revision notes, see [`docs/PAPER_REVISION_NOTES.md`](docs/PAPER_REVISION_NOTES.md).
