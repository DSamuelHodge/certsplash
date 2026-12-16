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
   - Exploits the exact mathematical identity $\tau^* \ge \max(z) - 1$ for all $\alpha > 1$ in scaled score units $z = (\alpha - 1)\,\frac{q \cdot k}{\sqrt{d}}$ (equivalently $\frac{q \cdot k}{\sqrt{d}} > \max\!\left(\frac{q \cdot k}{\sqrt{d}}\right) - \frac{1}{\alpha - 1}$ in unscaled logit units), eagerly tightened in registers via the provable Active-Set split-max lower bound $\tau^*(\text{split\_max}) \le \tau^*$ (`use_split_max_lb=True`, default):
     - **Launch 1**: Grid `(B, H_kv, NUM_SPLITS)` scans `K` pages ONCE per KV head via Tensor Cores (0 `V` reads, no persistent metadata), storing scaled scores $z$ (plus scaled ALiBi bias if enabled) into transient per-step workspace (`SCORES_BUF`, ~3.1% of `K+V` bytes at GQA=4) and per-split maxima (`SPLIT_MAX`).
     - **Launch 2**: Grid `(B, H_q)` tightens `t_lo_filter >= max(z) - 1` up front in registers via the certified split-max lower bound (same-seed A/B shows eager LB beats lazy LB on both peaked heads—by cutting Pass-1 candidate writes—and borderline/overflowing heads—by avoiding a second scan), scans `SCORES_BUF` once, solves exact $\tau^*$ in registers (early-exit safeguarded Halley, up to 12 steps), and gathers **only the truly active `V` rows**. On overflow (`> 1,024` survivors), it compacts surviving `(z, pos)` in-place into private per-CTA `SCORES_BUF` / `FB_POS` with a 16-bin histogram warm-start, runs early-exit Halley strictly over the compacted subset, and gathers active `V` rows in 16-row-batched `(16, D)` tiles — preserving exactness with **no approximation beyond FP16/FP32 rounding**.
     - *Realistic HBM ceiling & fallback slowdown:* On a single NVIDIA L4, Launch 1 moves `K` + `SCORES_BUF` writes at ~198–235 GB/s vs ~227–260 GB/s for dense SDPA/FlashInfer, placing the realistic sparse-head ceiling at **~1.6–1.7×** (achieved **1.21×–1.57×** vs contiguous SDPA and **1.19×–1.62×** vs paged FlashInfer across `4K–128K`, `B=1..8`; **1.47×–1.57×** / **1.50×–1.62×** at `16K–128K`). Under the eager default (`use_split_max_lb=True`), all tested $\alpha \in \{1.5, 2.0\}$ flat-logit fallback cases remain faster than dense SDPA (**`0.76–0.87 ms`** vs `1.184 ms`; `0.88–1.07 ms` with LB off); exact mode runs slower than dense SDPA (**`1.98×` slower** under the eager default: `2.344 ms` vs `1.184 ms`; `2.291 ms` / `1.94×` slower with LB off) on extreme generic-`pow` flat regimes such as **$\alpha = 1.25, \sigma = 0.3$ where 32% of `V` rows (`20,723 / 65,536`) are active**. You can detect fallback heads at runtime via `out, stats = certsplash_decode(..., return_stats=True)` (`stats["fallback_heads"]`, `stats["max_cand_count"]`).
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

# Exact global entmax (no approximation beyond FP16 rounding, no persistent metadata; zero-sync append & CUDA-Graphable with preallocated max_seq_len)
out_exact, stats = certsplash_decode(q_step, cache, k_new, v_new, alpha=1.5, mode="exact", return_stats=True)
# Check for flat-logit fallback heads (e.g. generic-pow alpha=1.25 with dense active V support):
# stats["fallback_heads"] > 0 or stats["max_cand_count"] > 1024

# Fixed-budget GQA Top-K mode
out_topk = certsplash_decode(q_step, cache, alpha=1.5, mode="topk", topk_pages=32, append_cache=False)
```

---

## Verified NVIDIA L4 GPU Benchmarks

Measured on a single **NVIDIA L4** GPU (SM 8.9, 48 MB L2, ~300 GB/s HBM2e peak, PyTorch 2.14.1+cu130, Triton 3.8.0) against `adasplash==0.2.2`, `entmaxkv==0.2.0`, `flashinfer==0.7.7` (paged KV decode), and PyTorch FlashAttention-2 / FlashDecoding SDPA (`pytorch_flash::flash_fwd_splitkv_kernel`). Multi-GPU / Ampere–Hopper (A100/H100) scaling is not yet measured. Real-LLM evaluations cover all 28 layers of softmax-trained `Qwen/Qwen2.5-1.5B` (with drop-in quality/PPL metrics) and all 16 layers of a continual-pretrained $\alpha = 4/3$ Llama-1B checkpoint.

### 1. Cold-L2 (128 MB Flushed) Synthetic-Gaussian Unclustered Llama-3-8B Decode (`Hq=32, Hkv=8, D=128, page=16, topk=32`)

**A. `B = 1` vs. EntmaxKV & Dense SDPA (`4K–64K`, CUDA-Graph medians with 128 MB L2 flush; `torch.profiler` for L1/L2 breakdown & EntmaxKV-Gaussian):**

| `SEQ_LEN` | `K` / `K+V` | Dense SDPA ms (GB/s) | **CertSplash-Exact ms (L1 / L2)** | Exact vs SDPA | EntmaxKV-TopK ms | **CertSplash-TopK ms** | EntmaxKV-Gaus (Prof) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 8.4 / 16.8 MB | 0.108 (155.6) | **0.085** (0.067 / 0.015) | **1.27×** | 0.076 | 0.092 | 0.123 ms |
| 16,384 | 33.6 / 67.1 MB | 0.375 (179.0) | **0.244** (0.214 / 0.023) | **1.54×** | 0.113 | 0.130 | 0.280 ms |
| 32,768 | 67.1 / 134.2 MB | 0.676 (198.6) | **0.455** (0.418 / 0.030) | **1.49×** | 0.149 | 0.159 | 0.398 ms |
| 65,536 | 134.2 / 268.4 MB | 1.184 (226.7) | **0.780** (0.716 / 0.055) | **1.52×** | 0.208 | 0.214 | 0.507 ms |

**B. Long-Context (`4K–128K`) and Batched (`B > 1`, including `SCORES_BUF` L2 spill > 48 MB) vs. Contiguous SDPA and Paged `FlashInfer 0.7.7` (`BatchDecodeWithPagedKVCacheWrapper`, best of TC/CC, NHD `page=16`), apples-to-apples CUDA-Graph cold-L2 (`σ=2.5, α=1.5`):**

| `B` | `S` | `K+V` (MB) | `SCORES_BUF` (MB) | SDPA (contig) ms | **FlashInfer (paged) ms** | **CertSplash-Exact (paged) ms** | vs SDPA | **vs FlashInfer** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4,096 | 16.8 | 0.5 | 0.115 | 0.113 | **0.095** | **1.21×** | **1.19×** |
| 1 | 16,384 | 67.1 | 2.1 | 0.384 | 0.387 | **0.245** | **1.57×** | **1.58×** |
| 1 | 32,768 | 134.2 | 4.2 | 0.679 | 0.694 | **0.461** | **1.47×** | **1.50×** |
| 1 | 65,536 | 268.4 | 8.4 | 1.185 | 1.219 | **0.785** | **1.51×** | **1.55×** |
| 1 | 131,072 | 536.9 | 16.8 | 2.194 | 2.275 | **1.463** | **1.50×** | **1.56×** |
| 4 | 16,384 | 268.4 | 8.4 | 1.187 | 1.214 | **0.768** | **1.55×** | **1.58×** |
| 8 | 16,384 | 536.9 | 16.8 | 2.198 | 2.268 | **1.405** | **1.56×** | **1.61×** |
| 16 | 16,384 | 1,073.7 | 33.6 | 5.316<sup>†</sup> | 4.398 | **2.581** | 2.06×<sup>†</sup> | **1.70×** |
| 4 | 65,536 | 1,073.7 | 33.6 | 4.218 | 4.362 | **2.729** | **1.55×** | **1.60×** |
| 8 | 65,536 | 2,147.5 | **67.1 *(>48 MB L2)*** | 8.261 | 8.627 | **5.309** | **1.56×** | **1.62×** |

*<sup>†</sup>The like-for-like speedup across `16K–128K` and `B = 1..8` is **1.5×–1.6×** (**1.50×–1.62×** vs paged FlashInfer). At `B = 16, S = 16K` (1,074 MB KV), PyTorch contiguous SDPA exhibits a 26% dispatch anomaly (`5.316 ms` vs `4.218 ms` at `B = 4, 65K` for identical bytes), whereas FlashInfer stays flat (`4.398` vs `4.362 ms`, `1.70×`). Even when `SCORES_BUF` spills L2 completely (`67.1 MB > 48 MB` at `B = 8, 65K`), Launch 2 stays at 6% (`0.322 ms`) and speedup holds at **1.56×** vs SDPA / **1.62×** vs FlashInfer because `SCORES_BUF` is `3.1%` of `K+V` bytes (`6.25%` round-trip at GQA=4).*

### 2. Fallback-Regime, Same-Seed Split-Max LB A/B, & Exact FP64 Oracle Errors (`S=65,536, Hq=32, Hkv=8, D=128`, Cold-L2 `torch.profiler` L1 + L2)

In-place candidate compaction + 16-bin histogram warm-start + 16-row-batched active-`V` gather + single-`log2/exp2` generic moments cut Launch 2 by **3.8×–7.8×**. Same-seed A/B comparing `LB=False`, `LB=lazy`, and **`LB=True (eager, default)`** confirms eager LB beats lazy LB on both peaked heads (fewer Pass-1 candidate writes: `0.055` vs `0.074 ms`) and borderline/overflowing heads (no second score scan: `0.081` vs `0.161 ms` at `σ=1.0, α=1.5`; `0.066` vs `0.113 ms` at `σ=0.3, α=2.0`), with identical FP64-oracle accuracy across all modes:

| `σ` | `α` | `LB` | `fb` / `max_c` (`max_act`) | Old L2 → **New L2 ms** | Old Total → **New Total ms** | vs Dense SDPA (`1.184 ms`) | Exact FP64 Err (`abs` / `rel_inf` / `rel_L2`) |
|---:|---:|---|---|---:|---:|---:|---|
| 2.5 | 1.50 | False / **Eager** | `0/32` / `79` → **`20`** | — / `0.074` → **`0.055`** | — / `0.771` → **`0.751`** | **1.58× faster** | `9.58e-4` / `2.80e-4` / `1.79e-4` |
| 1.0 | 1.50 | False | `7/32` / `2,069` (`49`) | 1.165 → **0.182** *(6.4×)* | 1.863 → **0.879** | **1.35× faster** | `7.79e-4` / `2.77e-4` / `2.04e-4` |
| 1.0 | 1.50 | **Eager** *(vs Lazy)* | `0/32` / **`106`** *(1,018<sup>‡</sup>)* | — / **`0.081`** *(0.161)* | — / **`0.777`** *(0.857)* | **1.52× faster** | `7.79e-4` / `2.77e-4` / `2.04e-4` |
| 0.3 | 1.50 | False | `32/32` / `65,381` (`296`) | 1.389 → **0.368** *(3.8×)* | 2.087 → **1.066** | **1.11× faster** | `1.76e-4` / `3.00e-4` / `2.08e-4` |
| 0.3 | 1.50 | **Eager** | `32/32` / `6,684` (`296`) | 1.343 → **0.171** *(7.8×)* | 2.040 → **0.868** | **1.36× faster** *(2.15× L2 vs noLB)* | `1.76e-4` / `3.00e-4` / `2.08e-4` |
| 0.3 | 2.00 | False | `31/32` / `19,990` (`22`) | 1.257 → **0.205** *(6.1×)* | 1.956 → **0.902** | **1.31× faster** | `4.86e-4` / `2.51e-4` / `2.06e-4` |
| 0.3 | 2.00 | **Eager** *(vs Lazy)* | `0/32` / **`49`** *(989<sup>‡</sup>)* | — / **`0.066`** *(0.113)* | — / **`0.763`** *(0.810)* | **1.55× faster** | `4.86e-4` / `2.51e-4` / `2.06e-4` |
| 0.3 | 1.25 | False / **Eager** | `32/32` / `65,536` (`20,723`) | 4.472 → **`1.594` / `1.646`** | 5.171 → **`2.291` / `2.344`** | **1.94× / 1.98× slower** *(32% V rows active + `pow`)* | **`3.00e-5` / `2.82e-4` / `2.07e-4`** |

*<sup>‡</sup>Under lazy LB, overflowing heads drop to the exact same `106` / `49` counts as eager LB, while non-overflowing heads (`<= 1,024`) skip LB (keeping `1,018` / `989`) and overflowing heads pay a second score scan (+47–80 µs). Eager LB avoids both and is therefore the default.*

### 3. Broadened Real-LLM Decode Audit (All 28 Layers of `Qwen/Qwen2.5-1.5B`, All 16 Layers of Entmax-4/3 CPT 1B, & Drop-In Quality)

**A. All 28 layers (336 heads) of `Qwen/Qwen2.5-1.5B` (`Hq=12, Hkv=2, D=128`) across code, prose, and passkey retrieval (`16K–64K`), plus all 16 layers (512 heads) of native $\alpha = 4/3$ continual-pretrained `afonso-baldo/1B_cpt_dolmino_entmax43` (`Hq=32, Hkv=8, D=64`) under native $\alpha = 4/3$ prefill:**

| Model / Prompt | `S` | `α` | `cand` `p50/p95/p99/max` (`noLB max`) | `fb` (`noLB→LB`) | `act` `p50/p99/max` | Err vs FP64 (`abs` / `rel_inf` / `rel_L2`) | `cos(em, sm)` | Cold-L2 Decode Latency (`SDPA` → `CertSplash-Exact`) |
|---|---:|---:|---|---:|---|---|---:|---|
| `Qwen2.5` code (336h) | 16K | 1.50 | `2 / 24 / 66 / 306` (`306`) | `0 → 0 / 336` | `2 / 19 / 26` | `3.91e-3 / 9.71e-4 / 5.53e-4` | 0.758 | — |
| `Qwen2.5` prose (336h) | 16K | 1.50 | `2 / 14 / 24 / 43` (`43`) | `0 → 0 / 336` | `2 / 12 / 19` | `5.86e-3 / 1.76e-3 / 6.92e-4` | 0.700 | `L2/14/25`: `0.118` → **`0.087 ms`** (**1.35×**) |
| `Qwen2.5` prose (336h) | 16K | 1.25 | `9 / 50 / 164 / 957` (`1,564`) | `1 → 0 / 336` | `8 / 46 / 286` | `3.74e-3 / 4.11e-4 / 2.56e-4` | 0.810 | — |
| `Qwen2.5` prose (336h) | 16K | 2.00 | `1 / 7 / 11 / 13` (`13`) | `0 → 0 / 336` | `1 / 4 / 5` | `1.17e-2 / 3.52e-3 / 1.26e-3` | 0.622 | — |
| `Qwen2.5` retrieval (336h) | 16K | 1.50 | `3 / 14 / 22 / 148` (`148`) | `0 → 0 / 336` | `3 / 11 / 21` | `3.91e-3 / 8.89e-4 / 5.20e-4` | 0.686 | `L2/14/25`: `0.119` → **`0.088 ms`** (**1.35×**) |
| `Qwen2.5` prose (336h) | 32K | 1.50 | `3 / 23 / 47 / 75` (`75`) | `0 → 0 / 336` | `3 / 15 / 19` | `3.72e-3 / 4.50e-4 / 2.18e-4` | 0.630 | `L2/14/25`: `0.207` → **`0.154 ms`** (**1.34×**) |
| `Qwen2.5` retrieval (336h) | 64K | 1.50 | `3 / 22 / 182 / 302` (`302`) | `0 → 0 / 336` | `2 / 17 / 20` | `3.91e-3 / 8.89e-4 / 5.44e-4` | 0.589 | `L2/14/25`: `0.409` → **`0.285 ms`** (**1.43×**) |
| `Qwen2.5` `logits/2` & `/4` | 64K | 1.50 | `p99=498` (`T=2`), `1,473` (`T=4`) | `6→0` & `90→5 / 336` | — | — | — | *(simulated flatter heads)* |
| **`entmax43-1B` CPT (`D=64`, all 16L / 512h)** | 16K | 4/3 | `10 / 409 / 657 / 793` (`2,895`) | **`8 → 0 / 512`** | `8 / 124 / 219` | `rel_L2 = 2.41e-4` | — | **16L sum:** `3.248` → **`3.105 ms`** (**1.05×** eager; lazy `3.149 ms`, noLB `3.137 ms`) |

*Native `entmax43-1B` per-layer breakdown (`S=16K, D=64, α=4/3`, native entmax-4/3 prefill):* The 8/512 overflowing heads occur on `L8` (`6/32`, `max_c 2895→793`: SDPA `0.200 ms`, Eager `0.216 ms` = `0.93×`, Lazy `0.234 ms`), `L11` (`1/32`, `1199→360`: SDPA `0.204 ms`, Eager `0.196 ms` = `1.04×`, Lazy `0.219 ms`), and `L14` (`1/32`, `1037→272`: SDPA `0.204 ms`, Eager `0.194 ms` = `1.05×`, Lazy `0.213 ms`). The modest 16-layer gain (`1.05×`) reflects both `D = 64` (half the KV bytes of `D = 128`, `K = 16.8 MB`) and wider $\alpha = 4/3$ active support (`max_act = 219` vs `~3` at $\alpha = 1.5$); eager LB outperforms lazy LB by `18–23 µs` on every overflowing layer.

**B. Drop-in Quality Caution (Unadapted Softmax-Trained `Qwen/Qwen2.5-1.5B`, 2,048-token prose, no fine-tuning):**

CertSplash computes **exact** $\alpha$-entmax, which is a *different attention operator* than softmax. Dropping $\alpha \ge 1.25$ directly into an unadapted softmax-trained checkpoint degrades perplexity and shifts head outputs (`cos(em, sm) = 0.59–0.76` at $\alpha = 1.5$); production use requires entmax pretraining or continual fine-tuning:

| Attention Operator | Native Softmax | Drop-in $\alpha = 1.05$ | Drop-in $\alpha = 1.10$ | Drop-in $\alpha = 1.25$ | Drop-in $\alpha = 1.50$ | Drop-in $\alpha = 2.00$ |
|---|---:|---:|---:|---:|---:|---:|
| Prose PPL (2,048 tok) | **3.15** | 3.22 | 3.43 | 4.15 | 5.77 | 14.81 |
| Next-token Top-1 Agreement | 100.0% | 94.5% | 90.5% | 81.9% | 71.5% | 52.0% |

### 4. Post-Hoc `Qwen/Qwen2.5-1.5B` Layer 14 Prefill & Training (`B=1, Hq=12, Hkv=2, D=128, fp16, causal, alpha=1.5`)

| `N_CTX` | `bmask` Active Tiles | Prefill: SDPA / AS2(`n=2`) / **CS(`n=2`)** | Prefill vs AS2 / SDPA | Training: SDPA / AS2(`n=2`) / **CS(`n=2`)** | Train vs AS2 / SDPA |
|---:|---:|---:|---:|---:|---:|
| 1,024 | — | 0.097 / 0.461 / **0.338 ms** | **1.36×** / 0.29× | 0.620 / 1.439 / **1.302 ms** | **1.11×** / 0.48× |
| 2,048 | — | 0.239 / 1.032 / **0.799 ms** | **1.29×** / 0.30× | 0.994 / 2.116 / **2.041 ms** | **1.04×** / 0.49× |
| 4,096 | 24.54% | 0.782 / 3.184 / **1.736 ms** | **1.83×** / 0.45× | 4.083 / 5.516 / **4.204 ms** | **1.31×** / 0.97× |
| 8,192 | 13.30% | 3.219 / 11.164 / **5.127 ms** | **2.18×** / 0.63× | 14.912 / 17.269 / **10.985 ms** | **1.57×** / **1.36×** |
| 16,384 | 8.19% | 14.447 / 42.202 / **18.076 ms** | **2.33×** / 0.80× | 56.300 / *(>3m compile)* / **31.067 ms** | — / **1.81×** |

*Note:* Prefill remains slower than FlashAttention-2 SDPA at every measured length (`3.48×` slower at 1K down to `1.25×` at 16K), and training is slower at $\le 4\text{K}$ (`0.48×–0.97×`), overtaking SDPA at 8K–16K (`1.36×–1.81×`). Adding `return_stats: bool = False` compiles out completely via `TRACK_PRUNE_STATS: tl.constexpr = False`, leaving the $\alpha = 1.5$ prefill/training kernels unchanged.

### 5. Certified Exact-Q8 (`mode="exact_q8"`), Shared-KV ($K = V$), Diffuse Optimizations, & Live `EntmaxKV` Comparison

- **Diffuse-Regime Optimizations:** Added pure-FMA polynomial specializations for $\alpha = 1.25$ ($\beta = 4$) and $\alpha = 1.2$ ($\beta = 5$) in `certsplash/entmax_ops.py` (eliminating SFU `log2/exp2`), plus an `n_act <= 1024` crossover gate in `certsplash/decode_attn.py` that routes truly diffuse KV groups (`n_act > 1024`) to a GQA-grouped Split-K FP32 `V` contraction (`_splitk_exact_diffuse_v_kernel` + `_splitk_exact_diffuse_reduce_kernel`). On L4 (`S=65,536, σ=0.3, α=1.25`), post-L1 latency dropped from `1.646 ms` → **`1.007 ms`** (**1.63× faster**, total `2.344` → **`1.713 ms`**) with exact FP64 oracle agreement (`3.00e-5`).
- **First-Class Shared-KV ($K = V$, arXiv:2606.04032):** `CertPagedKVCache(..., shared_kv=True)` allocates `[1, num_blocks, page_size, H_kv, D]` (**2.0× KV-cache VRAM reduction**), aliases `v_cache` to `k_cache`, supports `initialize(k)` / `append(k_new)` with `v_new=None`, and skips redundant `V` writes. Under `K = V`, 1-pass Softmax `SDPA(K, K)` reuses `K` in SRAM as `V` for free (`1.0 × B_K` HBM floor: `0.678 ms` at 65K, `1.181 ms` at 128K), matching FP16 `CS-Exact`'s `1.0 × B_K` scan.
- **Certified Exact-Q8 (`mode="exact_q8"`):** Breaks below **both** `SDPA(K, V)` (`2 B_K`) and Shared-KV `SDPA(K, K)` (`1 B_K`) with **zero approximation beyond FP16/FP32 rounding**: `CertPagedKVCache(..., quantize_k=True)` stores a **mean-centered, Hadamard-rotated** contiguous HND INT8 shadow cache (`0.5 B_K`), stripping LLM key-bias DC norms ($\tilde{k}_j = k_j - \mu_{b,h}$) and spreading channel outliers uniformly via the exact orthogonal Sylvester Hadamard matrix $H = H_{\text{sign}}/\sqrt{D}$. Launch 1 scans INT8 `K` via native **INT8×INT8 Tensor Cores** (`tl.dot(q_i8, tl.trans(k_q8))`) with provable Cauchy-Schwarz error bounds $\delta = (\alpha - 1)(\|\hat{q}_H\|_2\|\tilde{k}_H - \hat{\tilde{k}}_H\|_2 + \|q_H - \hat{q}_H\|_2\|\tilde{k}_H\|_2)/\sqrt{d}$ (exact scalar bias $q \cdot \mu_{b,h}$ precomputed outside Launch 1 for full SM occupancy); Launch 2 re-scores **only** the tiny certified candidate superset against exact FP16 `K_CACHE`, solves exact $\tau^*$ in registers, and gathers only active `V` rows. Verified on L4 (`err_q8 == err_fp16` to all 3 digits across $\alpha \in \{1.25, 1.5, 2.0\}$, CUDA-Graph `append_cache=True` `rel_inf = 2.83e-4`):

| Config (`Llama-3-8B`, $\sigma=2.5, \alpha=1.5$) | `SDPA(K, V)` | `SDPA(K, K)` | `CS-Exact(FP16)` | **`CS-Exact-Q8` (sep / sh)** | **vs `SDPA(K,V)`** | **vs `SDPA(K,K)`** |
|---|---:|---:|---:|---:|---:|---:|
| `B=1, S=16,384` | 0.370 ms | 0.194 ms | 0.223 ms | **0.179 / 0.190 ms** | **2.06×** | **1.02×** *(1.08× sep)* |
| `B=1, S=32,768` | 0.677 ms | 0.375 ms | 0.426 ms | **0.310 / 0.310 ms** | **2.18×** | **1.21×** |
| `B=1, S=65,536` | 1.182 ms | 0.675 ms | 0.890 ms | **0.550 / 0.634 ms** | **2.15×** | **1.06×** *(1.23× sep)* |
| `B=1, S=131,072` | 2.192 ms | 1.176 ms | 1.610 ms | **1.101 / 1.106 ms** | **1.99×** | **1.06×** |
| `B=4, S=65,536` | 4.216 ms | 2.185 ms | 3.045 ms | **1.679 / 2.006 ms** | **2.51×** | **1.09×** *(1.30× sep)* |
| `B=8, S=65,536` | 8.254 ms | 4.268 ms | 5.901 ms | **3.264 / 3.855 ms** | **2.53×** | **1.11×** *(1.31× sep)* |

- **Real-LLM Post-RoPE Audit (`benchmarks/bench_cert_q8_real_llm.py`, NVIDIA L4, `0 / 848` fallback heads):**
  - `Qwen/Qwen2.5-1.5B` (all 28 layers / 336 heads, `α=1.5`): Mean-centering + Hadamard collapsed `L0` from `32,768 → 407` max candidates (`10.7×` faster) and achieved **`0/336` fallbacks** at both `16K` (`CS-FP16 = 2.349 ms [1.32×]`, `CS-Q8 = 2.479 ms [1.25×]`) and `32K` (`CS-FP16 = 3.686 ms [1.53×]`, `CS-Q8 = 3.770 ms [1.49×]`), with `err_q8 == err_fp16` (`3.91e-3`, `rel_inf = 8.89e-4`).
  - `entmax43-1B` (all 16 layers / 512 heads, `16K, D=64, α=4/3`): **`0/512` fallbacks** (`mean cand = 15.3`), **`CS-FP16 = 2.087 ms (1.50× vs SDPA)`** (up from `1.05×` at 64 CTAs), **`CS-Q8 = 2.165 ms (1.45× vs SDPA)`**, exact FP64 agreement (`4.65e-4`). *(Note: At `B=1, Hkv=2..8, S=16K–32K`, `K` is `8–16 MB` and fits inside L4's 48 MB L2, so `CS-FP16` and `CS-Q8` are both at the L2/launch floor; `CS-Q8` pulls far ahead once `K` exceeds L2, as in the Llama-3-8B `65K–128K` / batched table above.)*

- **Direct `EntmaxKV` Comparison (NVIDIA L4, `bench_vs_baselines.py`):**
  - Real `Qwen2.5-1.5B` post-RoPE decode (L2-hot): `CS-Exact` (`0.017 / 0.039 ms` at `4K / 16K`) outperforms `EntmaxKV-TopK` (`0.036 / 0.055 ms`) and `EntmaxKV-Gaussian` (`0.043 / 0.047 ms`).
  - Unclustered `Llama-3-8B` (`32K–64K`, CUDA-Graph): `CS-TopK` (`0.092 / 0.113 ms`) beats `EntmaxKV-TopK` (`0.109 / 0.170 ms`, **1.50×** at 64K) and `EntmaxKV-Gaussian` (`0.285 / 0.397 ms`), while `CS-Exact` beats `SDPA` by **1.57×–2.39×** (`16K–64K`).

---

## Reproducing Verification & Benchmarks

```bash
python benchmarks/verify_correctness.py
python benchmarks/bench_vs_baselines.py
python benchmarks/bench_fallback_and_scaling.py
python benchmarks/bench_shared_kv.py
python benchmarks/bench_cert_q8.py
python benchmarks/bench_cert_q8_real_llm.py
```

For a full audit log of post-v0.4 kernel fixes, flat-logit & fallback benchmarks, and manuscript revision notes, see [`docs/PAPER_REVISION_NOTES.md`](docs/PAPER_REVISION_NOTES.md).
