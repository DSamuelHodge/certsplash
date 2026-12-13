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
   - Exploits the exact mathematical identity $\tau^* \ge \max(z) - 1$ for all $\alpha > 1$ in scaled score units $z = (\alpha - 1)\,\frac{q \cdot k}{\sqrt{d}}$ (equivalently $\frac{q \cdot k}{\sqrt{d}} > \max\!\left(\frac{q \cdot k}{\sqrt{d}}\right) - \frac{1}{\alpha - 1}$ in unscaled logit units), optionally tightened in registers via the provable Active-Set split-max lower bound $\tau^*(\text{split\_max}) \le \tau^*$ (`use_split_max_lb=True`, zero extra HBM traffic):
     - **Launch 1**: Grid `(B, H_kv, NUM_SPLITS)` scans `K` pages ONCE per KV head via Tensor Cores (0 `V` reads, 0 metadata bytes), storing scaled scores $z$ (plus scaled ALiBi bias if enabled) and per-split maxima.
     - **Launch 2**: Grid `(B, H_q)` performs a single vectorized L2 pass filtering `z > t_lo` (with `t_lo >= max(z) - 1`), solves exact global $\tau^*$ in registers (with exact streaming fallback if `>1024` candidates), and gathers **only the truly active `V` rows** — cutting HBM KV reads by **~2×** vs dense FlashDecoding SDPA with **no approximation beyond FP16/FP32 rounding**.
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

Measured on NVIDIA L4 (SM 8.9, 48 MB L2, ~300 GB/s HBM2e peak, PyTorch 2.14.1+cu130, Triton 3.8.0) against `adasplash==0.2.2`, `entmaxkv==0.2.0`, and PyTorch FlashAttention-2 / FlashDecoding SDPA (`pytorch_flash::flash_fwd_splitkv_kernel`). Real-LLM runs apply drop-in $\alpha=1.5$ entmax to softmax-trained `Qwen/Qwen2.5-1.5B` post-RoPE `Q, K, V`.

### 1. Cold-L2 (128 MB Flushed) Synthetic-Gaussian Unclustered Llama-3-8B Decode (`B=1, Hq=32, Hkv=8, D=128, page=16, topk=32`)

CUDA-Graph medians (31 runs, 128 MB L2 flush before every replay; `torch.profiler` cold-L2 GPU time for EntmaxKV-Gaussian and per-launch breakdown).

| `SEQ_LEN` | `K` / `K+V` | Dense SDPA ms (GB/s) | **CertSplash-Exact ms (L1 / L2)** | Exact vs SDPA | EntmaxKV-TopK ms | **CertSplash-TopK ms** | EntmaxKV-Gaus (Prof) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 8.4 / 16.8 MB | 0.108 (155.6) | **0.085** (0.067 / 0.015) | **1.27×** | 0.076 | 0.092 | 0.123 ms |
| 16,384 | 33.6 / 67.1 MB | 0.375 (179.0) | **0.244** (0.214 / 0.023) | **1.54×** | 0.113 | 0.130 | 0.280 ms |
| 32,768 | 67.1 / 134.2 MB | 0.676 (198.6) | **0.455** (0.418 / 0.030) | **1.49×** | 0.149 | 0.159 | 0.398 ms |
| 65,536 | 134.2 / 268.4 MB | 1.184 (226.7) | **0.780** (0.716 / 0.055) | **1.52×** | 0.208 | 0.214 | 0.507 ms |

*Per-launch profile (`torch.profiler`, cold-L2): Launch 1 (`_splitk_exact_k_scan_kernel`) accounts for 90%–93% of GPU time at 16K–64K (198 GB/s effective at 64K including the 8.4 MB score write), while Launch 2 (`_splitk_exact_tau_v_kernel`) accounts for 7%–10% (`0.055 ms` at 64K).*

### 2. Fallback-Regime Split-Max Lower Bound Benchmark (`S=65,536, Hq=32, Hkv=8, D=128`, Cold-L2 Graph ms)

Comparing `use_split_max_lb=True` (default) vs `False` on flat/moderate synthetic-Gaussian logits where the base `z > max(z) - 1` filter overflows `MAX_CAND = 1024`:

| `σ` | `α` | Dense SDPA ms | `LB=False` ms (`fb_heads / max_c`) | **`LB=True` ms (`fb_heads / max_c`)** | LB Speedup |
|---:|---:|---:|---:|---:|---:|
| 0.3 | 1.25 | 1.176 | 5.301 (32 / 65,536) | **5.195** (32 / 65,536) | 1.02× *(full fallback)* |
| 0.3 | 1.50 | 1.176 | 2.137 (32 / 65,384) | **2.052** (32 / 6,769) | 1.04× *(full fallback)* |
| 0.3 | 1.75 | 1.176 | 2.113 (32 / 48,130) | **0.804** (0 / 243) | **2.63×** *(exits fallback)* |
| 0.3 | 2.00 | 1.176 | 2.068 (32 / 20,428) | **0.782** (0 / 60) | **2.64×** *(exits fallback)* |
| 1.0 | 1.50 | 1.177 | 1.926 (10 / 1,685) | **0.795** (0 / 103) | **2.42×** *(exits fallback)* |
| 1.0 | 1.75 | 1.177 | 0.800 (0 / 257) | **0.773** (0 / 18) | 1.03× *(register path)* |

### 3. Real `Qwen/Qwen2.5-1.5B` Post-RoPE Cold-L2 Decode (`S=16,384, B=1, Hq=12, Hkv=2, D=128, alpha=1.5`)

| Layer | Logit `std` `[min, max]` (med) | `max - mean` | Fallback Heads | `max_c` (`LB=T` / `F`) | Dense SDPA ms | **CertSplash-Exact ms** | Max Err vs FP64 |
|---:|---|---|---:|---:|---:|---:|---:|
| 2 | `[1.97, 3.55]` (2.47) | `[10.1, 16.3]` | `0 / 12` | 8 / 9 | 0.116 | **0.095** | `4.60e-4` |
| 14 | `[2.60, 5.40]` (3.77) | `[14.3, 22.2]` | `0 / 12` | 8 / 12 | 0.110 | **0.082** | `7.41e-4` |
| 25 | `[2.29, 3.12]` (2.77) | `[10.6, 13.8]` | `0 / 12` | 6 / 10 | 0.110 | **0.081** | `1.89e-3` |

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
