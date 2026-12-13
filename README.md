# CertSplash

**Unified $\alpha$-Entmax Flash Attention & Split-K Exact / GQA Paged KV Decode**

CertSplash is a unified Triton kernel library for $\alpha$-entmax adaptive sparse attention covering **training**, **long-context prefill**, **vLLM-compatible paged KV-cache decoding**, and **1D row-wise entmax**, engineered for **real post-RoPE LLM workloads** without relying on synthetic key clustering.

---

## Key Innovations

1. **1-Pass Fused Threshold+Mask Prefill & Sparse Training (`certsplash_attn`)**:
   - Replaces AdaSplash-2's 3–4 full dense $O(N^2)$ `QK^T` threshold passes with a single fused threshold+mask kernel using native 32-bit `uint32` (4×8-bit) block histograms widened to 8×16-bit `(h0, h1)` `uint64` (1 KB persistent register state vs AdaSplash-2's 32 KB) and conditional histogram shifting.
   - Dynamic `NEED_BACKWARD` skips `out2` completely during inference, and runtime block loops keyed only on `H_DIM` eliminate AdaSplash-2's multi-minute per-seqlen compilation stalls.
   - Full feature parity: **causal & non-causal**, **GQA**, **varlen**, **ALiBi**, arbitrary non-power-of-2 sequence lengths, IEEE FP32 support when TF32 is disabled, and $\alpha \in \{1.5, 2.0, 4/3\}$ + generic $\alpha \in (1, 2]$.
   - Defaults to `use_bound_pruning=False` (zero metadata overhead on real post-RoPE keys, where Box/Sphere block bounds are loose due to RoPE rotation), with optional `use_bound_pruning=True` (bitwise exact Active-Set Box pruning) for spatially clustered KV workloads.

2. **2-Launch Fused Split-K Exact FlashEntmax Decode (`certsplash_decode`, `mode="exact"`)**:
   - Exploits the exact mathematical identity $\tau^* \ge \max(z) - 1$ for all $\alpha \in (1, 2]$:
     - **Launch 1**: Grid `(B, H_kv, NUM_SPLITS)` scans `K` pages ONCE per KV head via Tensor Cores (0 `V` reads, 0 metadata bytes).
     - **Launch 2**: Grid `(B, H_q)` performs a single vectorized L2 pass filtering `s > max - 1`, solves exact global $\tau^*$ in registers (with exact streaming fallback if `>1024` candidates), and gathers **only the truly active `V` rows** — cutting HBM KV reads by **~2×** vs dense FlashDecoding SDPA with **no approximation beyond FP16/FP32 rounding** and full CUDA-Graph capturability.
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

# Exact global entmax (no approximation beyond FP16 rounding, 0 metadata, CUDA-Graphable)
out_exact = certsplash_decode(q_step, cache, k_new, v_new, alpha=1.5, mode="exact")

# Fixed-budget GQA Top-K mode
out_topk = certsplash_decode(q_step, cache, alpha=1.5, mode="topk", topk_pages=32, append_cache=False)
```

---

## Verified NVIDIA L4 GPU Benchmarks

Measured on NVIDIA L4 (SM 8.9, 48 MB L2, ~300 GB/s HBM2e peak, PyTorch 2.14.1+cu130, Triton 3.8.0) against `adasplash==0.2.2`, `entmaxkv==0.2.0`, and PyTorch FlashAttention-2 / FlashDecoding SDPA (`pytorch_flash::flash_fwd_splitkv_kernel`). Real-LLM runs apply drop-in $\alpha=1.5$ entmax to softmax-trained `Qwen/Qwen2.5-1.5B` post-RoPE `Q, K, V`.

### 1. Cold-L2 (128 MB Flushed) Unclustered Llama-3-8B Decode (`B=1, Hq=32, Hkv=8, D=128, page=16, topk=32`)

CUDA-Graph medians (31 runs, 128 MB L2 flush before every replay; `torch.profiler` cold-L2 GPU time for EntmaxKV-Gaussian).

| `SEQ_LEN` | `K` / `K+V` | Dense SDPA ms (GB/s) | **CertSplash-Exact ms (K-GB/s)** | Exact vs SDPA | EntmaxKV-TopK ms | **CertSplash-TopK ms** | EntmaxKV-Gaus (Prof) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 8.4 / 16.8 MB | 0.103 (162.4) | **0.082 (102.0)** | **1.26×** | 0.076 | 0.082 | 0.123 ms |
| 16,384 | 33.6 / 67.1 MB | 0.367 (182.8) | **0.235 (142.8)** | **1.56×** | 0.113 | **0.108** | 0.280 ms |
| 32,768 | 67.1 / 134.2 MB | 0.671 (200.1) | **0.461 (145.7)** | **1.46×** | 0.149 | **0.136** | 0.398 ms |
| 65,536 | 134.2 / 268.4 MB | 1.175 (228.4) | **0.788 (170.3)** | **1.49×** | 0.208 | **0.193** | 0.507 ms |

### 2. Real `Qwen/Qwen2.5-1.5B` Layer 14 Prefill & Training (`B=1, Hq=12, Hkv=2, D=128, fp16, causal, alpha=1.5`)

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
