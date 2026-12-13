# CertSplash Verification Audit & Paper Revision Notes

This document records all kernel fixes, verification findings, and benchmark updates from the post-v0.4 audit (verified end-to-end on NVIDIA L4, PyTorch `2.14.1+cu130`, Triton `3.8.0`), mapped directly to sections of the drafted manuscript at `DSamuelHodge/paper-writing-templates/papers/certsplash/paper.md`.

---

## 1. Summary of Verified Kernel & Test Findings

### 1.1 Launch 2 `max - 1` Filter — Confirmed Notational Only (Kernel Sound)
- Launch 1 (`_splitk_exact_k_scan_kernel`) computes and stores scores **already in scaled units** $z = (\alpha - 1)\,\frac{q \cdot k}{\sqrt{d}}$ (plus $(\alpha - 1)$-scaled ALiBi bias). Launch 2's filter `z > max(z) - 1` is therefore exact for **all $\alpha > 1$** (equivalently $\frac{q \cdot k}{\sqrt{d}} > \max - \frac{1}{\alpha - 1}$ in raw logits).
- **Precision improvement**: Launch 1 now applies `scale_z = (ALPHA - 1.0) * sm_scale` in FP32 *after* `tl.dot(q_in, tl.trans(k))` instead of re-quantizing `q * scale_z` to FP16 beforehand, avoiding subnormal/precision loss at small $\alpha - 1$ (e.g., $\alpha = 1.1$).
- **Regression verified**: Direct controlled-logit tail test (`[0, -1.5, -1.5, -1.5, -20, ...]`, $\alpha = 1.5, S = 2048$) keeps all 4 candidates (`tail_w = 0.03713`, `max_err = 4.64e-4`).

### 1.2 Flat-Logit 6-Iteration Solver Failure -> Fixed by 12-Step Early-Exit Halley
- **Bug found on `HEAD`**: The original 6-iteration safeguarded Halley solver in `decode_attn.py` (which starts from the raw bracket midpoint without histogram warm-start) failed to converge on flat logits near sparsemax ($\sigma \in \{0.03, 0.10\}, \alpha \in \{1.9, 2.0\}$):

| `S` | `σ` | `α` | `HEAD (6-iter)` Max Err | New (12-iter Early-Exit) Max Err |
|---:|---:|---:|---:|---:|
| 2,048 | 0.10 | 2.00 | **`2.31e-02`** | `1.19e-04` |
| 16,384 | 0.03 | 1.90 | **`4.34e-03`** | `4.59e-05` |
| 16,384 | 0.03 | 2.00 | **`5.52e-02`** | `6.11e-05` |
| 16,384 | 0.10 | 1.90 | **`3.15e-02`** | `8.50e-05` |
| 16,384 | 0.10 | 2.00 | **`3.66e-01`** | `1.19e-04` |
| 65,536 | 0.03 | 1.90 | **`2.66e-02`** | `5.84e-05` |
| 65,536 | 0.03 | 2.00 | **`2.53e-01`** | `5.66e-05` |
| 65,536 | 0.10 | 1.90 | **`1.64e-01`** | `6.07e-05` |
| 65,536 | 0.10 | 2.00 | **`6.98e-01`** | `1.20e-04` |

- **Fix**: Upgraded all decode Halley loops to **early-exit safeguarded Halley (up to 12 steps)**, exiting when `|a0 - 1| <= 1e-6` or `t_hi - t_lo <= 1e-6`. Recovers 4K latency (`0.085 ms` vs `0.084 ms` on `HEAD`; no regression at $\ge 16\text{K}$).

### 1.3 Heterogeneous `B > 1` Page-Selection Tail-Duplication Bug -> Fixed & Unit-Tested
- **Bug reproduced on `HEAD`**: On `seq_lens = [2053, 37, 1031]` (`topk_pages=16, page_size=16`), raw `torch.topk` over `page_ub` selected `-inf` sentinel pages including `tail_page = 2` for the short sequence (`seq_len = 37`), double-counting page 2 alongside `APPEND_TAIL=True` and causing **`3.872e-01`** error in **both** `mode="topk"` and `mode="certified"`.
- **Fix**: Extracted `select_decode_pages()` (plain PyTorch, CPU+CUDA, zero host sync) masking any sentinel/out-of-range/`>= tail_page` slot to `-1`, plus in-kernel `(logical >= 0) & (logical < tail_page)` defense-in-depth and `seq_len <= 0` / `-inf` fully-masked-row early exits. Verified via CPU unit test + GPU error `4.81e-04`.

### 1.4 Optional Active-Set Split-Max Lower Bound (`use_split_max_lb=True`)
- Because each finite `SPLIT_MAX[k]` is a distinct real token score from a disjoint split, Proposition 2 gives $\tau^*(\text{SPLIT\_MAX}) \le \tau^*$ with zero extra HBM traffic.
- Solving $\sum_k [m_k - t]_+^\beta = 1.001$ in registers (advancing `t_lo_filter` only when `sa0 > 1.0001`) ensures strict soundness under FP32 rounding and prevents 1-step exact Newton convergence at $\alpha = 2.0$ from stalling at the midpoint.
- **Cold-L2 fallback-regime speedup at `S=65,536, Hq=32, Hkv=8, D=128`**:
  - `σ=0.3, α=1.75`: `2.113 ms` (32 fallback heads, `max_c=48,130`) $\to$ **`0.804 ms`** (0 fallback heads, `max_c=243`) — **`2.63×` faster**.
  - `σ=0.3, α=2.00`: `2.068 ms` (32 fallback heads, `max_c=20,428`) $\to$ **`0.782 ms`** (0 fallback heads, `max_c=60`) — **`2.64×` faster**.
  - `σ=1.0, α=1.50`: `1.926 ms` (10 fallback heads, `max_c=1,685`) $\to$ **`0.795 ms`** (0 fallback heads, `max_c=103`) — **`2.42×` faster**.
  - Full-fallback latencies when all 32 heads still exceed `1024`: `2.052 ms` ($\alpha=1.5, \sigma=0.3$) and `5.195 ms` ($\alpha=1.25, \sigma=0.3$).

### 1.5 Zero-Sync Overflow-Safe `append()` & Conditional CUDA-Graph Contract
- Replaced host-syncing boolean indexing (`phys[tok_idx == ps - 1]`) in `CertPagedKVCache.append()` with a single fused fixed-grid `(B, H_kv)` kernel `_paged_append_and_refresh_kernel`:
  - Drops writes safely and sets `overflow_flag[0] = 1` when `cur_len >= capacity_tokens`, while clamping `seq_lens` at `capacity_tokens`.
  - Added `cache.sync_host(check_overflow=True)` to reconcile `_seq_lens_host` after CUDA-Graph replays and raise `RuntimeError` if overflow occurred.
- **Exact CUDA-Graph contract**:
  - Split-K `mode="exact"` (`live_pages > 32`, preallocated `max_seq_len`): capturable and replayable with **both** `append_cache=True` (verified over 36 heterogeneous `B=3` steps crossing 3 page boundaries per sequence at staggered steps, `max_err = 4.88e-4`, plus overflow guard test) and `append_cache=False`.
  - Short-context exact (`live_pages <= 32`), `mode="topk"`, and `mode="certified"`: capturable with `append_cache=False` (all verified `0.0e+00` replay vs eager).

### 1.6 Test 3 Pruned Fraction & Test 5 Needle-V Sensitivity
- **Test 3 (`N=2048`, FP32 `TF32=OFF`)**: Instrumenting `certsplash_attn(..., return_stats=True)` revealed that the $N=2048$ clustered test actually prunes **`40.0%`** (`844/2112`) of blocks in Pass-1 Box bound pruning (architectural ceiling at $N=2048$ with 16-block sub-chunks is `256/528 = 48.5%`) and **`71.1%`** of causal tiles in `bmask` — NOT `>80%`. While `P vs NP` measured `0.00e+00` on this case, the general guarantee is exactness within FP32 solver tolerance (due to forward vs reverse block iteration order and `_local_seed_tau`).
- **Test 5 (Needle-in-a-Haystack)**: Constant `v = 3.0` on the needle page made head 0 insensitive to threshold weights (uniform weights gave `~0` error). Randomized to `v = 3.0 + N(0, 1.5^2)` (`unif_needle_err = 1.48e-1`) and asserted **all 32 heads** across 3 seeds (`Certified`: `9.75e-4` / `2.44e-4`; `Exact`: `9.80e-4` / `2.44e-4`; `TopK`: `4.05e+00`).

### 1.7 Per-Launch Profile & Real `Qwen/Qwen2.5-1.5B` Cold-L2 Decode Stats
- **Per-launch L4 profile** (`B=1, Hq=32, Hkv=8, D=128`, synthetic Gaussian, cold-L2):
  - At $S = 65{,}536$: **Launch 1 (`k_scan`) = `0.716 ms` (93%)**, **Launch 2 (`tau_v`) = `0.055 ms` (7%)** (`0.780 ms` total graph vs `1.184 ms` SDPA). Launch 1 owns ~`0.13 ms` of the ~`0.19 ms` gap to the ~2× ideal ceiling (`0.59 ms`) due to 16-token paged `BLOCK_TABLE` indirection + 8.4 MB FP32 score write (198 GB/s effective vs SDPA's 227 GB/s).
- **Real `Qwen/Qwen2.5-1.5B` cold-L2 decode (`S=16,384, Hq=12, Hkv=2, D=128, α=1.5`)**:
  - Layer 2: `logit_std = [1.97, 3.55] (med 2.47)`, `0/12` fallbacks, `max_c = 8`, `0.095 ms` vs SDPA `0.116 ms`, `err = 4.60e-4`.
  - Layer 14: `logit_std = [2.60, 5.40] (med 3.77)`, `0/12` fallbacks, `max_c = 8`, `0.082 ms` vs SDPA `0.110 ms`, `err = 7.41e-4`.
  - Layer 25: `logit_std = [2.29, 3.12] (med 2.77)`, `0/12` fallbacks, `max_c = 6`, `0.081 ms` vs SDPA `0.110 ms`, `err = 1.89e-3`.

---

## 2. Exact Revision Checklist for `papers/certsplash/paper.md`

| Paper Section & Line(s) | Current Draft Claim | Required Revision |
|---|---|---|
| **§1 L25, §3.3 L185, §4.1 L220, §6.1 L262–266, §6.5 L344** | Claims ">80% of blocks are pruned during $\tau$-solving itself" at $N=2048$ and calls pruning "bitwise-exact". | Report the measured $N=2048$ stats honestly: **40.0% Pass-1 Box-bound pruned** (48.5% ceiling for 16-block sub-chunks at $N=2048$) and **71.1% active `bmask` pruned** (or run a larger $N \ge 4096$ clustered case if quoting >70% Pass-1). Clarify "exact within FP32 solver tolerance (measuring `0.00e+00` on the $N=2048$ IEEE FP32 check)". |
| **§4.2 L224** | Claims "All three decode modes ... are 100% CUDA-Graph capturable" unconditionally. | State the exact contract: fused zero-sync `append()` with overflow guard + `sync_host()`; Split-K `mode="exact"` (`live_pages > 32`, preallocated `max_seq_len`) captures with `append_cache=True` or `False`; short-context (`live_pages <= 32`), `topk`, and `certified` capture with `append_cache=False`. |
| **§4.2 L228–229** | Says "runs 6 safeguarded Halley steps" and "zero-allocation `torch.topk`". | Update to **early-exit safeguarded Halley (up to 12 steps)** (citing the flat sparsemax failure of 6 steps up to `0.698` error), document the optional **Active-Set Split-Max Lower Bound** (`use_split_max_lb=True`, target `1.001`), post-dot FP32 `scale_z`, and `select_decode_pages()` masking for heterogeneous batches. |
| **§6.1–§6.2 L287–290** | Needle test uses constant `v = 3.0` (`0.00e+00` head-0 error). | Update to randomized needle `V` (`3.0 + N(0, 1.5^2)`, verifying uniform-weight error `0.148`) and report updated multi-seed all-head errors (`TopK: 4.05`, `Certified: 9.75e-4 / 2.44e-4`, `Exact: 9.80e-4 / 2.44e-4`). Add the 54-point controlled-logit sweep + 18-point flat-logit stress test + tail regression (`0, -1.5×3, -20`). |
| **§6.2 L279–285** | Reports L2-hot (`0.035 ms`) Qwen2.5-1.5B decode only. | Add the **128 MB cold-L2** `Qwen2.5-1.5B` decode stats (`0.081–0.095 ms` vs SDPA `0.110–0.116 ms`, `0/36` fallback heads, `logit_std`, `max_c <= 8`). |
| **§6.3 L294–306** | Llama-3-8B table does not explicitly state "synthetic-Gaussian"; lacks per-launch breakdown and fallback LB ablation. | Label Table §6.3 explicitly as **Synthetic-Gaussian**, update post-fix numbers (`0.085 / 0.244 / 0.455 / 0.780 ms`, no regression at $\ge 16\text{K}$), add the Launch 1 (`0.716 ms`, 93%) vs Launch 2 (`0.055 ms`, 7%) roofline explanation, and add the $S=65\text{K}$ fallback-regime LB table (`2.42×–2.64×` LB speedups; `2.05 ms` / `5.20 ms` full-fallback latencies). |
| **§7 L372** | Notes Layer 1 peaked at 1,015 candidates and suggests bumping `MAX_CAND` to 2,048; quotes `1.29 ms` fallback at 16K. | Note that `use_split_max_lb=True` tightens candidate counts in registers without enlarging `MAX_CAND`, add 65K full-fallback numbers (`2.05 ms` at $\alpha=1.5$, `5.20 ms` at $\alpha=1.25$), and note the conditional CUDA-Graph contract (`sync_host()` + preallocated capacity). |
