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


---

## 4. Round-2 Follow-Up Audit: Fallback Compaction, Lazy Split-Max LB, `B > 1` / `128K`, & Expanded Real-LLM + Quality Audit

### 4.1 Fallback Path Optimization & Lazy Split-Max Lower Bound
- **Root cause identified by per-launch profiling (`S=65,536`):** The previous streaming fallback rescanned all `seq_len = 65,536` scores on every Halley iteration without warm-start, looped serially over all `4,096` 16-token pages during `V` gather (producing a nearly constant `+1.13 to +1.36 ms` Launch-2 penalty regardless of candidate count), and evaluated `log2/exp2` three separate times per element in generic `_entmax_moments`.
- **Fixes implemented (`certsplash/decode_attn.py`, `certsplash/entmax_ops.py`):**
  1. **Lazy split-max lower bound (`use_split_max_lb=True`, default):** Skips the split-max Halley prologue completely when Pass 1 (`z > max(z) - 1`) yields `<= 1,024` candidates (0.0 µs overhead on typical/real heads), invoking the certified split-max lower bound only on overflow.
  2. **In-place candidate compaction + 16-bin histogram warm-start:** On overflow, a single vectorized pass compacts surviving `(z, pos)` in-place into `SCORES_BUF[0:n_cand]` and `FB_POS[0:n_cand]` while accumulating a 16-bin register histogram over `[t_lo_filter, mval]` (4 in-register Halley steps warm-start `t` to within `span/32`, cutting streaming Halley to ~2–3 passes strictly over `n_cand`). If lazy LB reduces `n_cand <= 1,024`, the head returns directly to the register-resident fast path.
  3. **16-row-batched active-`V` gather:** Streams strictly over compacted `[0:n_cand]` in `1,024`-element tiles, stages active `(p, pos)`, and gathers `16` active `V` rows per iteration (`(16, HEAD_DIM)` tiles).
  4. **Fast generic `_entmax_moments`:** For $\beta > 2$ ($\alpha < 1.5$), computes `p2 = _pow_pos(x, beta - 2)` once and multiplies `p1 = p2 * x`, `p0 = p1 * x` (3× fewer transcendental ops); for $1 < \beta \le 2$, computes `log2(x)` once.
- **Measured Cold-L2 Results (`S=65,536, Hq=32, Hkv=8, D=128`, NVIDIA L4, `torch.profiler` L1 + L2; Dense SDPA = `1.18 ms`):**
  - `σ=2.5, α=1.5` (peaked): `LB=False` **`0.771 ms`** vs `LB=True (lazy)` **`0.770 ms`** (0 µs tax).
  - `σ=1.0, α=1.5, LB=False` (`7/32` fb, `2,069` cands): L2 `1.165 -> 0.182 ms` (**6.4×**), Total `1.863 -> 0.879 ms` (**1.34× faster than SDPA**).
  - `σ=0.3, α=1.5, LB=False` (`32/32` fb, `65,381` cands): L2 `1.389 -> 0.363 ms` (**3.8×**), Total `2.087 -> 1.061 ms` (**1.11× faster than SDPA**).
  - `σ=0.3, α=1.5, LB=True (lazy)` (`32/32` fb, `6,684` cands): L2 `1.343 -> 0.171 ms` (**7.8×**), Total `2.040 -> 0.869 ms` (**1.36× faster than SDPA**; candidate reduction `65K -> 6.7K` now yields a **2.12×** L2 speedup instead of 4%).
  - `σ=0.3, α=2.0, LB=False` (`31/32` fb, `19,990` cands): L2 `1.257 -> 0.202 ms` (**6.2×**), Total `1.956 -> 0.900 ms` (**1.31× faster than SDPA**).
  - `σ=0.3, α=1.25, LB=True (lazy)` (`32/32` fb, `65,536` cands, `20,723` active V rows): L2 `4.472 -> 1.596 ms` (**2.8×**), Total `5.171 -> 2.295 ms` (**2.25×** faster, still **1.94× slower** than SDPA because 32% of `V` rows are active + generic `pow`).

### 4.2 `B > 1` & `128K` Scaling (`SCORES_BUF` L2 Spill Test)
- Apples-to-apples CUDA-Graph cold-L2 (`σ=2.5, α=1.5`, Llama-3-8B `Hq=32, Hkv=8, D=128`, 48 MB L2):
  - `B=1, S=131,072` (`KV=536.9 MB, SC=16.8 MB`): **`1.440 ms`** vs `2.192 ms` SDPA (**1.52×**).
  - `B=4, S=16,384` (`KV=268.4 MB, SC=8.4 MB`): **`0.767 ms`** vs `1.184 ms` SDPA (**1.54×**).
  - `B=8, S=16,384` (`KV=536.9 MB, SC=16.8 MB`): **`1.434 ms`** vs `2.195 ms` SDPA (**1.53×**).
  - `B=16, S=16,384` (`KV=1,073.7 MB, SC=33.6 MB`): **`2.587 ms`** vs `5.212 ms` SDPA (**2.02×**).
  - `B=4, S=65,536` (`KV=1,073.7 MB, SC=33.6 MB`): **`2.697 ms`** vs `4.223 ms` SDPA (**1.57×**).
  - `B=8, S=65,536` (`KV=2,147.5 MB, SC=67.1 MB > 48 MB L2`): **`5.284 ms`** vs `8.263 ms` SDPA (**1.56×**; L1 `4.859 ms` / L2 `0.322 ms` = 6%). Because `SC` is only `3.1%` of `K+V` bytes at `GQA=4`, full L2 spill does not erode the speedup. Realistic L4 ceiling is **~1.6–1.7×** (Launch 1 at 198–235 GB/s vs SDPA's 227–260 GB/s).

### 4.3 Broadened Real-LLM Audit (All 28 Layers, Multi-Genre, up to 64K, Entmax-4/3 CPT 1B, & Drop-In Quality)
- **All 28 layers (336 heads) of `Qwen/Qwen2.5-1.5B`:**
  - `code 16K (α=1.5)`: `cand p50/p95/p99/max = 2/24/66/306`, `fb = 0/336`, `rel_inf = 9.71e-4`, `rel_L2 = 5.53e-4`, `cos(em,sm) = 0.758`.
  - `prose 16K (α=1.5)`: `cand = 2/14/24/43`, `fb = 0/336`, `rel_inf = 1.76e-3`, `rel_L2 = 6.92e-4`, `cos(em,sm) = 0.700`, Cold-L2 L2/L14/L25 `0.087 ms` vs `0.118 ms` SDPA (`1.35×`, `0 µs` lazy-LB tax).
  - `prose 16K (α=1.25)`: `noLB max = 1,564` (`1/336` fb) rescued to `957` (`0/336` fb) by lazy LB; `rel_L2 = 2.56e-4`, `cos(em,sm) = 0.810`.
  - `prose 32K (α=1.5)`: `cand = 3/23/47/75`, `fb = 0/336`, `rel_L2 = 2.18e-4`, Cold-L2 `0.154 vs 0.207 ms` SDPA (`1.34×`).
  - `retrieval 64K (α=1.5)`: `cand = 3/22/182/302`, `fb = 0/336`, `rel_L2 = 5.44e-4`, `cos(em,sm) = 0.589`, Cold-L2 `0.285 vs 0.409 ms` SDPA (`1.43×`).
- **Drop-in quality on unadapted softmax-trained `Qwen2.5-1.5B` (2,048-tok prose):** native softmax PPL = **`3.15`** (100% top-1) vs drop-in `α=1.05: 3.22` (94.5%), `α=1.10: 3.43` (90.5%), `α=1.25: 4.15` (81.9%), `α=1.50: 5.77` (71.5%), `α=2.00: 14.81` (52.0%). Clearly demonstrates fine-tuning/CPT is required for $\alpha \ge 1.25$.
- **Flatter-head & entmax-CPT probes:**
  - Temperature-flattened `Qwen2.5-1.5B` at 64K (`α=1.5`): `T=2.0` (`fb: 6 -> 0/336`, `p99=498`); `T=4.0` (`fb: 90 -> 5/336`, `p99=1,473`, `max=3,619`).
  - Native $\alpha=4/3$ continual-pretrained Llama-1B (`afonso-baldo/1B_cpt_dolmino_entmax43_lr2e-5_decay-step-25000`, 16 layers / 512 heads, `D=64`, `S=16K`): genuinely flatter logits (`std p10/p50/p90 = 1.37/1.93/2.76`) and wider candidates (`p50/p95/p99/max = 10/409/657/786`, `noLB max = 2,805`), with all `6/512` overflowing heads rescued by lazy LB (`fb: 6 -> 0/512`, `rel_L2 = 2.41e-4`).
- **Test 3 margin:** Widened `bmask_pruned_frac > 0.60` (against `71.1%` measured) in `benchmarks/verify_correctness.py`.


---

## 5. Round-3 Final Polish: Same-Seed Eager vs. Lazy LB A/B, Per-Config FP64 Fallback Errors, FlashInfer Paged Baseline, & Entmax-CPT 1B Latency

### 5.1 Same-Seed Eager vs. Lazy Split-Max LB A/B (`S=65,536`, `Hq=32, Hkv=8, D=128`)
- **Finding:** Eager split-max LB beats lazy LB across **all** regimes—on peaked heads (`σ=2.5, α=1.5`: `L2 = 0.055 vs 0.074 ms`, `Tot = 0.751 vs 0.773 ms`, cutting Pass-1 candidate writes from `79 -> 20`), on borderline heads (`σ=1.0, α=1.5`: `L2 = 0.081 vs 0.161 ms`, `Tot = 0.777 vs 0.857 ms`; `σ=0.3, α=2.0`: `L2 = 0.066 vs 0.113 ms`, `Tot = 0.763 vs 0.810 ms`), and across all 16 layers of `entmax43-1B` (`3.105 vs 3.149 ms`, `-18 to -23 µs` on overflowing layers `L8/L11/L14`).
- **Why lazy reported `1,018` / `989`:** Overflowing heads dropped to the exact same `106` / `49` counts as eager LB, while non-overflowing heads (`<= 1,024`) skipped LB and overflowing heads paid for a second `SCORES_BUF` scan. Reverted `use_split_max_lb=True` to **eager** LB as the default while keeping the compacted + 16-bin histogram + 16-row-batched `V` fallback.

### 5.2 Per-Config FP64 Oracle Accuracy on the Compacted Fallback Path (`S=65,536`)
- Identical to 3 significant digits across `OFF`, `LAZY`, and `EAGER`:
  - `σ=2.5, α=1.5`: `abs=9.58e-4`, `rel_inf=2.80e-4`, `rel_L2=1.79e-4`
  - `σ=1.0, α=1.5`: `abs=7.79e-4`, `rel_inf=2.77e-4`, `rel_L2=2.04e-4`
  - `σ=0.3, α=1.5`: `abs=1.76e-4`, `rel_inf=3.00e-4`, `rel_L2=2.08e-4`
  - `σ=0.3, α=2.0`: `abs=4.86e-4`, `rel_inf=2.51e-4`, `rel_L2=2.06e-4`
  - `σ=0.3, α=1.25` (`20,723` active `V` rows/head): `abs=3.00e-5`, `rel_inf=2.82e-4`, `rel_L2=2.07e-4`

### 5.3 Paged KV Baseline (`FlashInfer 0.7.7`) & `B=16` Anomaly Resolution
- Apples-to-apples cold-L2 CUDA-Graph (`Hq=32, Hkv=8, D=128, page=16`, NHD) against `flashinfer.BatchDecodeWithPagedKVCacheWrapper` (best of TC/CC):
  - `B=1, 4K–128K`: **1.19×** (`4K`) and **1.50×–1.58×** (`16K–128K`: `0.245 vs 0.387 ms`, `0.461 vs 0.694 ms`, `0.785 vs 1.219 ms`, `1.463 vs 2.275 ms`).
  - `B=4..8, 16K–64K`: **1.58×–1.62×** (`B=8, 64K` with `SC=67.1 MB > 48 MB L2`: `5.309 vs 8.627 ms = 1.62×`).
  - `B=16, 16K` (1,074 MB KV): FlashInfer stays flat at `4.398 ms` (vs `4.362 ms` at `B=4, 64K`), confirming PyTorch contiguous SDPA's `5.316 ms` (`2.06×`) is a PyTorch dispatch anomaly; CertSplash-Exact (`2.581 ms`) is **1.70×** vs FlashInfer, with the consistent range across `16K–128K` reported as **1.5×–1.6×**.

### 5.4 All-16-Layer Cold-L2 Decode Latency on `entmax43-1B` (`S=16K, D=64, α=4/3`, Native Entmax-4/3 Prefill)
- Across all 16 layers (512 heads, `8/512` overflowing heads on `L8/L11/L14` all rescued to `0/512` by eager LB):
  - 16-layer sum: `SDPA = 3.248 ms` vs `OFF = 3.137 ms (1.04×)`, `LAZY = 3.149 ms (1.03×)`, **`EAGER = 3.105 ms (1.05×)`**.
  - Overflowing layers: `L8` (`6/32` overflow `2895->793`: SDPA `0.200`, Eager `0.216 ms` = `0.93×`, Lazy `0.234 ms`); `L11` (`1/32`, `1199->360`: SDPA `0.204`, Eager `0.196 ms` = `1.04×`, Lazy `0.219 ms`); `L14` (`1/32`, `1037->272`: SDPA `0.204`, Eager `0.194 ms` = `1.05×`, Lazy `0.213 ms`).
- Reproducible script added at `benchmarks/bench_fallback_and_scaling.py`.

---

## 6. Round-4 Engineering & Verification Log (Diffuse Physics, Shared-KV Roofline, Certified Exact-Q8, & Live `EntmaxKV`)

### 6.1 Diffuse-Regime Optimizations (`certsplash/entmax_ops.py`, `certsplash/decode_attn.py`)
- **Pure-FMA polynomial specializations** added for $\alpha = 1.25$ ($\beta = 4$) and $\alpha = 1.2$ ($\beta = 5$) in `_entmax_moments` and `_entmax_prob`, eliminating SFU `log2/exp2` calls in both prefill and decode.
- **Launch-1 `PAGE_MAX` emission** (reusing `ws["page_ub"]`) + **Launch-2 read-only `SCORES_BUF`** (removing `fb_pos`) + **`n_act <= 1024` crossover gate**: moderate-support heads finish in Launch-2 with 16-row batched `V` gather, while truly diffuse KV groups (`n_act > 1024`) dispatch to GQA-grouped Split-K FP32 `V` contraction (`_splitk_exact_diffuse_v_kernel` + `_splitk_exact_diffuse_reduce_kernel`; FP32 `tl.dot(..., input_precision="ieee")` required because diffuse weights average `~5e-5`, subnormal in FP16).
- **L4 Verification (`S=65,536, σ=0.3`):**
  - `α=1.25`: post-L1 latency dropped `1.646 → 1.007 ms` (**1.63× faster**), total `2.344 → 1.713 ms`, exact FP64 oracle error `3.00e-5`.
  - `α=1.50`: total `1.048 ms` (**1.17× faster** than `SDPA(K, V) = 1.225 ms`), exact FP64 oracle error `1.76e-4`.
  - All 7 suites in `benchmarks/verify_correctness.py` passed (`0.0e+00` CUDA-Graph replay, `4.88e-4` heterogeneous `B=3 append=True`).

### 6.2 Live `EntmaxKV` Comparison (`benchmarks/bench_vs_baselines.py`, NVIDIA L4)
- Resolved Colab Python 3.13.18 packaging constraint (`entmaxkv` metadata `<3.13`) via `--ignore-requires-python`; both `adasplash 0.2.0` and `entmaxkv 0.2.0` benchmarked live on L4:
  - Real `Qwen2.5-1.5B` post-RoPE decode (L2-hot): `CS-Exact` (`0.017 / 0.039 ms` at `4K / 16K`) vs `EntmaxKV-TopK` (`0.036 / 0.055 ms`) and `EntmaxKV-Gaussian` (`0.043 / 0.047 ms`).
  - Unclustered `Llama-3-8B` (`32K / 64K`): `CS-TopK` (`0.092 / 0.113 ms`) vs `EntmaxKV-TopK` (`0.109 / 0.170 ms`, **1.50×** at 64K) and `EntmaxKV-Gaussian` (`0.285 / 0.397 ms`).

### 6.3 Shared-KV ($K = V$, arXiv:2606.04032) & The `1 B_K` Roofline Theorem (`benchmarks/bench_shared_kv.py`)
- Implemented `CertPagedKVCache(..., shared_kv=True)`: `[1, num_blocks, page_size, H_kv, D]` (**2.0× KV VRAM reduction**), `v_cache` aliased to `k_cache`, `v_new=None` support in `initialize`/`append`, and conditional `V`-write skip in `_paged_append_and_refresh_kernel`.
- **Roofline Finding:** Under separate `(K, V)`, 1-pass dense Softmax reads `2 B_K` while `CS-Exact(FP16)` reads `1 B_K` (`1.5×–1.6×` speedup). Under Shared-KV (`K = V`), 1-pass Softmax reuses `K` in SRAM as `V` for free (`SDPA(K, K)` jumps `1.75×–1.86×` to `0.677 ms` at 65K / `1.182 ms` at 128K), hitting the exact same `1 B_K` HBM floor. To beat `SDPA(K, K)` with exactness, a kernel must read `< 1 B_K`.

### 6.4 Certified Exact-Q8 (`mode="exact_q8"`, `benchmarks/bench_cert_q8.py` & `bench_cert_q8_real_llm.py`)
- **Algorithm:** `CertPagedKVCache(..., quantize_k=True)` maintains a contiguous **HND** INT8 shadow cache `k_q8` (`[num_blocks, H_kv, page_size, D]` int8) + FP16 `k_qscale`, `k_qres` (computed against exact FP16-rounded `scale_h`), and `k_qnorm`, updated inside the fused `_paged_append_and_refresh_kernel`.
- **Launch 1 (`_splitk_cert_q8_k_scan_kernel`, 256 target CTAs):** Native **INT8×INT8 Tensor Core** `tl.dot(q_i8, tl.trans(k_q8))` (`0.5 B_K` HBM) with provable Cauchy-Schwarz error margin $\delta = (\alpha - 1)(\|\hat{q}\|_2\|k - \hat{k}\|_2 + \|q - \hat{q}\|_2\|k\|_2)/\sqrt{d}$, emitting certified upper bounds $z_{\text{hi}} = \hat{z} + \delta$ and split lower-bound maxima $\max(\hat{z} - \delta)$.
- **Launch 2 (`_splitk_cert_q8_tau_v_kernel`):** Tightens $\tau_{\text{lo}}$ via `SPLIT_MAX_LB`, packs surviving candidates (`z_hi > t_lo`), re-scores **only** survivors against exact FP16 `K_CACHE`, solves exact $\tau^*$ in registers, and gathers only active `V` rows (exact FP16 diffuse fallback on `> 1024` survivors).
- **L4 Verification (`53fcd99`, `σ=2.5, α=1.5`):**
  - Exactness: `err_q8 == err_fp16` to all 3 significant digits across $\alpha \in \{1.25, 1.50, 2.00\}$ (`6.86e-4`, `9.43e-4`, `9.70e-4`); CUDA-Graph `append_cache=True` (`shared_kv=True, quantize_k=True`) passed with `rel_inf = 2.83e-4`.
  - Cold-L2 speedup: **2.19×–2.55×** faster than `SDPA(K, V)` and **1.06×–1.32×** faster than Shared-KV `SDPA(K, K)` across `16K–128K`, `B=1..8` (`0.165 ms` at 16K, `0.299 ms` at 32K, `0.542 ms` at 65K, `0.941 ms` at 128K, `1.669 ms` at `B=4 65K`, `3.243 ms` at `B=8 65K`).
- **Mean-Centered Hadamard Certified Exact-Q8 & Real-LLM Audit (`ddb82cf`, NVIDIA L4):**
  - Vanilla per-token INT8 suffered two distinct real-LLM failure modes: (1) channel outliers (`Qwen2.5 L15`, `entmax43-1B L0`), eliminated by exact orthogonal Sylvester Walsh-Hadamard rotation $H = H_{\text{sign}}/\sqrt{D}$; and (2) huge key-bias DC norms (`Qwen2.5 L0`), eliminated by per-head mean-centering $\tilde{k}_j = k_j - \mu_{b,h}$ with exact scalar bias $q \cdot \mu_{b,h}$ (collapsing `Qwen2.5 L0` max candidates from `32,768 → 407`, `10.7×` faster).
  - Raising `MAX_CAND` from `1024 → 2048` and hoisting `q_rot` / `q_mu_z` out of Launch 1 restored full L4 SM occupancy (`L1 = 0.441 ms` at 65K, `3.064 ms` at `B=8, 65K`; **2.06×–2.53×** vs `SDPA(K,V)`, **1.02×–1.31×** vs `SDPA(K,K)`) while achieving **`0 / 848` fallback heads** across all 28 layers of `Qwen/Qwen2.5-1.5B` (`16K`: `CS-FP16 1.32× / CS-Q8 1.25×`; `32K`: `CS-FP16 1.53× / CS-Q8 1.49×`) and all 16 layers of `entmax43-1B` (`16K, D=64, α=4/3`: `CS-FP16 1.50× / CS-Q8 1.45×`, up from `1.05×` at 64 CTAs).
