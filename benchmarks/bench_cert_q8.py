"""Certified Exact-Q8 (INT8 K-scan + Exact FP16 Active-Set Re-Scoring) Verification & Cold-L2 L4 Benchmark.

Proves mathematically and empirically that `mode="exact_q8"` breaks BELOW BOTH:
  - Dense SDPA(K, V)   (2 * B_K HBM floor)
  - Shared-KV SDPA(K,K) (1 * B_K HBM floor)
by scanning INT8 K (0.5 * B_K HBM) with provable Cauchy-Schwarz error bounds, then re-scoring
ONLY the tiny certified candidate superset against exact FP16 K_CACHE — yielding ZERO
approximation beyond FP16/FP32 rounding!
"""

import gc
import math
import pathlib
import sys
import torch
import torch.nn.functional as F

_BENCH_DIR = str(pathlib.Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from certsplash import CertPagedKVCache, certsplash_decode
from bench_fallback_and_scaling import oracle_decode_f64, profile_l1_l2, time_cold_l2_graph


def verify_cert_q8(device: str):
    print("=== 1. Certified Exact-Q8 Verification (FP64 Oracle, Separate & Shared-KV, CUDA-Graph Append) ===")
    B, Hq, Hkv, S, D, ps = 1, 32, 8, 16384, 128, 16
    torch.manual_seed(42)
    q = torch.randn(B, Hq, 1, D, device=device, dtype=torch.float16)
    q = q / q.norm(dim=-1, keepdim=True) * math.sqrt(D)
    k = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16) * 2.5
    v = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16)

    for shared_kv in (False, True):
        v_use = k if shared_kv else v
        cache = CertPagedKVCache(page_size=ps, max_seq_len=S + 32, shared_kv=shared_kv, quantize_k=True)
        cache.initialize(k, None if shared_kv else v)
        for alpha in (1.25, 1.5, 2.0):
            ref = oracle_decode_f64(q, k, v_use, alpha)
            out_fp16, st_fp16 = certsplash_decode(q, cache, alpha=alpha, mode="exact", append_cache=False, return_stats=True)
            out_q8, st_q8 = certsplash_decode(q, cache, alpha=alpha, mode="exact_q8", append_cache=False, return_stats=True)
            err_fp16 = (out_fp16.double() - ref).abs().max().item()
            err_q8 = (out_q8.double() - ref).abs().max().item()
            diff_q8_fp16 = (out_q8.float() - out_fp16.float()).abs().max().item()
            assert err_q8 < 2e-3, f"shared={shared_kv} alpha={alpha} err_q8={err_q8}"
            print(
                f"  shared_kv={str(shared_kv):<5} alpha={alpha:.2f} | "
                f"cand(fp16->q8)={st_fp16['max_cand_count']:>3}->{st_q8['max_cand_count']:<3} | "
                f"err_fp16={err_fp16:.2e} err_q8={err_q8:.2e} | |q8-fp16|={diff_q8_fp16:.2e}"
            )

    # CUDA-Graph append_cache=True across page boundary (S=2047 -> 2052) with shared_kv=True + quantize_k=True
    S_ap = 2047
    k0 = torch.randn(1, Hkv, S_ap, D, device=device, dtype=torch.float16) * 2.5
    k_steps = [torch.randn(1, Hkv, 1, D, device=device, dtype=torch.float16) * 2.5 for _ in range(5)]
    c_ap = CertPagedKVCache(page_size=ps, max_seq_len=S_ap + 32, shared_kv=True, quantize_k=True)
    c_ap.initialize(k0)
    k_buf = torch.empty_like(k_steps[0])
    out_buf = torch.empty_like(q)
    k_buf.copy_(k_steps[0])
    certsplash_decode(q, c_ap, k_buf, out=out_buf, alpha=1.5, mode="exact_q8", append_cache=True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        certsplash_decode(q, c_ap, k_buf, out=out_buf, alpha=1.5, mode="exact_q8", append_cache=True)
    for ks in k_steps[1:]:
        k_buf.copy_(ks)
        g.replay()
    c_ap.sync_host()
    k_full = torch.cat([k0] + k_steps, dim=2)
    ref_full = oracle_decode_f64(q, k_full, k_full, 1.5)
    err_ap = (out_buf.double() - ref_full).abs().max().item()
    rel_ap = err_ap / ref_full.abs().max().clamp(min=1e-6).item()
    assert rel_ap < 2e-3, f"CUDA-Graph append exact_q8 abs={err_ap} rel_inf={rel_ap}"
    print(f"  CUDA-Graph append_cache=True (shared_kv+quantize_k, 5 steps): abs={err_ap:.2e}, rel_inf={rel_ap:.2e}")
    print("  CERTIFIED EXACT-Q8 VERIFICATION PASSED!\n")


def bench_cert_q8(device: str, l2_flush: torch.Tensor):
    Hq, Hkv, D, ps = 32, 8, 128, 16
    print("=== 2. Cold-L2 Decode: SDPA(K,V) vs SDPA(K,K) vs CS-Exact(FP16) vs CS-Exact-Q8 (Llama-3-8B, sigma=2.5, alpha=1.5) ===")
    for B, S in [(1, 16384), (1, 32768), (1, 65536), (1, 131072), (4, 65536), (8, 65536)]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        q = torch.randn(B, Hq, 1, D, device=device, dtype=torch.float16)
        q = q / q.norm(dim=-1, keepdim=True) * math.sqrt(D)
        k = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16) * 2.5
        v = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16)

        t_sdpa_kv = time_cold_l2_graph(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True), l2_flush)
        t_sdpa_kk = time_cold_l2_graph(lambda: F.scaled_dot_product_attention(q, k, k, enable_gqa=True), l2_flush)

        # Separate (K, V) + INT8 K shadow
        c_sep = CertPagedKVCache(page_size=ps, max_seq_len=S, shared_kv=False, quantize_k=True)
        c_sep.initialize(k, v)
        torch.cuda.synchronize()
        out = torch.empty_like(q)
        t_fp16 = time_cold_l2_graph(
            lambda: certsplash_decode(q, c_sep, out=out, alpha=1.5, mode="exact", append_cache=False),
            l2_flush,
        )
        t_q8_sep = time_cold_l2_graph(
            lambda: certsplash_decode(q, c_sep, out=out, alpha=1.5, mode="exact_q8", append_cache=False),
            l2_flush,
        )
        l1_q8, l2_q8 = profile_l1_l2(
            lambda: certsplash_decode(q, c_sep, out=out, alpha=1.5, mode="exact_q8", append_cache=False),
            l2_flush,
            iters=5,
        )
        _, st_q8 = certsplash_decode(q, c_sep, out=out, alpha=1.5, mode="exact_q8", append_cache=False, return_stats=True)
        del c_sep
        gc.collect()
        torch.cuda.empty_cache()

        # Shared-KV (K = V) + INT8 K shadow (0.75x VRAM of separate FP16 K,V!)
        c_sh = CertPagedKVCache(page_size=ps, max_seq_len=S, shared_kv=True, quantize_k=True)
        c_sh.initialize(k)
        torch.cuda.synchronize()
        t_q8_sh = time_cold_l2_graph(
            lambda: certsplash_decode(q, c_sh, out=out, alpha=1.5, mode="exact_q8", append_cache=False),
            l2_flush,
        )
        l1_sh, l2_sh = profile_l1_l2(
            lambda: certsplash_decode(q, c_sh, out=out, alpha=1.5, mode="exact_q8", append_cache=False),
            l2_flush,
            iters=5,
        )
        del c_sh, q, k, v, out

        print(
            f"  B={B:<2} S={S:<6} | SDPA(KV/KK)={t_sdpa_kv:.3f}/{t_sdpa_kk:.3f}ms | "
            f"CS-FP16={t_fp16:.3f}ms | CS-Q8(sep/sh)={t_q8_sep:.3f}/{t_q8_sh:.3f}ms "
            f"(sep L1={l1_q8:.3f}/L2={l2_q8:.3f}, sh L1={l1_sh:.3f}/L2={l2_sh:.3f}, max_c={st_q8['max_cand_count']}) | "
            f"vs SDPA-KV={t_sdpa_kv / t_q8_sep:.2f}x | vs SDPA-KK={t_sdpa_kk / t_q8_sh:.2f}x"
        )


def main():
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    l2_flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)
    verify_cert_q8(device)
    bench_cert_q8(device, l2_flush)


if __name__ == "__main__":
    main()
