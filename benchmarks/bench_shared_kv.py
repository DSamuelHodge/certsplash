"""Shared-KV (K=V, arXiv:2606.04032) exactness verification & cold-L2 decode benchmark.

Verifies:
  1. 50% KV-cache VRAM reduction with `CertPagedKVCache(shared_kv=True)`.
  2. Exact FP64 oracle agreement for `shared_kv=True` across sparse + diffuse regimes,
     `append_cache=True` across page boundaries, and CUDA-Graph replay.
  3. Cold-L2 CUDA-Graph latency: Dense SDPA (K,V vs K,K) vs CertSplash-Exact (K,V vs shared K=V)
     across 4K-128K sparse decode and 65K diffuse regimes (sigma=0.3, alpha=1.5 / 1.25).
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


def verify_shared_kv_correctness(device: str):
    print("=== 1. Shared-KV (K=V) Exactness, Append, & CUDA-Graph Verification ===")
    B, Hq, Hkv, S, D, ps = 2, 32, 8, 2047, 128, 16
    torch.manual_seed(42)
    q = torch.randn(B, Hq, 1, D, device=device, dtype=torch.float16)
    k = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16) * 1.5

    sep_cache = CertPagedKVCache(page_size=ps, max_seq_len=S + 32, shared_kv=False)
    sep_cache.initialize(k, k)
    sh_cache = CertPagedKVCache(page_size=ps, max_seq_len=S + 32, shared_kv=True)
    sh_cache.initialize(k)

    sep_mb = sep_cache.kv.numel() * sep_cache.kv.element_size() / 1e6
    sh_mb = sh_cache.kv.numel() * sh_cache.kv.element_size() / 1e6
    assert abs(sep_mb - 2.0 * sh_mb) < 1e-6, f"Expected 2x KV VRAM savings, got {sep_mb} vs {sh_mb}"
    print(f"  KV VRAM check: separate={sep_mb:.2f}MB vs shared_kv={sh_mb:.2f}MB ({sep_mb / sh_mb:.1f}x reduction)")

    # Exactness vs FP64 oracle across sparse + diffuse alphas
    for alpha in (1.25, 1.5, 2.0):
        ref = oracle_decode_f64(q, k, k, alpha)
        out_sh = certsplash_decode(q, sh_cache, alpha=alpha, mode="exact", append_cache=False)
        err = (out_sh.double() - ref).abs().max().item()
        assert err < 2e-3, f"shared_kv alpha={alpha} err={err}"
        print(f"  Exactness (S={S}, alpha={alpha:.2f}): max_abs_err={err:.2e}")

    # Append across page boundary (2047 -> 2052) with v_new=None + CUDA-Graph replay
    k_steps = [torch.randn(B, Hkv, 1, D, device=device, dtype=torch.float16) * 1.5 for _ in range(5)]
    k_buf = torch.empty_like(k_steps[0])
    out_buf = torch.empty_like(q)

    # Warmup & capture graph with append_cache=True, v_new=None
    k_buf.copy_(k_steps[0])
    certsplash_decode(q, sh_cache, k_buf, out=out_buf, alpha=1.5, mode="exact", append_cache=True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        certsplash_decode(q, sh_cache, k_buf, out=out_buf, alpha=1.5, mode="exact", append_cache=True)
    for ks in k_steps[1:]:
        k_buf.copy_(ks)
        g.replay()
    sh_cache.sync_host()
    k_full = torch.cat([k] + k_steps, dim=2)
    ref_full = oracle_decode_f64(q, k_full, k_full, 1.5)
    err_graph = (out_buf.double() - ref_full).abs().max().item()
    assert err_graph < 2e-3, f"shared_kv graph append err={err_graph}"
    print(f"  CUDA-Graph append_cache=True (v_new=None, 5 steps across page boundary): max_abs_err={err_graph:.2e}")
    print("  SHARED-KV VERIFICATION PASSED!\n")


def bench_shared_kv(device: str, l2_flush: torch.Tensor):
    Hq, Hkv, D, ps = 32, 8, 128, 16
    print("=== 2. Cold-L2 Decode: Separate (K,V) vs Shared-KV (K=V) (Llama-3-8B Hq=32 Hkv=8 D=128) ===")
    cases = [
        (1, 16384, 2.5, 1.5, "sparse 16K"),
        (1, 32768, 2.5, 1.5, "sparse 32K"),
        (1, 65536, 2.5, 1.5, "sparse 65K"),
        (1, 131072, 2.5, 1.5, "sparse 128K"),
        (1, 65536, 0.3, 1.5, "diffuse a=1.5"),
        (1, 65536, 0.3, 1.25, "diffuse a=1.25"),
    ]
    for B, S, sigma, alpha, label in cases:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        q = torch.randn(B, Hq, 1, D, device=device, dtype=torch.float16)
        q = q / q.norm(dim=-1, keepdim=True) * math.sqrt(D)
        k = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16) * sigma
        v = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16)

        t_sdpa_sep = time_cold_l2_graph(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True), l2_flush)
        t_sdpa_sh = time_cold_l2_graph(lambda: F.scaled_dot_product_attention(q, k, k, enable_gqa=True), l2_flush)

        sep_cache = CertPagedKVCache(page_size=ps, shared_kv=False)
        sep_cache.initialize(k, v)
        out = torch.empty_like(q)
        t_cs_sep = time_cold_l2_graph(
            lambda: certsplash_decode(q, sep_cache, out=out, alpha=alpha, mode="exact", append_cache=False),
            l2_flush,
        )
        l1_sep, l2_sep = profile_l1_l2(
            lambda: certsplash_decode(q, sep_cache, out=out, alpha=alpha, mode="exact", append_cache=False),
            l2_flush,
            iters=5,
        )
        del sep_cache

        sh_cache = CertPagedKVCache(page_size=ps, shared_kv=True)
        sh_cache.initialize(k)
        t_cs_sh = time_cold_l2_graph(
            lambda: certsplash_decode(q, sh_cache, out=out, alpha=alpha, mode="exact", append_cache=False),
            l2_flush,
        )
        l1_sh, l2_sh = profile_l1_l2(
            lambda: certsplash_decode(q, sh_cache, out=out, alpha=alpha, mode="exact", append_cache=False),
            l2_flush,
            iters=5,
        )
        del sh_cache, q, k, v, out

        print(
            f"  {label:<14} | SDPA(sep/sh)={t_sdpa_sep:.3f}/{t_sdpa_sh:.3f}ms | "
            f"CS-Sep={t_cs_sep:.3f}ms ({l1_sep:.3f}/{l2_sep:.3f}) | "
            f"CS-Shared={t_cs_sh:.3f}ms ({l1_sh:.3f}/{l2_sh:.3f}) | "
            f"Sh vs SDPA-Sep={t_sdpa_sep / t_cs_sh:.2f}x | Sh vs SDPA-Sh={t_sdpa_sh / t_cs_sh:.2f}x"
        )


def main():
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    l2_flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)
    verify_shared_kv_correctness(device)
    bench_shared_kv(device, l2_flush)


if __name__ == "__main__":
    main()
