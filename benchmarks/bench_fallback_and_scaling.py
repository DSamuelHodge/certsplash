"""Reproducible cold-L2 decode scaling, FlashInfer paged comparison, and fallback-regime + FP64 accuracy suite.

Usage:
    python benchmarks/bench_fallback_and_scaling.py
    python benchmarks/bench_fallback_and_scaling.py --skip-scaling
    python benchmarks/bench_fallback_and_scaling.py --skip-fallback
"""

import argparse
import gc
import math
import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

from certsplash import CertPagedKVCache, certsplash_decode

try:
    import flashinfer
    HAS_FLASHINFER = True
except ImportError:
    HAS_FLASHINFER = False


def oracle_decode_f64(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: float) -> torch.Tensor:
    """Exact FP64 bisection oracle for decode attention (chunked over heads for low VRAM)."""
    B, Hq, _, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    outs = []
    step_h = max(G, 8 - (8 % G))
    for h0 in range(0, Hq, step_h):
        h1 = min(h0 + step_h, Hq)
        q_h = q[:, h0:h1].double()
        k_h = k[:, h0 // G : h1 // G].repeat_interleave(G, dim=1).double()
        v_h = v[:, h0 // G : h1 // G].repeat_interleave(G, dim=1).double()
        s = torch.matmul(q_h, k_h.transpose(-1, -2)) / math.sqrt(D)
        z = s * (alpha - 1.0)
        beta = 1.0 / (alpha - 1.0)
        m = z.max(dim=-1, keepdim=True).values
        lo, hi = m - 1.0, m.clone()
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            tot = torch.clamp(z - mid, min=0.0).pow(beta).sum(dim=-1, keepdim=True)
            lo = torch.where(tot > 1.0, mid, lo)
            hi = torch.where(tot <= 1.0, mid, hi)
        tau = 0.5 * (lo + hi)
        p = torch.clamp(z - tau, min=0.0).pow(beta)
        outs.append(torch.matmul(p, v_h))
    return torch.cat(outs, dim=1)


def time_cold_l2_graph(fn, l2_flush: torch.Tensor, iters: int = 15) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    times = []
    for _ in range(iters):
        l2_flush.zero_()
        torch.cuda.synchronize()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    del g
    return sorted(times)[len(times) // 2]


def profile_l1_l2(fn, l2_flush: torch.Tensor, iters: int = 9) -> tuple[float, float]:
    l1s, l2s = [], []
    for _ in range(iters):
        l2_flush.zero_()
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        l1_iter, l2_iter = 0.0, 0.0
        for evt in prof.key_averages():
            if "_splitk_exact_k_scan_kernel" in evt.key or "_splitk_cert_q8_k_scan_kernel" in evt.key:
                l1_iter += evt.device_time_total / 1000.0
            elif (
                "_splitk_exact_tau_v_kernel" in evt.key
                or "_splitk_cert_q8_tau_v_kernel" in evt.key
                or "_splitk_exact_diffuse_v_kernel" in evt.key
                or "_splitk_exact_diffuse_reduce_kernel" in evt.key
            ):
                l2_iter += evt.device_time_total / 1000.0
        l1s.append(l1_iter)
        l2s.append(l2_iter)
    return sorted(l1s)[len(l1s) // 2], sorted(l2s)[len(l2s) // 2]


def run_scaling_sweep(device: str, l2_flush: torch.Tensor):
    Hq, Hkv, D, ps = 32, 8, 128, 16
    fi_ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device) if HAS_FLASHINFER else None
    print("=== 1. Cold-L2 CUDA-Graph Scaling: B=1 (4K-128K) & B>1 (Llama-3-8B Hq=32 Hkv=8 D=128, sigma=2.5, alpha=1.5) ===")
    configs = [
        (1, 4096), (1, 16384), (1, 32768), (1, 65536), (1, 131072),
        (4, 16384), (8, 16384), (16, 16384), (4, 65536), (8, 65536),
    ]
    for B, S in configs:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        q = torch.randn(B, Hq, 1, D, device=device, dtype=torch.float16)
        q = q / q.norm(dim=-1, keepdim=True) * math.sqrt(D)
        k = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16) * 2.5
        v = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16)

        t_sdpa = time_cold_l2_graph(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True), l2_flush)

        fi_str = ""
        if HAS_FLASHINFER:
            n_pg = S // ps
            tot_pg = B * n_pg
            kp = k.permute(0, 2, 1, 3).reshape(tot_pg, ps, Hkv, D).contiguous()
            vp = v.permute(0, 2, 1, 3).reshape(tot_pg, ps, Hkv, D).contiguous()
            q_fi = q[:, :, 0, :].contiguous()
            indptr = torch.arange(0, B + 1, device=device, dtype=torch.int32) * n_pg
            indices = torch.arange(0, tot_pg, device=device, dtype=torch.int32)
            last_len = torch.full((B,), ps, device=device, dtype=torch.int32)
            best_fi = float("inf")
            for use_tc in (True, False):
                w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(fi_ws, "NHD", use_tensor_cores=use_tc)
                w.plan(indptr, indices, last_len, Hq, Hkv, D, ps, q_data_type=torch.float16, kv_data_type=torch.float16)
                best_fi = min(best_fi, time_cold_l2_graph(lambda: w.run(q_fi, (kp, vp)), l2_flush))
            fi_str = f" | FlashInfer={best_fi:.3f}ms"
            del kp, vp

        cache = CertPagedKVCache(page_size=ps)
        cache.initialize(k, v)
        out = torch.empty_like(q)
        t_cs = time_cold_l2_graph(
            lambda: certsplash_decode(q, cache, out=out, alpha=1.5, mode="exact", append_cache=False, use_split_max_lb=True),
            l2_flush,
        )
        l1, l2 = profile_l1_l2(
            lambda: certsplash_decode(q, cache, out=out, alpha=1.5, mode="exact", append_cache=False, use_split_max_lb=True),
            l2_flush,
            iters=5,
        )
        kv_mb = 2 * B * Hkv * S * D * 2 / 1e6
        sc_mb = B * Hq * S * 4 / 1e6
        vs_fi = f" | vs_FI={best_fi/t_cs:.2f}x" if HAS_FLASHINFER else ""
        print(
            f"  B={B:<2} S={S:<6} | KV={kv_mb:6.1f}MB SC={sc_mb:5.1f}MB | SDPA={t_sdpa:.3f}ms{fi_str} | "
            f"Exact={t_cs:.3f}ms (L1={l1:.3f}/L2={l2:.3f}) | vs_SDPA={t_sdpa/t_cs:.2f}x{vs_fi}"
        )
        del cache, q, k, v, out


def run_fallback_sweep(device: str, l2_flush: torch.Tensor):
    B, S, Hq, Hkv, D, ps = 1, 65536, 32, 8, 128, 16
    print("\n=== 2. Cold-L2 Fallback-Regime & Split-Max LB Sweep + Exact FP64 Oracle Errors (S=65536) ===")
    for sigma, alpha in [(2.5, 1.5), (1.0, 1.5), (0.3, 1.5), (0.3, 2.0), (0.3, 1.25)]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        q = torch.randn(B, Hq, 1, D, device=device, dtype=torch.float16)
        q = q / q.norm(dim=-1, keepdim=True) * math.sqrt(D)
        k = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16) * sigma
        v = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16)
        ref = oracle_decode_f64(q, k, v, alpha)
        cache = CertPagedKVCache(page_size=ps)
        cache.initialize(k, v)
        out = torch.empty_like(q)

        for lb in (False, True):
            for _ in range(3):
                _, st = certsplash_decode(
                    q, cache, out=out, alpha=alpha, mode="exact", append_cache=False, return_stats=True, use_split_max_lb=lb
                )
            torch.cuda.synchronize()
            diff = (out.double() - ref).abs()
            ae = diff.max().item()
            ri = ae / max(ref.abs().max().item(), 1e-12)
            rl2 = (diff.pow(2).sum().sqrt() / ref.pow(2).sum().sqrt().clamp(min=1e-12)).item()
            l1, l2 = profile_l1_l2(
                lambda: certsplash_decode(q, cache, out=out, alpha=alpha, mode="exact", append_cache=False, use_split_max_lb=lb),
                l2_flush,
            )
            print(
                f"  sigma={sigma:<3} alpha={alpha:<4} LB={str(lb):<5} | fb={st['fallback_heads']:2d}/32 max_c={st['max_cand_count']:5d} | "
                f"L1={l1:.3f}ms L2={l2:.3f}ms Tot={l1+l2:.3f}ms | err abs={ae:.2e} rel_inf={ri:.2e} rel_L2={rl2:.2e}"
            )
        del cache, q, k, v, out, ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-scaling", action="store_true")
    parser.add_argument("--skip-fallback", action="store_true")
    args = parser.parse_args()

    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | FlashInfer: {HAS_FLASHINFER}")
    l2_flush = torch.empty(128 * 1024 * 1024 // 4, device=device, dtype=torch.float32)
    if not args.skip_scaling:
        run_scaling_sweep(device, l2_flush)
    if not args.skip_fallback:
        run_fallback_sweep(device, l2_flush)


if __name__ == "__main__":
    main()
