"""Rigorous GPU benchmark suite: CertSplash v0.4 vs AdaSplash-2, EntmaxKV, and PyTorch SDPA.

Methodology:
  - Primary benchmark: Real post-RoPE Q/K/V extracted from Qwen/Qwen2.5-1.5B on non-repetitive
    real source code/documentation (zero synthetic clustering).
  - Timing: CUDA-Graph median GPU latency (plus torch.profiler GPU kernel time for non-graphable
    baselines and eager medians for host+launch overhead), with Dense SDPA baselines.
  - Consistent batch size (B=1) across all sequence lengths in every scaling table.
  - Unclustered Llama-3-8B long-context decode scaling (4K..64K) included without planted page clusters.
"""

import glob
import math
import pathlib
import torch

from certsplash import CertPagedKVCache, certsplash_attn, certsplash_decode

try:
    from adasplash import adasplash_v2
except ImportError:
    adasplash_v2 = None

try:
    from entmaxkv import PagedKVCache as EntmaxKVCache
    from entmaxkv.attention_gaussian import sparse_attention_decode_gaussian_aware_entmax
    from entmaxkv.attention_topk import sparse_attention_decode_paged
except ImportError:
    EntmaxKVCache = None


def bench_eager_median_ms(fn, warmup=5, iters=25):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]


def bench_graph_median_ms(fn, warmup=10, iters=41, rep=10):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(rep):
            fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / rep)
    ts.sort()
    return ts[len(ts) // 2]


def bench_profiler_gpu_ms(fn, warmup=5, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
    return (sum(e.device_time_total for e in prof.key_averages()) / iters) / 1000.0


def extract_real_qwen25_qkv(seq_len=16384, layers=(2, 14, 25), cache_path="/content/qwen25_15b_real_qkv_16k.pt"):
    p = pathlib.Path(cache_path)
    if p.exists():
        return torch.load(p, weights_only=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    texts = []
    for fp in sorted(glob.glob(str(pathlib.Path(torch.__file__).parent / "nn/modules/*.py"))):
        texts.append(pathlib.Path(fp).read_text(errors="ignore"))
        if sum(len(t) for t in texts) > 250_000:
            break
    real_doc = "\n\n".join(texts)

    model_id = "Qwen/Qwen2.5-1.5B"
    tok = AutoTokenizer.from_pretrained(model_id)
    ids = tok(real_doc, return_tensors="pt", truncation=True, max_length=seq_len).input_ids.cuda()
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="cuda", attn_implementation="sdpa")
    model.eval()
    captured = {}
    handles = []

    def make_hook(li):
        def hook(module, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            pos_emb = kwargs.get("position_embeddings", None)
            bsz, q_len, _ = h.shape
            hd = module.head_dim
            q = module.q_proj(h).view(bsz, q_len, -1, hd).transpose(1, 2)
            k = module.k_proj(h).view(bsz, q_len, -1, hd).transpose(1, 2)
            v = module.v_proj(h).view(bsz, q_len, -1, hd).transpose(1, 2)
            if pos_emb is not None:
                cos, sin = pos_emb
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
            captured[li] = (q.detach().cpu(), k.detach().cpu(), v.detach().cpu())

        return hook

    for li in layers:
        handles.append(model.model.layers[li].self_attn.register_forward_pre_hook(make_hook(li), with_kwargs=True))
    with torch.no_grad():
        _ = model(ids, use_cache=False)
    for h in handles:
        h.remove()
    del model
    torch.cuda.empty_cache()
    torch.save(captured, p)
    return captured


def benchmark_real_qwen_decode(captured):
    print("=== 1. REAL QWEN2.5-1.5B POST-ROPE DECODE (B=1, Hq=12, Hkv=2, D=128, fp16, page=16, topk=32) ===")
    for S in [4096, 16384]:
        q_all, k_all, v_all = captured[14]
        q_d = q_all[:, :, S - 1 : S, :].cuda().contiguous()
        k_pre = k_all[:, :, :S, :].cuda().contiguous()
        v_pre = v_all[:, :, :S, :].cuda().contiguous()
        k_dum = torch.zeros(1, 2, 1, 128, device="cuda", dtype=torch.float16)
        v_dum = torch.zeros(1, 2, 1, 128, device="cuda", dtype=torch.float16)
        o_ct, o_ce = torch.empty_like(q_d), torch.empty_like(q_d)
        cs = CertPagedKVCache(page_size=16, max_seq_len=S + 64)
        cs.initialize(k_pre, v_pre)

        g_sdpa = bench_graph_median_ms(lambda: torch.nn.functional.scaled_dot_product_attention(q_d, k_pre, v_pre, enable_gqa=True))
        g_ct = bench_graph_median_ms(lambda: certsplash_decode(q_d, cs, out=o_ct, alpha=1.5, mode="topk", topk_pages=32, append_cache=False))
        g_ce = bench_graph_median_ms(lambda: certsplash_decode(q_d, cs, out=o_ce, alpha=1.5, mode="exact", topk_pages=32, append_cache=False))
        if EntmaxKVCache is not None:
            ekv = EntmaxKVCache(page_size=16, max_seq_len=S + 64)
            ekv.initialize(k_pre, v_pre)
            o_et, o_eg = torch.empty_like(q_d), torch.empty_like(q_d)
            g_et = bench_graph_median_ms(lambda: sparse_attention_decode_paged(q_d, ekv, k_dum, v_dum, o_et, topk_pages=32, alpha=1.5, append_cache=False))
            p_eg = bench_profiler_gpu_ms(lambda: sparse_attention_decode_gaussian_aware_entmax(q_d, ekv, k_dum, v_dum, o_eg, alpha=1.5, tau_mode="corrected", append_cache=False))
            print(f"  S={S:5d} Graph/GPU (ms): SDPA={g_sdpa:.3f} | EKV-TopK={g_et:.3f} | EKV-Gaus(prof)={p_eg:.3f} | CS-TopK={g_ct:.3f} | CS-Exact={g_ce:.3f}")
        else:
            print(f"  S={S:5d} Graph/GPU (ms): SDPA={g_sdpa:.3f} | CS-TopK={g_ct:.3f} | CS-Exact={g_ce:.3f}")


def benchmark_unclustered_llama3_decode():
    print("\n=== 2. UNCLUSTERED LONG-CONTEXT DECODE (Llama-3-8B: B=1, Hq=32, Hkv=8, D=128, CUDA-Graph GPU median ms) ===")
    print(f"{'SEQ_LEN':>7} | {'KV MB':>6} | {'SDPA(G)':>8} | {'EKV-T(G)':>8} | {'EKV-G(P)':>8} | {'CS-T(G)':>8} | {'CS-Exact(G)':>11} | {'Exact/SDPA':>10}")
    print("-" * 88)
    for S in [4096, 16384, 32768, 65536]:
        B, Hq, Hkv, D = 1, 32, 8, 128
        q_d = torch.randn(B, Hq, 1, D, device="cuda", dtype=torch.float16) * 2.0
        k_pre = torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.float16) * 1.8
        v_pre = torch.randn(B, Hkv, S, D, device="cuda", dtype=torch.float16)
        k_dum = torch.zeros(B, Hkv, 1, D, device="cuda", dtype=torch.float16)
        v_dum = torch.zeros(B, Hkv, 1, D, device="cuda", dtype=torch.float16)
        o_ct, o_ce = torch.empty_like(q_d), torch.empty_like(q_d)
        cs = CertPagedKVCache(page_size=16, max_seq_len=S + 64)
        cs.initialize(k_pre, v_pre)

        g_sdpa = bench_graph_median_ms(lambda: torch.nn.functional.scaled_dot_product_attention(q_d, k_pre, v_pre, enable_gqa=True), rep=5)
        g_ct = bench_graph_median_ms(lambda: certsplash_decode(q_d, cs, out=o_ct, alpha=1.5, mode="topk", topk_pages=32, append_cache=False), rep=5)
        g_ce = bench_graph_median_ms(lambda: certsplash_decode(q_d, cs, out=o_ce, alpha=1.5, mode="exact", topk_pages=32, append_cache=False), rep=5)
        kv_mb = 2 * B * Hkv * S * D * 2 / (1024 * 1024)
        if EntmaxKVCache is not None:
            ekv = EntmaxKVCache(page_size=16, max_seq_len=S + 64)
            ekv.initialize(k_pre, v_pre)
            o_et, o_eg = torch.empty_like(q_d), torch.empty_like(q_d)
            g_et = bench_graph_median_ms(lambda: sparse_attention_decode_paged(q_d, ekv, k_dum, v_dum, o_et, topk_pages=32, alpha=1.5, append_cache=False), rep=5)
            p_eg = bench_profiler_gpu_ms(lambda: sparse_attention_decode_gaussian_aware_entmax(q_d, ekv, k_dum, v_dum, o_eg, alpha=1.5, tau_mode="corrected", append_cache=False), iters=10)
            print(f"{S:>7} | {kv_mb:>6.1f} | {g_sdpa:>8.3f} | {g_et:>8.3f} | {p_eg:>8.3f} | {g_ct:>8.3f} | {g_ce:>11.3f} | {g_sdpa/g_ce:>9.2f}x")
        else:
            print(f"{S:>7} | {kv_mb:>6.1f} | {g_sdpa:>8.3f} | {'N/A':>8} | {'N/A':>8} | {g_ct:>8.3f} | {g_ce:>11.3f} | {g_sdpa/g_ce:>9.2f}x")


def benchmark_real_qwen_prefill_and_training(captured):
    q14, k14, v14 = captured[14]
    print("\n=== 3. REAL QWEN2.5-1.5B PREFILL INFERENCE (B=1, Hq=12, Hkv=2, D=128, fp16, causal, alpha=1.5) ===")
    print(f"{'N_CTX':>6} | {'SDPA':>8} | {'AS2(n2)':>8} | {'CS(n1)':>8} | {'CS(n2)':>8} | {'n2 vs AS2':>9}")
    print("-" * 62)
    for N in [1024, 2048, 4096, 8192, 16384]:
        q = q14[:, :, :N, :].cuda().contiguous()
        k = k14[:, :, :N, :].cuda().contiguous()
        v = v14[:, :, :N, :].cuda().contiguous()
        it = 21 if N <= 8192 else 11
        with torch.no_grad():
            t_sdpa = bench_eager_median_ms(lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True), warmup=5, iters=it)
            t_cs1 = bench_eager_median_ms(lambda: certsplash_attn(q, k, v, alpha=1.5, is_causal=True, niter=1), warmup=5, iters=it)
            t_cs2 = bench_eager_median_ms(lambda: certsplash_attn(q, k, v, alpha=1.5, is_causal=True, niter=2), warmup=5, iters=it)
            if adasplash_v2 is not None:
                t_as2 = bench_eager_median_ms(lambda: adasplash_v2(q, k, v, niter=2), warmup=5, iters=it)
                print(f"{N:>6} | {t_sdpa:>8.3f} | {t_as2:>8.3f} | {t_cs1:>8.3f} | {t_cs2:>8.3f} | {t_as2/t_cs2:>8.2f}x")
            else:
                print(f"{N:>6} | {t_sdpa:>8.3f} | {'N/A':>8} | {t_cs1:>8.3f} | {t_cs2:>8.3f} | {'N/A':>9}")

    print("\n=== 4. REAL QWEN2.5-1.5B TRAINING FWD+BWD (B=1, Hq=12, Hkv=2, D=128, fp16, causal, alpha=1.5) ===")
    print(f"{'N_CTX':>6} | {'SDPA':>8} | {'CS(n1)':>8} | {'CS(n2)':>8} | {'n1/SDPA':>8} | {'n2/SDPA':>8}")
    print("-" * 60)
    for N in [1024, 2048, 4096, 8192, 16384]:
        q0 = q14[:, :, :N, :].cuda().contiguous()
        k0 = k14[:, :, :N, :].cuda().contiguous()
        v0 = v14[:, :, :N, :].cuda().contiguous()
        do = torch.randn_like(q0)
        def run_t(fn):
            q = q0.detach().requires_grad_(True)
            k = k0.detach().requires_grad_(True)
            v = v0.detach().requires_grad_(True)
            fn(q, k, v).backward(do)
        it = 21 if N <= 8192 else 11
        t_sdpa = bench_eager_median_ms(lambda: run_t(lambda q, k, v: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)), warmup=5, iters=it)
        t_cs1 = bench_eager_median_ms(lambda: run_t(lambda q, k, v: certsplash_attn(q, k, v, alpha=1.5, is_causal=True, niter=1)), warmup=5, iters=it)
        t_cs2 = bench_eager_median_ms(lambda: run_t(lambda q, k, v: certsplash_attn(q, k, v, alpha=1.5, is_causal=True, niter=2)), warmup=5, iters=it)
        print(f"{N:>6} | {t_sdpa:>8.3f} | {t_cs1:>8.3f} | {t_cs2:>8.3f} | {t_sdpa/t_cs1:>7.2f}x | {t_sdpa/t_cs2:>7.2f}x")


if __name__ == "__main__":
    torch.manual_seed(42)
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}\n")
    captured = extract_real_qwen25_qkv()
    benchmark_real_qwen_decode(captured)
    benchmark_unclustered_llama3_decode()
    benchmark_real_qwen_prefill_and_training(captured)
