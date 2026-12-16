"""Real-LLM Post-RoPE Audit for Certified Exact-Q8 (`mode="exact_q8"`).

Audits `CS-Exact-Q8` vs `CS-Exact(FP16)` vs Dense `SDPA(K,V)` / `SDPA(K,K)` on real post-RoPE
hidden states from:
  1. `Qwen/Qwen2.5-1.5B` (28 layers, Hq=12, Hkv=2, D=128, alpha=1.5, S=16384 & 32768)
  2. `afonso-baldo/1B_cpt_dolmino_entmax43_lr2e-5_decay-step-25000` (16 layers, Hq=32, Hkv=8, D=64, alpha=4/3, S=16384)

Measures per-layer and full-model summed:
  - Exact FP64 oracle error (`max_abs_err` and `rel_inf`) for both `exact` and `exact_q8`
  - Certified candidate counts (`mean_cand`, `max_cand`, `fallback_heads > 1024`)
  - Cold-L2 CUDA-Graph decode latency (`SDPA(K,V)`, `SDPA(K,K)`, `CS-FP16`, `CS-Exact-Q8`)

Usage:
    python benchmarks/bench_cert_q8_real_llm.py
    python benchmarks/bench_cert_q8_real_llm.py --models qwen25
    python benchmarks/bench_cert_q8_real_llm.py --models entmax43
"""

import argparse
import gc
import glob
import math
import pathlib
import sys
import torch
import torch.nn.functional as F

_BENCH_DIR = str(pathlib.Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from certsplash import CertPagedKVCache, certsplash_decode
from bench_fallback_and_scaling import oracle_decode_f64, time_cold_l2_graph


def load_real_code_corpus(min_chars: int = 450_000) -> str:
    texts = []
    total = 0
    for pattern in ("nn/modules/*.py", "nn/functional.py", "optim/*.py", "distributions/*.py"):
        for fp in sorted(glob.glob(str(pathlib.Path(torch.__file__).parent / pattern))):
            txt = pathlib.Path(fp).read_text(errors="ignore")
            texts.append(txt)
            total += len(txt)
            if total >= min_chars:
                return "\n\n".join(texts)
    return "\n\n".join(texts)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def _rot(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (_rot(q) * sin), (k * cos) + (_rot(k) * sin)


@torch.no_grad()
def audit_model(
    model_id: str,
    *,
    seq_len: int,
    alpha: float,
    l2_flush: torch.Tensor,
    device: str = "cuda",
    page_size: int = 16,
    rep_layers: tuple[int, ...] = (),
):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"\n=== Real-LLM Audit: {model_id} (S={seq_len}, alpha={alpha:.4f}) ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    corpus = load_real_code_corpus(min_chars=max(450_000, seq_len * 16))
    ids = tok(corpus, return_tensors="pt", truncation=True, max_length=seq_len + 1).input_ids.to(device)
    if ids.shape[1] < seq_len:
        # Repeat non-trivially only if corpus shorter than seq_len
        reps = (seq_len // ids.shape[1]) + 2
        ids = ids.repeat(1, reps)[:, : seq_len + 1]
    actual_s = ids.shape[1] - 1

    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float16, device_map=device, attn_implementation="sdpa"
    )
    model.eval()
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    hq = cfg.num_attention_heads
    hkv = getattr(cfg, "num_key_value_heads", hq)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // hq)
    print(f"  Config: layers={n_layers}, Hq={hq}, Hkv={hkv}, D={head_dim}, S={actual_s}")

    captured_cpu: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    hooks = []

    def _make_hook(layer_idx: int):
        def _hook(module, args, kwargs):
            hidden_states = args[0] if len(args) > 0 else kwargs["hidden_states"]
            pos_emb = kwargs.get("position_embeddings", None)
            if pos_emb is None and len(args) > 1:
                pos_emb = args[1]
            bsz, q_len, _ = hidden_states.shape
            q_p = module.q_proj(hidden_states).view(bsz, q_len, hq, head_dim).transpose(1, 2)
            k_p = module.k_proj(hidden_states).view(bsz, q_len, hkv, head_dim).transpose(1, 2)
            v_p = module.v_proj(hidden_states).view(bsz, q_len, hkv, head_dim).transpose(1, 2)
            if hasattr(module, "q_norm") and module.q_norm is not None:
                q_p = module.q_norm(q_p)
            if hasattr(module, "k_norm") and module.k_norm is not None:
                k_p = module.k_norm(k_p)
            if pos_emb is not None:
                cos, sin = pos_emb
                q_p, k_p = _apply_rope(q_p, k_p, cos, sin)
            captured_cpu[layer_idx] = (
                q_p[:, :, -1:, :].contiguous().cpu(),
                k_p[:, :, :actual_s, :].contiguous().cpu(),
                v_p[:, :, :actual_s, :].contiguous().cpu(),
            )
        return _hook

    for idx, layer in enumerate(model.model.layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(_make_hook(idx), with_kwargs=True))

    _ = model(ids, use_cache=False)
    for h in hooks:
        h.remove()
    del model, ids
    gc.collect()
    torch.cuda.empty_cache()

    tot_sdpa_kv = 0.0
    tot_sdpa_kk = 0.0
    tot_fp16 = 0.0
    tot_q8 = 0.0
    max_err_fp16 = 0.0
    max_err_q8 = 0.0
    max_rel_q8 = 0.0
    tot_fb_fp16 = 0
    tot_fb_q8 = 0
    tot_heads = n_layers * hq
    sum_mean_c_fp16 = 0.0
    sum_mean_c_q8 = 0.0
    global_max_c_fp16 = 0
    global_max_c_q8 = 0

    for layer_idx in range(n_layers):
        q_c, k_c, v_c = captured_cpu.pop(layer_idx)
        q = q_c.to(device)
        k = k_c.to(device)
        v = v_c.to(device)
        del q_c, k_c, v_c

        cache = CertPagedKVCache(page_size=page_size, max_seq_len=actual_s, shared_kv=False, quantize_k=True)
        cache.initialize(k, v)
        torch.cuda.synchronize()
        out_fp16 = torch.empty_like(q)
        out_q8 = torch.empty_like(q)

        _, st_fp16 = certsplash_decode(q, cache, out=out_fp16, alpha=alpha, mode="exact", append_cache=False, return_stats=True)
        _, st_q8 = certsplash_decode(q, cache, out=out_q8, alpha=alpha, mode="exact_q8", append_cache=False, return_stats=True)

        ref = oracle_decode_f64(q, k, v, alpha)
        ref_scale = ref.abs().max().clamp(min=1e-6).item()
        err_fp16 = (out_fp16.double() - ref).abs().max().item()
        err_q8 = (out_q8.double() - ref).abs().max().item()
        rel_q8 = err_q8 / ref_scale
        assert rel_q8 < 3e-3, f"Layer {layer_idx}: exact_q8 rel_inf={rel_q8:.2e} (abs={err_q8:.2e})"

        t_sdpa_kv = time_cold_l2_graph(lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True), l2_flush, iters=11)
        t_sdpa_kk = time_cold_l2_graph(lambda: F.scaled_dot_product_attention(q, k, k, enable_gqa=True), l2_flush, iters=11)
        t_fp16 = time_cold_l2_graph(
            lambda: certsplash_decode(q, cache, out=out_fp16, alpha=alpha, mode="exact", append_cache=False),
            l2_flush,
            iters=11,
        )
        t_q8 = time_cold_l2_graph(
            lambda: certsplash_decode(q, cache, out=out_q8, alpha=alpha, mode="exact_q8", append_cache=False),
            l2_flush,
            iters=11,
        )

        tot_sdpa_kv += t_sdpa_kv
        tot_sdpa_kk += t_sdpa_kk
        tot_fp16 += t_fp16
        tot_q8 += t_q8
        max_err_fp16 = max(max_err_fp16, err_fp16)
        max_err_q8 = max(max_err_q8, err_q8)
        max_rel_q8 = max(max_rel_q8, rel_q8)
        tot_fb_fp16 += st_fp16["fallback_heads"]
        tot_fb_q8 += st_q8["fallback_heads"]
        sum_mean_c_fp16 += st_fp16["mean_cand_count"]
        sum_mean_c_q8 += st_q8["mean_cand_count"]
        global_max_c_fp16 = max(global_max_c_fp16, st_fp16["max_cand_count"])
        global_max_c_q8 = max(global_max_c_q8, st_q8["max_cand_count"])

        if (not rep_layers) or (layer_idx in rep_layers) or (st_q8["fallback_heads"] > 0):
            print(
                f"  L{layer_idx:>2} | cand(fp16->q8) mean={st_fp16['mean_cand_count']:>6.1f}->{st_q8['mean_cand_count']:>6.1f} "
                f"max={st_fp16['max_cand_count']:>5}->{st_q8['max_cand_count']:>5} fb={st_fp16['fallback_heads']:>2}->{st_q8['fallback_heads']:>2} | "
                f"err(fp16/q8)={err_fp16:.2e}/{err_q8:.2e} | "
                f"SDPA(KV/KK)={t_sdpa_kv:.3f}/{t_sdpa_kk:.3f}ms CS-FP16={t_fp16:.3f}ms CS-Q8={t_q8:.3f}ms "
                f"({t_sdpa_kv / t_q8:.2f}x KV)"
            )

        del cache, q, k, v, out_fp16, out_q8, ref
        gc.collect()
        torch.cuda.empty_cache()

    print(
        f"  SUMMARY ({n_layers} layers / {tot_heads} heads, S={actual_s}):\n"
        f"    Exactness vs FP64 Oracle : max_abs(fp16/q8)={max_err_fp16:.2e}/{max_err_q8:.2e}, max_rel_inf(q8)={max_rel_q8:.2e}\n"
        f"    Candidates (fp16 -> q8)  : mean={sum_mean_c_fp16 / n_layers:.1f}->{sum_mean_c_q8 / n_layers:.1f}, "
        f"max={global_max_c_fp16}->{global_max_c_q8}, fallback_heads={tot_fb_fp16}/{tot_heads}->{tot_fb_q8}/{tot_heads}\n"
        f"    Summed Cold-L2 Latency   : SDPA(KV)={tot_sdpa_kv:.3f}ms | SDPA(KK)={tot_sdpa_kk:.3f}ms | "
        f"CS-FP16={tot_fp16:.3f}ms ({tot_sdpa_kv / tot_fp16:.2f}x KV) | "
        f"CS-Q8={tot_q8:.3f}ms ({tot_sdpa_kv / tot_q8:.2f}x KV, {tot_sdpa_kk / tot_q8:.2f}x KK, {tot_fp16 / tot_q8:.2f}x FP16)"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["qwen25", "entmax43"], choices=["qwen25", "entmax43"])
    parser.add_argument("--qwen-lens", nargs="+", type=int, default=[16384, 32768])
    parser.add_argument("--entmax43-len", type=int, default=16384)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = "cuda"
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    l2_flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=device)

    if "qwen25" in args.models:
        for seq_len in args.qwen_lens:
            audit_model(
                "Qwen/Qwen2.5-1.5B",
                seq_len=seq_len,
                alpha=1.5,
                l2_flush=l2_flush,
                device=device,
                rep_layers=(0, 2, 14, 25, 27),
            )

    if "entmax43" in args.models:
        audit_model(
            "afonso-baldo/1B_cpt_dolmino_entmax43_lr2e-5_decay-step-25000",
            seq_len=args.entmax43_len,
            alpha=4.0 / 3.0,
            l2_flush=l2_flush,
            device=device,
            rep_layers=(0, 4, 8, 12, 15),
        )


if __name__ == "__main__":
    main()
