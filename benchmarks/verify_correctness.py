"""Strict exactness verification suite for CertSplash v0.4.

Covers:
  1. 1D row cert_entmax vs FP64 bisection oracle across alpha in {1.1, 1.25, 4/3, 1.5, 1.75, 2.0},
     multiple seeds, and an adversarial tail test ([0, -1.5, -1.5, -1.5, -20, ...]).
  2. Independent finite-difference gradcheck (FP32, TF32=OFF, relative + absolute tolerance)
     across alpha in {1.5, 4/3, 2.0, 1.25} and multiple seeds.
  3. Pruned path verification at N=2048 (FP32, TF32=OFF):
     - Pruned vs Unpruned exactness within FP32 solver tolerance (fwd, dQ, dK, dV)
     - Pruned vs FP64 oracle (fwd, dQ, dK, dV)
     - Measured Pass-1 bound-pruned fraction and active bmask pruned fraction assertions
  4. Prefill Fwd + Bwd vs differentiable FP64 oracle across all modes (causal, non-causal,
     GQA, non-pow2, varlen, ALiBi, alpha=1.5/2.0/4/3) with relative + absolute tolerances
     and multiple seeds.
  5. True Top-K-breaking Needle-in-a-Haystack decode test (randomized V on the needle page,
     asserting both needle head 0 AND all non-needle heads across multiple seeds).
  6. Controlled-logit exact decode sweep (alpha x sigma x S up to 65536) with candidate-count
     logging + direct tail-retention regression test at alpha=1.5 + split-max lower bound
     ablation (use_split_max_lb=True vs False).
  7. CPU unit test for `select_decode_pages` (no duplicate/tail/out-of-range pages across
     heterogeneous seq_lens) + GPU decode edge cases: B>1 with heterogeneous seq_lens,
     S % 16 != 0, fully masked rows (seq_len=0), tied maxima, append_cache=True across page
     boundaries, and CUDA-Graph replay vs eager (both append_cache=False and append_cache=True).
"""

import math
import torch

from certsplash import (
    CertPagedKVCache,
    cert_entmax,
    certsplash_attn,
    certsplash_decode,
    select_decode_pages,
)

SEEDS = (42, 123, 2025)


class _EntmaxOracleF64(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, alpha):
        z = logits.to(torch.float64) * (alpha - 1.0)
        beta = 1.0 / (alpha - 1.0)
        m = z.max(dim=-1, keepdim=True).values
        lo, hi = m - 1.0, m.clone()
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            s = torch.clamp(z - mid, min=0.0).pow(beta).sum(dim=-1, keepdim=True)
            lo = torch.where(s > 1.0, mid, lo)
            hi = torch.where(s <= 1.0, mid, hi)
        tau = 0.5 * (lo + hi)
        p = torch.clamp(z - tau, min=0.0).pow(beta)
        ctx.save_for_backward(p)
        ctx.alpha = alpha
        return p

    @staticmethod
    def backward(ctx, grad_out):
        (p,) = ctx.saved_tensors
        alpha = ctx.alpha
        gp = torch.where(p > 0.0, p.pow(2.0 - alpha), torch.zeros_like(p))
        gsum = gp.sum(dim=-1, keepdim=True).clamp(min=1e-30)
        dot = (grad_out * gp).sum(dim=-1, keepdim=True)
        return gp * (grad_out - dot / gsum), None


def ref_attn_f64(q, k, v, alpha=1.5, is_causal=True, varlen=None, alibi_slopes=None):
    B, Hq, N, D = q.shape
    Hkv = k.shape[1]
    k_e = k.repeat_interleave(Hq // Hkv, dim=1).to(torch.float64)
    v_e = v.repeat_interleave(Hq // Hkv, dim=1).to(torch.float64)
    s = torch.matmul(q.to(torch.float64), k_e.transpose(-1, -2)) / math.sqrt(D)
    if alibi_slopes is not None:
        idx = torch.arange(N, device=q.device, dtype=torch.float64)
        dist = idx[None, :] - idx[:, None]
        s = s + alibi_slopes.to(torch.float64)[None, :, None, None] * dist[None, None, :, :]
    if is_causal:
        mask = torch.triu(torch.ones(N, N, device=q.device, dtype=torch.bool), diagonal=1)
        s = s.masked_fill(mask, -float("inf"))
    if varlen is not None:
        for b, L in enumerate(varlen.tolist()):
            s[b, :, :, L:] = -float("inf")
    p = _EntmaxOracleF64.apply(s, alpha)
    out = torch.matmul(p, v_e)
    if varlen is not None:
        for b, L in enumerate(varlen.tolist()):
            out[b, :, L:, :] = 0.0
    return out


def ref_decode_f64(q, k, v, alpha=1.5, seq_lens=None):
    """Exact FP64 decode oracle handling arbitrary seq_lens (including seq_len=0)."""
    B, Hq, _, D = q.shape
    Hkv = k.shape[1]
    S = k.shape[2]
    k_e = k.repeat_interleave(Hq // Hkv, dim=1).to(torch.float64)
    v_e = v.repeat_interleave(Hq // Hkv, dim=1).to(torch.float64)
    q64 = q.to(torch.float64)
    if seq_lens is None:
        s64 = torch.matmul(q64, k_e.transpose(-1, -2)) / math.sqrt(D)
        p64 = _EntmaxOracleF64.apply(s64, alpha)
        return torch.matmul(p64, v_e)

    lens = seq_lens.tolist() if torch.is_tensor(seq_lens) else list(seq_lens)
    out = torch.zeros((B, Hq, 1, D), device=q.device, dtype=torch.float64)
    for b, L in enumerate(lens):
        if L <= 0:
            continue
        L_eff = min(int(L), S)
        s_b = torch.matmul(q64[b], k_e[b, :, :L_eff, :].transpose(-1, -2)) / math.sqrt(D)
        p_b = _EntmaxOracleF64.apply(s_b, alpha)
        out[b] = torch.matmul(p_b, v_e[b, :, :L_eff, :])
    return out


def build_controlled_keys(q: torch.Tensor, target_logits: torch.Tensor, noise_scale: float = 0.25) -> torch.Tensor:
    """Construct K such that q . k_i / sqrt(D) == target_logits_i (with orthogonal noise).

    Requires Hq == Hkv so each head has its own q.
    """
    qf = q.float()  # [B, H, 1, D]
    D = qf.shape[-1]
    q_norm2 = (qf * qf).sum(dim=-1, keepdim=True)  # [B, H, 1, 1]
    coeff = target_logits.float().unsqueeze(-1) * math.sqrt(D) / q_norm2  # [B, H, S, 1]
    k = coeff * qf
    if noise_scale > 0.0:
        noise = torch.randn_like(k) * noise_scale
        proj = (noise * qf).sum(dim=-1, keepdim=True) / q_norm2
        k = k + (noise - proj * qf)
    return k.to(q.dtype).contiguous()


def verify_1d_entmax(device: str):
    print("=== 1. 1D Row cert_entmax vs FP64 Oracle (Multi-Seed + Adversarial Tail) ===")
    alphas = [1.1, 1.25, 4.0 / 3.0, 1.5, 1.75, 2.0]
    for alpha in alphas:
        worst_err = 0.0
        for seed in SEEDS:
            torch.manual_seed(seed)
            x = torch.randn(128, 2048, device=device, dtype=torch.float32) * 2.0
            p = cert_entmax(x, alpha=alpha, n_iter=3 if alpha not in (1.5, 2.0) else 2)
            ref = _EntmaxOracleF64.apply(x, alpha).to(torch.float32)
            worst_err = max(worst_err, (p - ref).abs().max().item())
            torch.testing.assert_close(p, ref, rtol=1e-4, atol=1e-5)
        print(f"  alpha={alpha:<6.4f} (3 seeds) | max_err={worst_err:.2e}")

    # Direct adversarial tail: 1 at 0, 3 at -1.5, rest at -20 (alpha=1.5)
    x_tail = torch.full((4, 2048), -20.0, device=device, dtype=torch.float32)
    x_tail[:, 0] = 0.0
    x_tail[:, 1:4] = -1.5
    p_tail = cert_entmax(x_tail, alpha=1.5)
    ref_tail = _EntmaxOracleF64.apply(x_tail, 1.5).to(torch.float32)
    tail_err = (p_tail - ref_tail).abs().max().item()
    print(f"  adversarial tail (alpha=1.5) | tail_w={p_tail[0, 1].item():.5f} | max_err={tail_err:.2e}")
    assert 0.035 < p_tail[0, 1].item() < 0.039
    torch.testing.assert_close(p_tail, ref_tail, rtol=1e-5, atol=1e-6)


def verify_gradcheck(device: str):
    print("\n=== 2. Independent Finite-Difference Gradcheck (FP32, TF32=OFF, Relative + Abs) ===")
    cases = [
        ("Causal a=1.5 GQA2", 1.5, True),
        ("NonCausal a=4/3 GQA2", 4.0 / 3.0, False),
        ("Causal a=2.0 GQA2", 2.0, True),
        ("NonCausal a=1.25 GQA2", 1.25, False),
    ]
    for name, alpha, causal in cases:
        worst_abs = {"dQ": 0.0, "dK": 0.0, "dV": 0.0}
        worst_rel = {"dQ": 0.0, "dK": 0.0, "dV": 0.0}
        for seed in SEEDS[:2]:
            torch.manual_seed(seed)
            q = (torch.randn(1, 2, 16, 16, device=device, dtype=torch.float32) * 1.1).requires_grad_(True)
            k = (torch.randn(1, 1, 16, 16, device=device, dtype=torch.float32) * 1.1).requires_grad_(True)
            v = torch.randn(1, 1, 16, 16, device=device, dtype=torch.float32).requires_grad_(True)
            w = torch.randn_like(q)
            out = certsplash_attn(q, k, v, alpha=alpha, is_causal=causal, niter=3, use_bound_pruning=False)
            (out * w).sum().backward()
            eps = 1e-3
            for tname, ten, grad in [("dQ", q, q.grad), ("dK", k, k.grad), ("dV", v, v.grad)]:
                flat = ten.detach().clone().view(-1)
                gflat = grad.detach().view(-1)
                idxs = torch.randperm(flat.numel(), device=device)[:48]
                fd_vals = []
                ana_vals = []
                for idx in idxs:
                    with torch.no_grad():
                        orig = flat[idx].item()
                        flat[idx] = orig + eps
                        tp = flat.view_as(ten)
                        ap = (tp, k, v) if tname == "dQ" else ((q, tp, v) if tname == "dK" else (q, k, tp))
                        lp = (certsplash_attn(*ap, alpha=alpha, is_causal=causal, niter=3, use_bound_pruning=False) * w).sum().item()
                        flat[idx] = orig - eps
                        tm = flat.view_as(ten)
                        am = (tm, k, v) if tname == "dQ" else ((q, tm, v) if tname == "dK" else (q, k, tm))
                        lm = (certsplash_attn(*am, alpha=alpha, is_causal=causal, niter=3, use_bound_pruning=False) * w).sum().item()
                        flat[idx] = orig
                    fd = (lp - lm) / (2.0 * eps)
                    ana = gflat[idx].item()
                    fd_vals.append(fd)
                    ana_vals.append(ana)
                    ae = abs(fd - ana)
                    re = ae / max(abs(fd), abs(ana), 1.0)
                    worst_abs[tname] = max(worst_abs[tname], ae)
                    worst_rel[tname] = max(worst_rel[tname], re)
                fd_t = torch.tensor(fd_vals, dtype=torch.float32)
                ana_t = torch.tensor(ana_vals, dtype=torch.float32)
                torch.testing.assert_close(ana_t, fd_t, rtol=1e-2, atol=5e-3)
        print(
            f"  {name:<22} | max_abs: dQ={worst_abs['dQ']:.2e}, dK={worst_abs['dK']:.2e}, dV={worst_abs['dV']:.2e} "
            f"| max_rel: dQ={worst_rel['dQ']:.2e}, dK={worst_rel['dK']:.2e}, dV={worst_rel['dV']:.2e}"
        )


def verify_pruned_path(device: str):
    print("\n=== 3. Pruned Path Oracle & FP32 (TF32=OFF) P vs NP Exactness + Pruned-Fraction Stats (N=2048) ===")
    torch.manual_seed(42)
    B, Hq, Hkv, N, D = 1, 4, 2, 2048, 64
    pos = torch.linspace(0, 1, N, device=device, dtype=torch.float32)
    q32 = torch.randn(B, Hq, N, D, device=device, dtype=torch.float32) * 0.5
    q32[:, :, :, 0] = pos * 12.0
    base = torch.randn(B, Hkv, N // 64, 1, D, device=device, dtype=torch.float32) * 0.5
    k32 = (base + torch.randn(B, Hkv, N // 64, 64, D, device=device, dtype=torch.float32) * 0.1).reshape(B, Hkv, N, D).contiguous()
    k32[:, :, :, 0] = pos * 12.0
    v32 = torch.randn(B, Hkv, N, D, device=device, dtype=torch.float32)
    do32 = torch.randn_like(q32)

    qp, kp, vp = q32.clone().requires_grad_(True), k32.clone().requires_grad_(True), v32.clone().requires_grad_(True)
    qnp, knp, vnp = q32.clone().requires_grad_(True), k32.clone().requires_grad_(True), v32.clone().requires_grad_(True)
    op, st_p = certsplash_attn(qp, kp, vp, alpha=1.5, is_causal=True, niter=3, use_bound_pruning=True, return_stats=True)
    op.backward(do32)
    onp, st_np = certsplash_attn(qnp, knp, vnp, alpha=1.5, is_causal=True, niter=3, use_bound_pruning=False, return_stats=True)
    onp.backward(do32)

    pnp_f = (op - onp).abs().max().item()
    pnp_q = (qp.grad - qnp.grad).abs().max().item()
    pnp_k = (kp.grad - knp.grad).abs().max().item()
    pnp_v = (vp.grad - vnp.grad).abs().max().item()
    print(
        f"  Pruned stats: pass1_bound_pruned={st_p['pass1_pruned_frac']*100:.1f}% "
        f"({st_p['pass1_pruned_blocks']}/{st_p['pass1_total_blocks']}), "
        f"bmask_pruned={st_p['bmask_pruned_frac']*100:.1f}%"
    )
    print(f"  FP32 (TF32=OFF) P vs NP (tol 1e-5): fwd={pnp_f:.2e}, dQ={pnp_q:.2e}, dK={pnp_k:.2e}, dV={pnp_v:.2e}")
    assert st_np["pass1_pruned_frac"] == 0.0
    # At N=2048 causal (32 blocks, 16-block sub-chunks), architectural ceiling for Pass-1 pruning is 256/528 = 48.5%.
    # Measured: ~40.0% Pass-1 bound-pruned and ~71.1% bmask-pruned; thresholds keep >=5-10% safety margin.
    assert st_p["pass1_pruned_frac"] > 0.35, f"Expected heavy Pass-1 bound pruning, got {st_p['pass1_pruned_frac']:.3f}"
    assert st_p["bmask_pruned_frac"] > 0.60, f"Expected >60% bmask blocks pruned, got {st_p['bmask_pruned_frac']:.3f}"
    torch.testing.assert_close(op, onp, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(qp.grad, qnp.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(kp.grad, knp.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(vp.grad, vnp.grad, rtol=1e-4, atol=1e-5)

    q64, k64, v64 = q32.double().requires_grad_(True), k32.double().requires_grad_(True), v32.double().requires_grad_(True)
    ref = ref_attn_f64(q64, k64, v64, alpha=1.5, is_causal=True)
    ref.backward(do32.double())
    of = (op.double() - ref).abs().max().item()
    oq = (qp.grad.double() - q64.grad).abs().max().item()
    ok = (kp.grad.double() - k64.grad).abs().max().item()
    ov = (vp.grad.double() - v64.grad).abs().max().item()
    print(f"  FP32 Pruned vs FP64 Oracle:         fwd={of:.2e}, dQ={oq:.2e}, dK={ok:.2e}, dV={ov:.2e}")
    torch.testing.assert_close(op.double(), ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(qp.grad.double(), q64.grad, rtol=5e-4, atol=5e-4)
    torch.testing.assert_close(kp.grad.double(), k64.grad, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(vp.grad.double(), v64.grad, rtol=1e-4, atol=1e-4)


def verify_prefill_all_modes(device: str):
    print("\n=== 4. Prefill Fwd + Bwd All-Mode Suite (FP16 vs FP64 Oracle, Multi-Seed) ===")
    cases = [
        ("Causal a=1.5 GQA4 N=512", dict(B=2, Hq=8, Hkv=2, N=512, D=64, alpha=1.5, causal=True, varlen=None, alibi=False)),
        ("NonCausal a=1.5 GQA2 N=300", dict(B=2, Hq=4, Hkv=2, N=300, D=64, alpha=1.5, causal=False, varlen=None, alibi=False)),
        ("Causal a=2.0 (Sparsemax) N=512", dict(B=1, Hq=4, Hkv=4, N=512, D=64, alpha=2.0, causal=True, varlen=None, alibi=False)),
        ("Causal a=4/3 + ALiBi N=256", dict(B=1, Hq=4, Hkv=2, N=256, D=64, alpha=4.0 / 3.0, causal=True, varlen=None, alibi=True)),
        ("Varlen [197, 305] a=1.5", dict(B=2, Hq=4, Hkv=2, N=320, D=64, alpha=1.5, causal=True, varlen=[197, 305], alibi=False)),
    ]
    for name, cfg in cases:
        w_fe = w_dq = w_dk = w_dv = 0.0
        for seed in SEEDS:
            torch.manual_seed(seed)
            q = (torch.randn(cfg["B"], cfg["Hq"], cfg["N"], cfg["D"], device=device, dtype=torch.float16) * 1.2).requires_grad_(True)
            k = (torch.randn(cfg["B"], cfg["Hkv"], cfg["N"], cfg["D"], device=device, dtype=torch.float16) * 1.2).requires_grad_(True)
            v = torch.randn(cfg["B"], cfg["Hkv"], cfg["N"], cfg["D"], device=device, dtype=torch.float16).requires_grad_(True)
            do = torch.randn_like(q)
            vl = torch.tensor(cfg["varlen"], device=device, dtype=torch.int32) if cfg["varlen"] else None
            al = torch.tensor([0.5 ** (i + 1) for i in range(cfg["Hq"])], device=device, dtype=torch.float32) if cfg["alibi"] else None

            out = certsplash_attn(q, k, v, alpha=cfg["alpha"], is_causal=cfg["causal"], varlen=vl, alibi_slopes=al, niter=2)
            out.backward(do)

            q64 = q.detach().to(torch.float64).requires_grad_(True)
            k64 = k.detach().to(torch.float64).requires_grad_(True)
            v64 = v.detach().to(torch.float64).requires_grad_(True)
            ref = ref_attn_f64(q64, k64, v64, alpha=cfg["alpha"], is_causal=cfg["causal"], varlen=vl, alibi_slopes=al)
            ref.backward(do.to(torch.float64))

            if vl is not None:
                for b, L in enumerate(cfg["varlen"]):
                    out.data[b, :, L:, :] = 0.0
            fe = (out.detach().to(torch.float64) - ref.detach()).abs().max().item()
            dqe = (q.grad.to(torch.float64) - q64.grad).abs().max().item()
            dke = (k.grad.to(torch.float64) - k64.grad).abs().max().item()
            dve = (v.grad.to(torch.float64) - v64.grad).abs().max().item()
            w_fe, w_dq, w_dk, w_dv = max(w_fe, fe), max(w_dq, dqe), max(w_dk, dke), max(w_dv, dve)
            torch.testing.assert_close(out.detach().to(torch.float64), ref.detach(), rtol=5e-3, atol=5e-3)
            torch.testing.assert_close(q.grad.to(torch.float64), q64.grad, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(k.grad.to(torch.float64), k64.grad, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(v.grad.to(torch.float64), v64.grad, rtol=2e-2, atol=2e-2)
        print(f"  {name:<32} (3 seeds) | fwd={w_fe:.2e}  dq={w_dq:.2e}  dk={w_dk:.2e}  dv={w_dv:.2e}")


def verify_needle_decode(device: str):
    print("\n=== 5. Needle-in-a-Haystack Decode (Randomized Needle V, All-Head Assertions, Multi-Seed) ===")
    B, Hq, Hkv, S, D = 1, 32, 8, 16384, 128
    for seed in SEEDS:
        torch.manual_seed(seed)
        q_d = torch.randn(B, Hq, 1, D, device=device, dtype=torch.float16)
        q_d = q_d / q_d.norm(dim=-1, keepdim=True) * 4.0
        nP = S // 16
        base = torch.randn(B, Hkv, nP, 1, D, device=device, dtype=torch.float16) * 0.6
        k_pre = (base + torch.randn(B, Hkv, nP, 16, D, device=device, dtype=torch.float16) * 0.15).reshape(B, Hkv, S, D).contiguous()
        v_pre = torch.randn(B, Hkv, S, D, device=device, dtype=torch.float16) * 0.5

        q0 = q_d[0, 0, 0].float()
        q0_unit = q0 / q0.norm()
        # 32 high-spread decoy pages orthogonal to q0 (huge Box UB, zero actual logit)
        for p_dec in range(1, 33):
            raw = torch.randn(16, D, device=device, dtype=torch.float32) * 2.5
            raw = raw - (raw @ q0_unit)[:, None] * q0_unit[None, :]
            k_pre[0, 0, p_dec * 16 : (p_dec + 1) * 16] = raw.to(torch.float16)
        # Moderate needle in tight page 100 with DISTINCT per-token V values (sensitive to weights, not just support!)
        k_needle = (q0_unit * 22.0).to(torch.float16)
        k_pre[0, 0, 100 * 16 : 101 * 16] = k_needle.unsqueeze(0) + torch.randn(16, D, device=device, dtype=torch.float16) * 0.12
        v_pre[0, 0, 100 * 16 : 101 * 16] = 3.0 + torch.randn(16, D, device=device, dtype=torch.float16) * 1.5

        ref = ref_decode_f64(q_d, k_pre, v_pre, alpha=1.5)
        # Sanity check: uniform weighting over the needle page must differ materially from exact entmax
        unif_out = v_pre[0, 0, 100 * 16 : 101 * 16].double().mean(dim=0, keepdim=True)
        unif_err = (unif_out - ref[0, 0]).abs().max().item()
        assert unif_err > 0.05, f"Needle V must make head 0 sensitive to threshold weights (got unif_err={unif_err:.2e})"

        cache = CertPagedKVCache(page_size=16, max_seq_len=S + 64)
        cache.initialize(k_pre, v_pre)
        o_t = certsplash_decode(q_d, cache, alpha=1.5, mode="topk", topk_pages=16, append_cache=False)
        o_c, st_c = certsplash_decode(q_d, cache, alpha=1.5, mode="certified", topk_pages=16, append_cache=False, return_stats=True)
        o_e, st_e = certsplash_decode(q_d, cache, alpha=1.5, mode="exact", append_cache=False, return_stats=True)

        if seed == SEEDS[0]:
            for label, out in [("CertSplash-TopK (misses)", o_t), ("CertSplash-Certified", o_c), ("CertSplash-Exact (SplitK)", o_e)]:
                en = (out[0, 0].double() - ref[0, 0]).abs().max().item()
                eo = (out[0, 1:].double() - ref[0, 1:]).abs().max().item()
                print(f"  seed={seed} {label:<26} | Needle Head 0 Err={en:.2e} | Non-Needle Err={eo:.2e}")
            print(
                f"  seed={seed} Exact cand stats: mean={st_e['mean_cand_count']:.1f}, "
                f"max={st_e['max_cand_count']}, fallback_heads={st_e['fallback_heads']} | unif_needle_err={unif_err:.2e}"
            )

        assert (o_t[0, 0].double() - ref[0, 0]).abs().max().item() > 1.0, "Needle test must actually defeat Top-K!"
        assert st_c["certified_exact"]
        # Assert BOTH needle head 0 AND ALL non-needle heads 1..31 for certified and exact modes!
        torch.testing.assert_close(o_c.double(), ref, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(o_e.double(), ref, rtol=2e-3, atol=2e-3)
    print(f"  All {len(SEEDS)} seeds passed all-head needle & non-needle assertions!")


def verify_controlled_logit_decode(device: str):
    print("\n=== 6. Controlled-Logit Exact Decode Sweep & Tail-Retention Regression ===")
    B, H, D = 1, 4, 128

    # 6a. Direct tail-retention regression: 1 logit at 0, 3 at -1.5, rest at -20, alpha=1.5 (S=2048 -> Split-K Launch 2)
    torch.manual_seed(42)
    S_reg = 2048
    q_reg = torch.randn(B, H, 1, D, device=device, dtype=torch.float16)
    q_reg = q_reg / q_reg.norm(dim=-1, keepdim=True) * 4.0
    logits_reg = torch.full((B, H, S_reg), -20.0, device=device, dtype=torch.float32)
    top_pos, tail_pos = 17, [500, 1025, 1999]
    logits_reg[:, :, top_pos] = 0.0
    for tp in tail_pos:
        logits_reg[:, :, tp] = -1.5
    k_reg = build_controlled_keys(q_reg, logits_reg, noise_scale=0.15)
    v_reg = torch.zeros((B, H, S_reg, D), device=device, dtype=torch.float16)
    for tp in tail_pos:
        v_reg[:, :, tp, :] = 10.0  # Dropping the 3 tail tokens produces >1.1 error!

    ref_reg = ref_decode_f64(q_reg, k_reg, v_reg, alpha=1.5)
    # Check oracle weight on the 3 tail tokens is ~0.037 each
    s64_reg = torch.matmul(q_reg.double(), k_reg.double().transpose(-1, -2)) / math.sqrt(D)
    p64_reg = _EntmaxOracleF64.apply(s64_reg, 1.5)
    tail_w = p64_reg[0, 0, 0, tail_pos].mean().item()
    assert 0.035 < tail_w < 0.039, f"Expected tail weight ~0.037, got {tail_w:.5f}"

    cache_reg = CertPagedKVCache(page_size=16, max_seq_len=S_reg + 64)
    cache_reg.initialize(k_reg, v_reg)
    for use_lb in (False, True):
        o_reg, st_reg = certsplash_decode(
            q_reg, cache_reg, alpha=1.5, mode="exact", append_cache=False,
            return_stats=True, use_split_max_lb=use_lb,
        )
        reg_err = (o_reg.double() - ref_reg).abs().max().item()
        print(
            f"  Tail regression (0, -1.5x3, -20 rest; a=1.5, S={S_reg}, split_lb={use_lb}) | "
            f"tail_w={tail_w:.5f} | cand={st_reg['cand_counts'].tolist()} | max_err={reg_err:.2e}"
        )
        assert st_reg["max_cand_count"] == 4 and st_reg["cand_counts"].min().item() == 4
        torch.testing.assert_close(o_reg.double(), ref_reg, rtol=2e-3, atol=2e-3)

    # 6b. Eager split-max lower bound ablation:
    #   (i) On moderate heads (<= 1024 cands), eager LB tightens candidates up front to cut Pass-1 writes.
    #   (ii) On overflowing flat heads (> 1024 cands), eager LB rescues them to the register path in 1 scan.
    torch.manual_seed(321)
    S_ab = 16384
    q_ab = torch.randn(B, H, 1, D, device=device, dtype=torch.float16)
    q_ab = q_ab / q_ab.norm(dim=-1, keepdim=True) * 4.0
    logits_ab = torch.randn(B, H, S_ab, device=device, dtype=torch.float32) * 1.0
    k_ab = build_controlled_keys(q_ab, logits_ab, noise_scale=0.2)
    v_ab = torch.randn(B, H, S_ab, D, device=device, dtype=torch.float16) * 0.5
    cache_ab = CertPagedKVCache(page_size=16, max_seq_len=S_ab + 64)
    cache_ab.initialize(k_ab, v_ab)
    ref_ab = ref_decode_f64(q_ab, k_ab, v_ab, alpha=1.5)
    o_nolb, st_nolb = certsplash_decode(
        q_ab, cache_ab, alpha=1.5, mode="exact", append_cache=False, return_stats=True, use_split_max_lb=False
    )
    o_lb, st_lb = certsplash_decode(
        q_ab, cache_ab, alpha=1.5, mode="exact", append_cache=False, return_stats=True, use_split_max_lb=True
    )
    torch.testing.assert_close(o_nolb.double(), ref_ab, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(o_lb.double(), ref_ab, rtol=2e-3, atol=2e-3)
    assert st_lb["max_cand_count"] < st_nolb["max_cand_count"], (
        f"Expected eager split-max LB to tighten candidates: {st_lb['max_cand_count']} vs {st_nolb['max_cand_count']}"
    )
    print(
        f"  Eager LB moderate ablation (S={S_ab}, sigma=1.0, a=1.5) | "
        f"no_lb={st_nolb['max_cand_count']} -> eager_lb={st_lb['max_cand_count']} "
        f"(err={(o_lb.double()-ref_ab).abs().max().item():.1e})"
    )

    logits_fb = torch.randn(B, H, S_ab, device=device, dtype=torch.float32) * 0.3
    k_fb = build_controlled_keys(q_ab, logits_fb, noise_scale=0.2)
    cache_fb = CertPagedKVCache(page_size=16, max_seq_len=S_ab + 64)
    cache_fb.initialize(k_fb, v_ab)
    ref_fb = ref_decode_f64(q_ab, k_fb, v_ab, alpha=2.0)
    o_fb_nolb, st_fb_nolb = certsplash_decode(
        q_ab, cache_fb, alpha=2.0, mode="exact", append_cache=False, return_stats=True, use_split_max_lb=False
    )
    o_fb_lb, st_fb_lb = certsplash_decode(
        q_ab, cache_fb, alpha=2.0, mode="exact", append_cache=False, return_stats=True, use_split_max_lb=True
    )
    torch.testing.assert_close(o_fb_nolb.double(), ref_fb, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(o_fb_lb.double(), ref_fb, rtol=2e-3, atol=2e-3)
    assert st_fb_nolb["fallback_heads"] > 0 and st_fb_lb["fallback_heads"] == 0 and st_fb_lb["max_cand_count"] < st_fb_nolb["max_cand_count"], (
        f"Expected eager LB to rescue overflowing heads: {st_fb_lb['max_cand_count']} vs {st_fb_nolb['max_cand_count']}"
    )
    print(
        f"  Eager LB overflow ablation (S={S_ab}, sigma=0.3, a=2.0) | "
        f"no_lb: max_c={st_fb_nolb['max_cand_count']} fb={st_fb_nolb['fallback_heads']} err={(o_fb_nolb.double()-ref_fb).abs().max().item():.1e} -> "
        f"eager_lb: max_c={st_fb_lb['max_cand_count']} fb={st_fb_lb['fallback_heads']} err={(o_fb_lb.double()-ref_fb).abs().max().item():.1e}"
    )

    # 6c. Controlled-logit sweep: alpha x sigma x S (Hq == Hkv == 4)
    alphas = [1.1, 1.25, 4.0 / 3.0, 1.5, 1.75, 2.0]
    sigmas = [0.3, 1.0, 3.0]
    seq_lens = [2048, 16384, 65536]
    for S in seq_lens:
        for sigma in sigmas:
            torch.manual_seed(100 + S + int(sigma * 10))
            q_sw = torch.randn(B, H, 1, D, device=device, dtype=torch.float16)
            q_sw = q_sw / q_sw.norm(dim=-1, keepdim=True) * 4.0
            target_logits = torch.randn(B, H, S, device=device, dtype=torch.float32) * sigma
            k_sw = build_controlled_keys(q_sw, target_logits, noise_scale=0.2)
            v_sw = torch.randn(B, H, S, D, device=device, dtype=torch.float16) * 0.5

            cache_sw = CertPagedKVCache(page_size=16, max_seq_len=S + 64)
            cache_sw.initialize(k_sw, v_sw)
            row_parts = []
            for alpha in alphas:
                ref_sw = ref_decode_f64(q_sw, k_sw, v_sw, alpha=alpha)
                out_sw, st_sw = certsplash_decode(
                    q_sw, cache_sw, alpha=alpha, mode="exact", append_cache=False, return_stats=True
                )
                err = (out_sw.double() - ref_sw).abs().max().item()
                torch.testing.assert_close(out_sw.double(), ref_sw, rtol=2e-3, atol=2e-3)
                row_parts.append(f"a={alpha:.2f}:err={err:.1e}(c={st_sw['max_cand_count']})")
            print(f"  S={S:<5d} sigma={sigma:<3.1f} | " + "  ".join(row_parts))

    # 6d. Flat-logit stress test (sigma in {0.03, 0.1}, alpha in {1.75, 1.9, 2.0}, S up to 65536)
    print("  -- Flat-logit stress test (sigma in {0.03, 0.1}, alpha in {1.75, 1.9, 2.0}) --")
    flat_alphas = [1.75, 1.9, 2.0]
    flat_sigmas = [0.03, 0.1]
    for S in seq_lens:
        for sigma in flat_sigmas:
            torch.manual_seed(700 + S + int(sigma * 1000))
            q_fl = torch.randn(B, H, 1, D, device=device, dtype=torch.float16)
            q_fl = q_fl / q_fl.norm(dim=-1, keepdim=True) * 4.0
            target_logits = torch.randn(B, H, S, device=device, dtype=torch.float32) * sigma
            k_fl = build_controlled_keys(q_fl, target_logits, noise_scale=0.1)
            v_fl = torch.randn(B, H, S, D, device=device, dtype=torch.float16) * 0.5
            cache_fl = CertPagedKVCache(page_size=16, max_seq_len=S + 64)
            cache_fl.initialize(k_fl, v_fl)
            row_parts = []
            for alpha in flat_alphas:
                ref_fl = ref_decode_f64(q_fl, k_fl, v_fl, alpha=alpha)
                out_fl, st_fl = certsplash_decode(
                    q_fl, cache_fl, alpha=alpha, mode="exact", append_cache=False, return_stats=True
                )
                err = (out_fl.double() - ref_fl).abs().max().item()
                torch.testing.assert_close(out_fl.double(), ref_fl, rtol=2e-3, atol=2e-3)
                row_parts.append(f"a={alpha:.2f}:err={err:.1e}(c={st_fl['max_cand_count']})")
            print(f"  FLAT S={S:<5d} sigma={sigma:<4.2f} | " + "  ".join(row_parts))


def verify_select_decode_pages_cpu():
    """Plain-torch CPU unit test verifying `select_decode_pages` never duplicates pages."""
    torch.manual_seed(0)
    lens_list = [2053, 37, 1031, 16, 1, 0, 256, 257]
    page_size = 16
    topk_pages = 16
    H = 8
    B = len(lens_list)
    seq_lens = torch.tensor(lens_list, dtype=torch.int32)
    live_pages = (max(lens_list) + page_size - 1) // page_size

    # Construct page_ub exactly as _gqa_page_score_kernel does: finite on [0, min(tail, n_full)), -inf elsewhere
    page_ub = torch.full((B, H, live_pages), -float("inf"), dtype=torch.float32)
    for b, L in enumerate(lens_list):
        if L <= 0:
            continue
        tail = (L - 1) // page_size
        n_full = L // page_size
        n_scorable = min(tail, n_full)
        if n_scorable > 0:
            page_ub[b, :, :n_scorable] = torch.randn(H, n_scorable)

    # Sanity check: naive unmasked torch.topk selects invalid/out-of-range/tail pages (>= tail_page=2) on seq_len=37!
    _, naive_idx = torch.topk(page_ub, k=topk_pages - 1, dim=-1, largest=True, sorted=True)
    assert any(p >= 2 for p in naive_idx[1, 0].tolist()), "Expected naive topk to pick invalid pages (>= tail_page=2) on seq_len=37"

    # Test both allocating and out-buffer paths on CPU
    vals, idx = select_decode_pages(page_ub, seq_lens, page_size, topk_pages)
    out_vals = torch.empty_like(vals)
    out_idx = torch.empty_like(idx)
    select_decode_pages(page_ub, seq_lens, page_size, topk_pages, out_vals=out_vals, out_idx=out_idx)
    assert torch.equal(vals, out_vals) and torch.equal(idx, out_idx)

    for b, L in enumerate(lens_list):
        tail = (L - 1) // page_size if L > 0 else -1
        for h in range(H):
            sel = idx[b, h].tolist()
            non_neg = [p for p in sel if p >= 0]
            # 1. No duplicates among historical pages
            assert len(non_neg) == len(set(non_neg)), f"Duplicate historical pages for b={b}, h={h}: {sel}"
            if L == 0:
                assert len(non_neg) == 0, f"Expected no selected pages for seq_len=0, got {sel}"
            else:
                # 2. Never includes tail_page or out-of-range page (so appending tail_page cannot duplicate!)
                assert tail not in non_neg, f"tail_page={tail} duplicated in historical selection: {sel}"
                assert all(0 <= p < tail for p in non_neg), f"Out-of-range page in {sel} for tail={tail}"
                # 3. For short sequences (tail <= topk_pages - 1), every historical page must be kept
                if tail <= topk_pages - 1:
                    assert set(non_neg) == set(range(tail)), f"Missing historical pages: got {non_neg}, expected 0..{tail-1}"
    print(f"  CPU select_decode_pages unit test (B={B}, lens={lens_list}) | PASSED (0 duplicates, naive topk repro confirmed)")


def verify_decode_edge_cases(device: str):
    print("\n=== 7. Decode Edge Cases (CPU Page-Select Test, B>1, S%16!=0, Masked, Tied, Append, CUDA Graph) ===")
    verify_select_decode_pages_cpu()
    D = 128

    # 7a. B > 1 with heterogeneous seq_lens & S % 16 != 0 (tests tail-duplication guard for short items!)
    torch.manual_seed(42)
    B, Hq, Hkv = 3, 16, 4
    lens = [2053, 37, 1031]
    S_max = max(lens)
    q = torch.randn(B, Hq, 1, D, device=device, dtype=torch.float16) * 1.5
    k = torch.randn(B, Hkv, S_max, D, device=device, dtype=torch.float16) * 1.2
    v = torch.randn(B, Hkv, S_max, D, device=device, dtype=torch.float16) * 0.5
    cache = CertPagedKVCache(page_size=16, max_seq_len=S_max + 64)
    cache.initialize(k, v, seq_lens=lens)
    ref = ref_decode_f64(q, k, v, alpha=1.5, seq_lens=lens)

    o_e = certsplash_decode(q, cache, alpha=1.5, mode="exact", append_cache=False)
    o_c, st_c = certsplash_decode(q, cache, alpha=1.5, mode="certified", topk_pages=16, append_cache=False, return_stats=True)
    o_t = certsplash_decode(q, cache, alpha=1.5, mode="topk", topk_pages=16, append_cache=False)
    torch.testing.assert_close(o_e.double(), ref, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(o_c.double(), ref, rtol=2e-3, atol=2e-3)
    assert st_c["certified_exact"]
    # Batch item 1 has seq_len=37 (3 pages < topk_pages=16), so topk must also be exact with zero tail double-counting!
    torch.testing.assert_close(o_t[1].double(), ref[1], rtol=2e-3, atol=2e-3)
    print(
        f"  B=3 het seq_lens={lens} | exact_err={(o_e.double()-ref).abs().max().item():.2e} | "
        f"cert_err={(o_c.double()-ref).abs().max().item():.2e} | topk_short_err={(o_t[1].double()-ref[1]).abs().max().item():.2e}"
    )

    # 7b. Short non-multiple S % 16 != 0 (live_pages <= 32 fast register exact path)
    lens_s = [37, 211]
    q_s = torch.randn(2, 8, 1, D, device=device, dtype=torch.float16) * 1.5
    k_s = torch.randn(2, 2, max(lens_s), D, device=device, dtype=torch.float16) * 1.2
    v_s = torch.randn(2, 2, max(lens_s), D, device=device, dtype=torch.float16) * 0.5
    cache_s = CertPagedKVCache(page_size=16, max_seq_len=512)
    cache_s.initialize(k_s, v_s, seq_lens=lens_s)
    ref_s = ref_decode_f64(q_s, k_s, v_s, alpha=1.5, seq_lens=lens_s)
    o_s = certsplash_decode(q_s, cache_s, alpha=1.5, mode="exact", append_cache=False)
    torch.testing.assert_close(o_s.double(), ref_s, rtol=2e-3, atol=2e-3)
    print(f"  Short S%16!=0 {lens_s} (fast reg path) | max_err={(o_s.double()-ref_s).abs().max().item():.2e}")

    # 7c. Fully masked row (seq_len=0) in mixed batch (Split-K + topk/certified) and single empty batch
    lens_m = [2048, 0]
    q_m = torch.randn(2, 8, 1, D, device=device, dtype=torch.float16) * 1.5
    k_m = torch.randn(2, 2, 2048, D, device=device, dtype=torch.float16) * 1.2
    v_m = torch.randn(2, 2, 2048, D, device=device, dtype=torch.float16) * 0.5
    cache_m = CertPagedKVCache(page_size=16, max_seq_len=2112)
    cache_m.initialize(k_m, v_m, seq_lens=lens_m)
    ref_m = ref_decode_f64(q_m, k_m, v_m, alpha=1.5, seq_lens=lens_m)
    for mode in ("exact", "certified", "topk"):
        om = certsplash_decode(q_m, cache_m, alpha=1.5, mode=mode, topk_pages=16, append_cache=False)
        assert torch.isfinite(om).all(), f"Non-finite output for fully masked row in mode={mode}"
        assert (om[1] == 0).all(), f"Expected exact zero output for seq_len=0 row in mode={mode}"
        if mode in ("exact", "certified"):
            torch.testing.assert_close(om[0].double(), ref_m[0], rtol=2e-3, atol=2e-3)

    cache_m0 = CertPagedKVCache(page_size=16, max_seq_len=64)
    cache_m0.initialize(k_m[:1, :, :16], v_m[:1, :, :16], seq_lens=[0])
    om0 = certsplash_decode(q_m[:1], cache_m0, alpha=1.5, mode="exact", append_cache=False)
    assert torch.isfinite(om0).all() and (om0 == 0).all()
    print("  Fully masked rows (seq_len=0 in mixed & empty batches) | PASSED (exact 0, finite)")

    # 7d. Tied maxima across alpha in {1.25, 1.5, 2.0}
    torch.manual_seed(7)
    S_tie = 2048
    q_tie = torch.randn(1, 4, 1, D, device=device, dtype=torch.float16)
    q_tie = q_tie / q_tie.norm(dim=-1, keepdim=True) * 4.0
    logits_tie = torch.full((1, 4, S_tie), -20.0, device=device, dtype=torch.float32)
    tie_pos = [3, 19, 100, 511, 512, 1024, 1500, 2047]
    logits_tie[:, :, tie_pos] = 5.0
    k_tie = build_controlled_keys(q_tie, logits_tie, noise_scale=0.0)
    v_tie = torch.randn(1, 4, S_tie, D, device=device, dtype=torch.float16) * 2.0
    cache_tie = CertPagedKVCache(page_size=16, max_seq_len=S_tie + 64)
    cache_tie.initialize(k_tie, v_tie)
    expected_mean = v_tie[:, :, tie_pos, :].double().mean(dim=2, keepdim=True)
    tie_errs = []
    for alpha in (1.25, 1.5, 2.0):
        ref_tie = ref_decode_f64(q_tie, k_tie, v_tie, alpha=alpha)
        o_tie = certsplash_decode(q_tie, cache_tie, alpha=alpha, mode="exact", append_cache=False)
        torch.testing.assert_close(o_tie.double(), ref_tie, rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(o_tie.double(), expected_mean, rtol=2e-3, atol=2e-3)
        tie_errs.append(f"a={alpha}:{(o_tie.double()-expected_mean).abs().max().item():.1e}")
    print("  Tied maxima (8-way tie, S=2048) | " + "  ".join(tie_errs))

    # 7e. append_cache=True crossing a page boundary (2047 -> 2048 -> ... -> 2052)
    torch.manual_seed(99)
    B_ap, Hq_ap, Hkv_ap, S_init = 2, 8, 2, 2047
    k_init = torch.randn(B_ap, Hkv_ap, S_init, D, device=device, dtype=torch.float16) * 1.2
    v_init = torch.randn(B_ap, Hkv_ap, S_init, D, device=device, dtype=torch.float16) * 0.5
    cache_ap = CertPagedKVCache(page_size=16, max_seq_len=S_init + 64)
    cache_ap.initialize(k_init, v_init)
    max_ap_err = 0.0
    for step in range(5):
        q_step = torch.randn(B_ap, Hq_ap, 1, D, device=device, dtype=torch.float16) * 1.5
        k_new = torch.randn(B_ap, Hkv_ap, 1, D, device=device, dtype=torch.float16) * 1.2
        v_new = torch.randn(B_ap, Hkv_ap, 1, D, device=device, dtype=torch.float16) * 0.5
        o_step = certsplash_decode(q_step, cache_ap, k_new, v_new, alpha=1.5, mode="exact", append_cache=True)
        kd, vd = cache_ap.dense()
        ref_step = ref_decode_f64(q_step, kd, vd, alpha=1.5)
        max_ap_err = max(max_ap_err, (o_step.double() - ref_step).abs().max().item())
        torch.testing.assert_close(o_step.double(), ref_step, rtol=2e-3, atol=2e-3)
    # Also verify certified mode uses freshly refreshed page metadata after crossing the page boundary
    q_post = torch.randn(B_ap, Hq_ap, 1, D, device=device, dtype=torch.float16) * 1.5
    o_post_c, st_post_c = certsplash_decode(
        q_post, cache_ap, alpha=1.5, mode="certified", topk_pages=16, append_cache=False, return_stats=True
    )
    kd, vd = cache_ap.dense()
    ref_post = ref_decode_f64(q_post, kd, vd, alpha=1.5)
    assert st_post_c["certified_exact"]
    torch.testing.assert_close(o_post_c.double(), ref_post, rtol=2e-3, atol=2e-3)
    print(
        f"  append_cache=True (2047->2052, page boundary) | exact_err={max_ap_err:.2e} | "
        f"post_cert_err={(o_post_c.double()-ref_post).abs().max().item():.2e}"
    )

    # 7f. CUDA-Graph capture & replay vs eager:
    #     (i) append_cache=False across exact, topk, certified + short-context fast path (live_pages <= 32)
    #     (ii) append_cache=True across 36 heterogeneous steps crossing multiple page boundaries + sync_host()
    #     (iii) capture-mode overflow guard (drops writes safely, clamps seq_lens, flags overflow_flag)
    torch.manual_seed(123)
    B_g, Hq_g, Hkv_g, S_g = 1, 16, 4, 2048
    k_g = torch.randn(B_g, Hkv_g, S_g, D, device=device, dtype=torch.float16) * 1.2
    v_g = torch.randn(B_g, Hkv_g, S_g, D, device=device, dtype=torch.float16) * 0.5
    cache_g = CertPagedKVCache(page_size=16, max_seq_len=S_g + 64)
    cache_g.initialize(k_g, v_g)
    q_buf = torch.randn(B_g, Hq_g, 1, D, device=device, dtype=torch.float16) * 1.5
    q_replay = torch.randn(B_g, Hq_g, 1, D, device=device, dtype=torch.float16) * 1.5
    out_graph = torch.empty_like(q_buf)

    g_errs = []
    for mode in ("exact", "topk", "certified"):
        for _ in range(3):
            certsplash_decode(q_buf, cache_g, out=out_graph, alpha=1.5, mode=mode, topk_pages=16, append_cache=False)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            certsplash_decode(q_buf, cache_g, out=out_graph, alpha=1.5, mode=mode, topk_pages=16, append_cache=False)
        torch.cuda.synchronize()

        q_buf.copy_(q_replay)
        g.replay()
        torch.cuda.synchronize()
        out_eager = certsplash_decode(q_replay, cache_g, alpha=1.5, mode=mode, topk_pages=16, append_cache=False)
        torch.testing.assert_close(out_graph, out_eager, rtol=1e-4, atol=1e-4)
        g_errs.append(f"{mode}:{(out_graph - out_eager).abs().max().item():.1e}")

    # Short-context fast path (live_pages <= 32, S=211) under CUDA-Graph (append_cache=False)
    cache_gs = CertPagedKVCache(page_size=16, max_seq_len=256)
    cache_gs.initialize(k_g[:, :, :211], v_g[:, :, :211])
    for _ in range(3):
        certsplash_decode(q_buf, cache_gs, out=out_graph, alpha=1.5, mode="exact", append_cache=False)
    torch.cuda.synchronize()
    g_short = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_short):
        certsplash_decode(q_buf, cache_gs, out=out_graph, alpha=1.5, mode="exact", append_cache=False)
    torch.cuda.synchronize()
    q_buf.copy_(q_replay)
    g_short.replay()
    torch.cuda.synchronize()
    out_eager_s = certsplash_decode(q_replay, cache_gs, alpha=1.5, mode="exact", append_cache=False)
    torch.testing.assert_close(out_graph, out_eager_s, rtol=1e-4, atol=1e-4)
    g_errs.append(f"short_exact:{(out_graph - out_eager_s).abs().max().item():.1e}")
    print("  CUDA-Graph replay vs eager (append=False) | " + "  ".join(g_errs))

    # (ii) Heterogeneous B=3 multi-step CUDA-Graph replay with append_cache=True across 36 steps (3 page boundaries!)
    torch.manual_seed(456)
    B_ga, Hq_ga, Hkv_ga = 3, 12, 4
    init_lens = [2045, 1020, 2047]  # Cross page boundaries at steps 3, 4, 1 (and +16, +32)
    n_steps = 36
    S_ga_max = max(init_lens)
    k_ga_init = torch.randn(B_ga, Hkv_ga, S_ga_max, D, device=device, dtype=torch.float16) * 1.2
    v_ga_init = torch.randn(B_ga, Hkv_ga, S_ga_max, D, device=device, dtype=torch.float16) * 0.5
    cache_ga = CertPagedKVCache(page_size=16, max_seq_len=S_ga_max + n_steps + 32)
    cache_ga.initialize(k_ga_init, v_ga_init, seq_lens=init_lens)
    q_ga = torch.randn(B_ga, Hq_ga, 1, D, device=device, dtype=torch.float16) * 1.5
    k_ga_buf = torch.randn(B_ga, Hkv_ga, 1, D, device=device, dtype=torch.float16) * 1.2
    v_ga_buf = torch.randn(B_ga, Hkv_ga, 1, D, device=device, dtype=torch.float16) * 0.5
    out_ga = torch.empty_like(q_ga)

    cache_warm = CertPagedKVCache(page_size=16, max_seq_len=S_ga_max + n_steps + 32)
    cache_warm.initialize(k_ga_init, v_ga_init, seq_lens=init_lens)
    certsplash_decode(q_ga, cache_warm, k_ga_buf, v_ga_buf, out=out_ga, alpha=1.5, mode="exact", append_cache=True)
    certsplash_decode(q_ga, cache_ga, out=out_ga, alpha=1.5, mode="exact", append_cache=False)
    torch.cuda.synchronize()

    g_ap = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ap):
        certsplash_decode(q_ga, cache_ga, k_ga_buf, v_ga_buf, out=out_ga, alpha=1.5, mode="exact", append_cache=True)
    torch.cuda.synchronize()

    # Maintain exact per-batch dense reference history
    k_ref_buf = torch.zeros((B_ga, Hkv_ga, S_ga_max + n_steps, D), device=device, dtype=torch.float16)
    v_ref_buf = torch.zeros((B_ga, Hkv_ga, S_ga_max + n_steps, D), device=device, dtype=torch.float16)
    cur_lens = list(init_lens)
    for b, L in enumerate(init_lens):
        k_ref_buf[b, :, :L] = k_ga_init[b, :, :L]
        v_ref_buf[b, :, :L] = v_ga_init[b, :, :L]

    max_ga_err = 0.0
    for _ in range(n_steps):
        q_step = torch.randn_like(q_ga) * 1.5
        k_step = torch.randn_like(k_ga_buf) * 1.2
        v_step = torch.randn_like(v_ga_buf) * 0.5
        q_ga.copy_(q_step)
        k_ga_buf.copy_(k_step)
        v_ga_buf.copy_(v_step)
        g_ap.replay()
        torch.cuda.synchronize()
        for b in range(B_ga):
            k_ref_buf[b, :, cur_lens[b]] = k_step[b, :, 0]
            v_ref_buf[b, :, cur_lens[b]] = v_step[b, :, 0]
            cur_lens[b] += 1
        ref_ga = ref_decode_f64(q_step, k_ref_buf, v_ref_buf, alpha=1.5, seq_lens=cur_lens)
        max_ga_err = max(max_ga_err, (out_ga.double() - ref_ga).abs().max().item())
        torch.testing.assert_close(out_ga.double(), ref_ga, rtol=2e-3, atol=2e-3)

    # Host mirror must sync cleanly via sync_host() and post-replay certified mode must be exact
    synced_lens = cache_ga.sync_host()
    assert synced_lens == tuple(cur_lens), f"Expected synced_lens={tuple(cur_lens)}, got {synced_lens}"
    assert not cache_ga.overflowed
    q_post_g = torch.randn_like(q_ga) * 1.5
    o_post_gc, st_post_gc = certsplash_decode(
        q_post_g, cache_ga, alpha=1.5, mode="certified", topk_pages=16, append_cache=False, return_stats=True
    )
    ref_post_g = ref_decode_f64(q_post_g, k_ref_buf, v_ref_buf, alpha=1.5, seq_lens=cur_lens)
    assert st_post_gc["certified_exact"]
    torch.testing.assert_close(o_post_gc.double(), ref_post_g, rtol=2e-3, atol=2e-3)
    print(
        f"  CUDA-Graph het B=3 append=True ({n_steps} steps, 3 page crossings) | "
        f"exact_err={max_ga_err:.2e} | post_cert_err={(o_post_gc.double()-ref_post_g).abs().max().item():.2e}"
    )

    # (iii) Capture-mode capacity overflow guard: drops writes safely, clamps seq_lens, flags overflow
    cap_tok = 2064  # 129 pages * 16
    ov_lens = [2062, 2060]
    k_ov = torch.randn(2, 2, max(ov_lens), D, device=device, dtype=torch.float16)
    v_ov = torch.randn(2, 2, max(ov_lens), D, device=device, dtype=torch.float16)
    cache_ov = CertPagedKVCache(page_size=16, max_seq_len=cap_tok)
    cache_ov.initialize(k_ov, v_ov, seq_lens=ov_lens)
    assert cache_ov.capacity_tokens == cap_tok
    q_ov = torch.randn(2, 8, 1, D, device=device, dtype=torch.float16)
    kn_ov = torch.randn(2, 2, 1, D, device=device, dtype=torch.float16)
    vn_ov = torch.randn(2, 2, 1, D, device=device, dtype=torch.float16)
    out_ov = torch.empty_like(q_ov)
    certsplash_decode(q_ov, cache_ov, out=out_ov, alpha=1.5, mode="exact", append_cache=False)
    torch.cuda.synchronize()
    g_ov = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_ov):
        certsplash_decode(q_ov, cache_ov, kn_ov, vn_ov, out=out_ov, alpha=1.5, mode="exact", append_cache=True)
    torch.cuda.synchronize()
    for _ in range(5):
        g_ov.replay()
    torch.cuda.synchronize()
    assert cache_ov.overflowed, "Expected overflow_flag to be set after exceeding capacity_tokens"
    assert cache_ov.seq_lens.tolist() == [cap_tok, cap_tok], f"Expected clamped seq_lens, got {cache_ov.seq_lens.tolist()}"
    raised = False
    try:
        cache_ov.sync_host(check_overflow=True)
    except RuntimeError:
        raised = True
    assert raised, "Expected sync_host(check_overflow=True) to raise RuntimeError on overflow"
    assert cache_ov.sync_host(check_overflow=False) == (cap_tok, cap_tok)
    print(f"  CUDA-Graph overflow guard (cap={cap_tok}, 5 replays) | PASSED (clamped, flagged, sync_host raises)")


def verify_all():
    device = "cuda"
    verify_1d_entmax(device)

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        verify_gradcheck(device)
        verify_pruned_path(device)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

    verify_prefill_all_modes(device)
    verify_needle_decode(device)
    verify_controlled_logit_decode(device)
    verify_decode_edge_cases(device)
    print("\nALL STRICT VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    verify_all()
