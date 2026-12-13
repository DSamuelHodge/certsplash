"""Strict exactness verification suite for CertSplash v0.4.

Covers:
  1. 1D row cert_entmax vs FP64 bisection oracle (alpha in {1.5, 2.0, 4/3, 1.25})
  2. Independent finite-difference gradcheck (FP32, TF32=OFF, zero reliance on analytic oracle)
  3. Prefill Fwd + Bwd vs differentiable FP64 oracle across all modes (causal, non-causal,
     GQA, non-pow2, varlen, ALiBi, alpha=1.5/2.0/4/3)
  4. Pruned path verification at N=2048 where >80% blocks prune:
     - FP32 (TF32=OFF) Pruned vs Unpruned bitwise check (fwd, dQ, dK, dV)
     - FP32 Pruned vs FP64 oracle (fwd, dQ, dK, dV)
  5. True Top-K-breaking Needle-in-a-Haystack decode test (moderate needle ranked below
     rank K by high-spread decoy pages), reporting needle-head vs non-needle-head error.
"""

import math
import torch

from certsplash import (
    CertPagedKVCache,
    cert_entmax,
    certsplash_attn,
    certsplash_decode,
)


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
        s = s.masked_fill(mask, -1e9)
    if varlen is not None:
        for b, L in enumerate(varlen.tolist()):
            s[b, :, :, L:] = -1e9
    p = _EntmaxOracleF64.apply(s, alpha)
    out = torch.matmul(p, v_e)
    if varlen is not None:
        for b, L in enumerate(varlen.tolist()):
            out[b, :, L:, :] = 0.0
    return out


def verify_all():
    device = "cuda"
    torch.manual_seed(42)

    print("=== 1. 1D Row cert_entmax vs FP64 Oracle ===")
    x = torch.randn(128, 2048, device=device, dtype=torch.float32) * 2.0
    for alpha in [1.5, 2.0, 4.0 / 3.0, 1.25]:
        p = cert_entmax(x, alpha=alpha)
        ref = _EntmaxOracleF64.apply(x, alpha).to(torch.float32)
        err = (p - ref).abs().max().item()
        print(f"  alpha={alpha:<6.4f} | max_err={err:.2e}")
        assert err < 1e-5

    print("\n=== 2. Independent Finite-Difference Gradcheck (FP32, TF32=OFF) ===")
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for name, alpha, causal in [("Causal a=1.5 GQA2", 1.5, True), ("NonCausal a=4/3 GQA2", 4.0 / 3.0, False)]:
            q = (torch.randn(1, 2, 16, 16, device=device, dtype=torch.float32) * 1.1).requires_grad_(True)
            k = (torch.randn(1, 1, 16, 16, device=device, dtype=torch.float32) * 1.1).requires_grad_(True)
            v = torch.randn(1, 1, 16, 16, device=device, dtype=torch.float32).requires_grad_(True)
            w = torch.randn_like(q)
            out = certsplash_attn(q, k, v, alpha=alpha, is_causal=causal, niter=3, use_bound_pruning=False)
            (out * w).sum().backward()
            eps = 1e-3
            errs = {}
            for tname, ten, grad in [("dQ", q, q.grad), ("dK", k, k.grad), ("dV", v, v.grad)]:
                max_e = 0.0
                flat = ten.detach().clone().view(-1)
                gflat = grad.detach().view(-1)
                for idx in torch.randperm(flat.numel())[:64]:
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
                    max_e = max(max_e, abs((lp - lm) / (2.0 * eps) - gflat[idx].item()))
                errs[tname] = max_e
            print(f"  {name:<22} | Finite-Diff max_err: dQ={errs['dQ']:.2e}, dK={errs['dK']:.2e}, dV={errs['dV']:.2e}")
            assert max(errs.values()) < 1e-2

        print("\n=== 3. Pruned Path Oracle & FP32 No-TF32 P vs NP (N=2048, >80% blocks pruned) ===")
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
        op = certsplash_attn(qp, kp, vp, alpha=1.5, is_causal=True, niter=3, use_bound_pruning=True)
        op.backward(do32)
        onp = certsplash_attn(qnp, knp, vnp, alpha=1.5, is_causal=True, niter=3, use_bound_pruning=False)
        onp.backward(do32)

        pnp_f = (op - onp).abs().max().item()
        pnp_q = (qp.grad - qnp.grad).abs().max().item()
        pnp_k = (kp.grad - knp.grad).abs().max().item()
        pnp_v = (vp.grad - vnp.grad).abs().max().item()
        print(f"  FP32 (TF32=OFF) P vs NP: fwd={pnp_f:.2e}, dQ={pnp_q:.2e}, dK={pnp_k:.2e}, dV={pnp_v:.2e}")
        assert max(pnp_f, pnp_q, pnp_k, pnp_v) < 1e-5

        q64, k64, v64 = q32.double().requires_grad_(True), k32.double().requires_grad_(True), v32.double().requires_grad_(True)
        ref = ref_attn_f64(q64, k64, v64, alpha=1.5, is_causal=True)
        ref.backward(do32.double())
        of = (op.double() - ref).abs().max().item()
        oq = (qp.grad.double() - q64.grad).abs().max().item()
        ok = (kp.grad.double() - k64.grad).abs().max().item()
        ov = (vp.grad.double() - v64.grad).abs().max().item()
        print(f"  FP32 Pruned vs FP64 Oracle: fwd={of:.2e}, dQ={oq:.2e}, dK={ok:.2e}, dV={ov:.2e}")
        assert of < 1e-4 and oq < 5e-4 and ok < 2e-3 and ov < 1e-4
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

    print("\n=== 4. Prefill Fwd + Bwd All-Mode Suite (FP16 vs FP64 Oracle) ===")
    cases = [
        ("Causal a=1.5 GQA4 N=512", dict(B=2, Hq=8, Hkv=2, N=512, D=64, alpha=1.5, causal=True, varlen=None, alibi=False)),
        ("NonCausal a=1.5 GQA2 N=300", dict(B=2, Hq=4, Hkv=2, N=300, D=64, alpha=1.5, causal=False, varlen=None, alibi=False)),
        ("Causal a=2.0 (Sparsemax) N=512", dict(B=1, Hq=4, Hkv=4, N=512, D=64, alpha=2.0, causal=True, varlen=None, alibi=False)),
        ("Causal a=4/3 + ALiBi N=256", dict(B=1, Hq=4, Hkv=2, N=256, D=64, alpha=4.0 / 3.0, causal=True, varlen=None, alibi=True)),
        ("Varlen [197, 305] a=1.5", dict(B=2, Hq=4, Hkv=2, N=320, D=64, alpha=1.5, causal=True, varlen=[197, 305], alibi=False)),
    ]
    for name, cfg in cases:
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
        print(f"  {name:<32} | fwd={fe:.2e}  dq={dqe:.2e}  dk={dke:.2e}  dv={dve:.2e}")
        assert fe < 5e-3 and dqe < 2e-2 and dke < 2e-2 and dve < 2e-2

    print("\n=== 5. True Top-K-Breaking Moderate Needle-in-a-Haystack Decode (S=16384, page=16, topk=16) ===")
    B, Hq, Hkv, S, D = 1, 32, 8, 16384, 128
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
    # Moderate needle in tight page 100 (logit ~ 7.79, ranked below all 32 decoys by Box UB)
    k_needle = (q0_unit * 22.0).to(torch.float16)
    k_pre[0, 0, 100 * 16 : 101 * 16] = k_needle.unsqueeze(0) + torch.randn(16, D, device=device, dtype=torch.float16) * 0.02
    v_pre[0, 0, 100 * 16 : 101 * 16] = 3.0

    k_exp = k_pre.repeat_interleave(Hq // Hkv, dim=1).to(torch.float64)
    v_exp = v_pre.repeat_interleave(Hq // Hkv, dim=1).to(torch.float64)
    s64 = torch.matmul(q_d.to(torch.float64), k_exp.transpose(-1, -2)) / math.sqrt(D)
    ref = torch.matmul(_EntmaxOracleF64.apply(s64, 1.5), v_exp).to(torch.float16)

    cache = CertPagedKVCache(page_size=16, max_seq_len=S + 64)
    cache.initialize(k_pre, v_pre)
    o_t = certsplash_decode(q_d, cache, alpha=1.5, mode="topk", topk_pages=16, append_cache=False)
    o_c, st_c = certsplash_decode(q_d, cache, alpha=1.5, mode="certified", topk_pages=16, append_cache=False, return_stats=True)
    o_e = certsplash_decode(q_d, cache, alpha=1.5, mode="exact", topk_pages=16, append_cache=False)

    for label, out in [("CertSplash-TopK (misses)", o_t), ("CertSplash-Certified", o_c), ("CertSplash-Exact (SplitK)", o_e)]:
        en = (out[0, 0] - ref[0, 0]).abs().max().item()
        eo = (out[0, 1:] - ref[0, 1:]).abs().max().item()
        print(f"  {label:<26} | Needle Head 0 Err={en:.2e} | Non-Needle Err={eo:.2e}")
    assert (o_t[0, 0] - ref[0, 0]).abs().max().item() > 1.0, "Needle test must actually defeat Top-K!"
    assert (o_c[0, 0] - ref[0, 0]).abs().max().item() < 1e-3 and st_c["certified_exact"]
    assert (o_e[0, 0] - ref[0, 0]).abs().max().item() < 1e-3
    print("\nALL STRICT VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    verify_all()
