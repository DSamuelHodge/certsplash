"""Fast 1D / row-wise Triton alpha-entmax with overflow-free 16-bin SRAM histogram
and safeguarded Halley-Newton-Secant-Bisection refinement.

Improvements over AdaSplash-2's triton_entmax_v2:
  1. Single-pass online max + 16-bin histogram (instead of 4-bin uint64 that overflows or needs 2 passes).
  2. Closed-form histogram solvers for alpha=1.5 and alpha=2.0, plus fast in-register
     histogram Halley solver for alpha=4/3 and generic alpha > 1.
  3. Exact Peters et al. safeguard bracket [max - 1, max - L^(1-alpha)].
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import float2int_rd


@triton.jit
def _pow_pos(x, exponent: tl.constexpr):
    return tl.where(x > 0.0, tl.exp2(tl.log2(tl.maximum(x, 1.0e-30)) * exponent), 0.0)


@triton.jit
def _entmax_moments(x, mask, alpha: tl.constexpr):
    """Return (x^beta, x^(beta-1), x^(beta-2)) masked by mask, for x >= 0."""
    if alpha == 1.5:
        return tl.where(mask, x * x, 0.0), tl.where(mask, x, 0.0), mask.to(tl.float32)
    elif alpha == 2.0:
        return tl.where(mask, x, 0.0), mask.to(tl.float32), tl.zeros_like(x)
    elif alpha == 1.3333333333333333:
        x2 = x * x
        return tl.where(mask, x2 * x, 0.0), tl.where(mask, x2, 0.0), tl.where(mask, x, 0.0)
    elif alpha == 1.25:
        x2 = x * x
        return tl.where(mask, x2 * x2, 0.0), tl.where(mask, x2 * x, 0.0), tl.where(mask, x2, 0.0)
    elif alpha == 1.2:
        x2 = x * x
        x3 = x2 * x
        x4 = x2 * x2
        return tl.where(mask, x4 * x, 0.0), tl.where(mask, x4, 0.0), tl.where(mask, x3, 0.0)
    else:
        beta: tl.constexpr = 1.0 / (alpha - 1.0)
        if beta > 2.0:
            p2 = tl.where(mask, _pow_pos(x, beta - 2.0), 0.0)
            p1 = p2 * x
            p0 = p1 * x
            return p0, p1, p2
        else:
            pos = mask & (x > 0.0)
            lx = tl.log2(tl.maximum(x, 1.0e-30))
            p1 = tl.where(pos, tl.exp2(lx * (beta - 1.0)), 0.0)
            p0 = p1 * x
            p2 = tl.where(pos, tl.exp2(lx * (beta - 2.0)), 0.0)
            return p0, p1, p2


@triton.jit
def _entmax_prob(x, mask, alpha: tl.constexpr):
    if alpha == 1.5:
        return tl.where(mask, x * x, 0.0)
    elif alpha == 2.0:
        return tl.where(mask, x, 0.0)
    elif alpha == 1.3333333333333333:
        return tl.where(mask, x * x * x, 0.0)
    elif alpha == 1.25:
        x2 = x * x
        return tl.where(mask, x2 * x2, 0.0)
    elif alpha == 1.2:
        x2 = x * x
        return tl.where(mask, x2 * x2 * x, 0.0)
    else:
        beta: tl.constexpr = 1.0 / (alpha - 1.0)
        return tl.where(mask, _pow_pos(x, beta), 0.0)


@triton.jit
def safeguarded_halley_step(t, t_lo, t_hi, acc0, acc1, acc2, alpha: tl.constexpr):
    """Safeguarded Halley -> Newton -> Bisection update for sum [z - tau]_+^beta = 1."""
    beta: tl.constexpr = 1.0 / (alpha - 1.0)
    ff = acc0 - 1.0
    df = -beta * acc1
    ddf = beta * (beta - 1.0) * acc2

    t_lo = tl.where(ff > 0.0, t, t_lo)
    t_hi = tl.where(ff < 0.0, t, t_hi)

    mid = 0.5 * (t_lo + t_hi)
    # Try Halley (cubic convergence)
    h_den = 2.0 * df * df - ff * ddf
    h_safe = tl.where(tl.abs(h_den) > 1.0e-18, h_den, 1.0)
    t_h = t - (2.0 * ff * df) / h_safe
    h_ok = (tl.abs(h_den) > 1.0e-18) & (t_h == t_h) & (t_h > t_lo - 1.0e-6) & (t_h < t_hi + 1.0e-6)

    # Try Newton (quadratic convergence)
    n_safe = tl.where(tl.abs(df) > 1.0e-18, df, -1.0)
    t_n = t - ff / n_safe
    n_ok = (tl.abs(df) > 1.0e-18) & (t_n == t_n) & (t_n > t_lo - 1.0e-6) & (t_n < t_hi + 1.0e-6)

    cand = tl.where(h_ok, t_h, tl.where(n_ok, t_n, mid))
    cand = tl.minimum(tl.maximum(cand, t_lo), t_hi)
    t_next = tl.where(tl.abs(ff) <= 1.0e-6, t, cand)
    return t_next, t_lo, t_hi


@triton.jit
def _solve_hist16_scalar(hist16, max_val, size_n, alpha: tl.constexpr):
    """Solve initial tau from a 16-bin histogram over [max_val - 1, max_val].

    hist16: (16,) int32 or float32 counts.
    Returns (tau_init, t_lo, t_hi) where [t_lo, t_hi] is exact Peters et al. bracket.
    """
    t_lo = max_val - 1.0
    t_hi = max_val - tl.exp2((1.0 - alpha) * tl.log2(tl.maximum(size_n + 0.0, 1.0)))
    bins_idx = tl.arange(0, 16)

    if alpha == 1.5:
        sum_z2 = 1.0
        sum_z = 1.0
        sum_k = 1.0
        for sj in tl.static_range(15, -1, -1):
            c = tl.sum(tl.where(bins_idx == sj, hist16, 0)).to(tl.float32)
            if sj == 15:
                c = tl.maximum(c - 1.0, 0.0)
            edge = sj * 0.0625
            nz2 = sum_z2 + c * edge * edge
            nz = sum_z + c * edge
            nk = sum_k + c
            ok = (nk * edge * edge - 2.0 * nz * edge + nz2) < 1.0
            sum_z2 = tl.where(ok, nz2, sum_z2)
            sum_z = tl.where(ok, nz, sum_z)
            sum_k = tl.where(ok, nk, sum_k)
        disc = tl.maximum(sum_z * sum_z - sum_k * (sum_z2 - 1.0), 0.0)
        lower = t_lo + (sum_z - tl.sqrt(disc)) / sum_k
        tau0 = tl.minimum(tl.maximum(lower + 0.03125, t_lo), t_hi)
        return tau0, t_lo, t_hi
    elif alpha == 2.0:
        sum_z = 1.0
        sum_k = 1.0
        for sj in tl.static_range(15, -1, -1):
            c = tl.sum(tl.where(bins_idx == sj, hist16, 0)).to(tl.float32)
            if sj == 15:
                c = tl.maximum(c - 1.0, 0.0)
            edge = sj * 0.0625
            nz = sum_z + c * edge
            nk = sum_k + c
            ok = (nz - nk * edge) < 1.0
            sum_z = tl.where(ok, nz, sum_z)
            sum_k = tl.where(ok, nk, sum_k)
        lower = t_lo + (sum_z - 1.0) / sum_k
        tau0 = tl.minimum(tl.maximum(lower + 0.03125, t_lo), t_hi)
        return tau0, t_lo, t_hi
    else:
        # Fast in-register Halley solve directly on the 16 bin centers!
        centers = t_lo + (bins_idx.to(tl.float32) + 0.5) * 0.0625
        counts = hist16.to(tl.float32)
        t = 0.5 * (t_lo + t_hi)
        lo_h = t_lo
        hi_h = t_hi
        for _ in tl.static_range(4):
            act = centers > t
            x = tl.where(act, centers - t, 0.0)
            m0, m1, m2 = _entmax_moments(x, act, alpha)
            a0 = tl.sum(counts * m0)
            a1 = tl.sum(counts * m1)
            a2 = tl.sum(counts * m2)
            t, lo_h, hi_h = safeguarded_halley_step(t, lo_h, hi_h, a0, a1, a2, alpha)
        return tl.minimum(tl.maximum(t, t_lo), t_hi), t_lo, t_hi


@triton.jit
def _cert_entmax_fwd_kernel(
    X,
    Y,
    ALPHA: tl.constexpr,
    N_ITER: tl.constexpr,
    SIZE_N,
    USE_HISTOGRAM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Single-pass online-max + 16-bin histogram + safeguarded Halley 1D entmax."""
    row = tl.program_id(0)
    X += row * SIZE_N
    Y += row * SIZE_N
    scale: tl.constexpr = ALPHA - 1.0
    bins_idx = tl.arange(0, 16)

    # Pass 1: Online max + streaming 16-bin histogram in ONE pass over X!
    max_val = -float("inf")
    hist = tl.zeros((16,), dtype=tl.int32)
    for start in range(0, SIZE_N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < SIZE_N
        x = tl.load(X + offs, mask=mask, other=-float("inf")).to(tl.float32) * scale
        blk_max = tl.max(x, axis=0)
        new_max = tl.maximum(max_val, blk_max)

        if USE_HISTOGRAM:
            if (new_max > max_val) & (max_val > -1.0e20):
                shift = float2int_rd((new_max - max_val) * 16.0 + 0.5)
                if shift >= 16:
                    hist = tl.zeros((16,), dtype=tl.int32)
                elif shift > 0:
                    # Shift histogram bins down by `shift`
                    # new_hist[b] = old_hist[b + shift] for b + shift < 16
                    shifted = tl.zeros((16,), dtype=tl.int32)
                    for b in tl.static_range(16):
                        src = b + shift
                        val = tl.sum(tl.where(bins_idx == src, hist, 0))
                        shifted = tl.where(bins_idx == b, val, shifted)
                    hist = shifted
            max_val = new_max
            proj = x - (max_val - 1.0)
            bidx = tl.minimum(float2int_rd(proj * 16.0), 15)
            inc = mask & (bidx >= 0)
            # Vectorized 16-bin reduction (no 3D tensor if BLOCK_N <= 512, or static loop)
            for b in tl.static_range(16):
                c = tl.sum((inc & (bidx == b)).to(tl.int32), axis=0)
                hist = tl.where(bins_idx == b, hist + c, hist)
        else:
            max_val = new_max

    if USE_HISTOGRAM:
        t, t_lo, t_hi = _solve_hist16_scalar(hist, max_val, SIZE_N, ALPHA)
    else:
        t_lo = max_val - 1.0
        t_hi = max_val - tl.exp2((1.0 - ALPHA) * tl.log2(tl.maximum(SIZE_N + 0.0, 1.0)))
        t = 0.5 * (t_lo + t_hi)

    # Pass 2: Safeguarded Halley-Newton-Bisection refinement
    for _ in range(N_ITER):
        acc0, acc1, acc2 = 0.0, 0.0, 0.0
        for start in range(0, SIZE_N, BLOCK_N):
            offs = start + tl.arange(0, BLOCK_N)
            mask = offs < SIZE_N
            x = tl.load(X + offs, mask=mask, other=-float("inf")).to(tl.float32) * scale
            act = mask & (x > t)
            dx = tl.where(act, x - t, 0.0)
            m0, m1, m2 = _entmax_moments(dx, act, ALPHA)
            acc0 += tl.sum(m0, axis=0)
            acc1 += tl.sum(m1, axis=0)
            acc2 += tl.sum(m2, axis=0)
        t, t_lo, t_hi = safeguarded_halley_step(t, t_lo, t_hi, acc0, acc1, acc2, ALPHA)

    # Pass 3: Write normalized output
    for start in range(0, SIZE_N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < SIZE_N
        x = tl.load(X + offs, mask=mask, other=-float("inf")).to(tl.float32) * scale
        act = mask & (x > t)
        dx = tl.where(act, x - t, 0.0)
        y = _entmax_prob(dx, act, ALPHA)
        tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _cert_entmax_bwd_kernel(
    Y,
    DY,
    DX,
    ALPHA: tl.constexpr,
    SIZE_N,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    Y += row * SIZE_N
    DY += row * SIZE_N
    DX += row * SIZE_N
    coeff_u: tl.constexpr = 2.0 - ALPHA

    udy_sum = 0.0
    u_sum = 0.0
    for start in range(0, SIZE_N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < SIZE_N
        y = tl.load(Y + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + offs, mask=mask, other=0.0).to(tl.float32)
        act = mask & (y > 0.0)
        if ALPHA == 2.0:
            u = act.to(tl.float32)
        elif ALPHA == 1.5:
            u = tl.where(act, tl.sqrt(y), 0.0)
        else:
            u = tl.where(act, _pow_pos(y, coeff_u), 0.0)
        udy_sum += tl.sum(u * dy, axis=0)
        u_sum += tl.sum(u, axis=0)

    scalar = udy_sum / tl.maximum(u_sum, 1.0e-30)
    for start in range(0, SIZE_N, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        mask = offs < SIZE_N
        y = tl.load(Y + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + offs, mask=mask, other=0.0).to(tl.float32)
        act = mask & (y > 0.0)
        if ALPHA == 2.0:
            u = act.to(tl.float32)
        elif ALPHA == 1.5:
            u = tl.where(act, tl.sqrt(y), 0.0)
        else:
            u = tl.where(act, _pow_pos(y, coeff_u), 0.0)
        dx = u * (dy - scalar)
        tl.store(DX + offs, dx.to(DX.dtype.element_ty), mask=mask)


class _CertEntmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float, n_iter: int, use_histogram: bool):
        assert x.is_contiguous(), "Input x must be contiguous"
        size_n = x.shape[-1]
        y = torch.empty_like(x)
        n_rows = x.numel() // size_n
        block_n = min(1024, triton.next_power_of_2(size_n))
        _cert_entmax_fwd_kernel[(n_rows,)](
            x, y, ALPHA=float(alpha), N_ITER=int(n_iter), SIZE_N=size_n,
            USE_HISTOGRAM=bool(use_histogram), BLOCK_N=block_n, num_warps=4,
        )
        ctx.save_for_backward(y)
        ctx.alpha = float(alpha)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (y,) = ctx.saved_tensors
        dy = dy.contiguous()
        size_n = y.shape[-1]
        dx = torch.empty_like(dy)
        n_rows = y.numel() // size_n
        block_n = min(1024, triton.next_power_of_2(size_n))
        _cert_entmax_bwd_kernel[(n_rows,)](
            y, dy, dx, ALPHA=ctx.alpha, SIZE_N=size_n, BLOCK_N=block_n, num_warps=4,
        )
        return dx, None, None, None


def cert_entmax(
    x: torch.Tensor,
    alpha: float = 1.5,
    n_iter: int = 2,
    use_histogram: bool = True,
) -> torch.Tensor:
    """Fast row-wise Triton alpha-entmax with single-pass 16-bin online histogram."""
    if not x.is_contiguous():
        x = x.contiguous()
    if alpha <= 1.0:
        raise ValueError(f"alpha must be > 1.0, got {alpha}")
    return _CertEntmaxFn.apply(x, float(alpha), int(n_iter), bool(use_histogram))
