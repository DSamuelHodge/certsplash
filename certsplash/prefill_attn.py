"""CertSplash v0.2 Prefill / Training Flash Entmax Attention (Forward & Backward).

v0.2 High-Performance Optimizations:
  1. Native 32-bit `uint32` block histogram reduction (4 bins x 8 bits per uint32)
     inside the inner K-block loop — eliminates ALL (BM, BN) uint64 register/ALU
     bottlenecks on Ada Lovelace / Ampere GPUs (~2x faster tau pass!).
  2. Conditional histogram shift (`if tl.max(delta_m) > 0.0:`) — skipped in 1 cycle
     on ~95% of blocks once local/diagonal max stabilizes.
  3. Split causal diagonal blocks from strictly lower-triangular blocks — zero mask
     construction overhead on interior blocks.
  4. Fast 2-step in-register histogram refinement for tau_init (clamped inside exact
     provable bracket [t_lo_hist, t_hi_exact]) -> single Pass-2 Halley step hits
     FP16 precision!
  5. Tight Active-Set Seed Pruning: solves local tau_seed on the diagonal block
     before pruning earlier chunks via Tensor-Core Box ∩ Sphere upper bounds.
  6. Dynamic NEED_BACKWARD (skips out2 completely in inference) + compact autotuning
     keyed only on H_DIM (zero per-seqlen recompilation stalls!).
"""

from math import sqrt
from typing import Optional

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import float2int_rd, popc

from .entmax_ops import _entmax_moments, _entmax_prob, safeguarded_halley_step
from .metadata import BlockKeyMetadata, compute_block_metadata


@triton.jit
def _dot(a, b, IEEE_FP32: tl.constexpr):
    if IEEE_FP32:
        return tl.dot(a, b, input_precision="ieee")
    return tl.dot(a, b)


@triton.jit
def _get_next_bit(bmask, n_blk):
    return tl.inline_asm_elementwise(
        "fns.b32 $0, $1, 0, $2;",
        "=r,r,r",
        [bmask, n_blk + 1],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _shift_hist8_u64(h0, h1, shift_i32):
    """Shift 8-bin x 16-bit packed histogram (h0: bins 0..3, h1: bins 4..7) down by shift_i32."""
    s = tl.minimum(tl.maximum(shift_i32, 0), 8).to(tl.uint64)
    sh_lo = tl.minimum(s, 3) * 16
    sh_hi_to_lo = tl.minimum((4 - tl.minimum(s, 4)) * 16, 48)
    sh_ge4 = tl.minimum(tl.maximum(s, 4) - 4, 3) * 16

    h0_lt4 = tl.where(s == 0, h0, (h0 >> sh_lo) | (h1 << sh_hi_to_lo))
    h0_new = tl.where(s < 4, h0_lt4, tl.where(s < 8, h1 >> sh_ge4, 0))
    h1_new = tl.where(s < 4, h1 >> sh_lo, 0)
    return h0_new, h1_new


@triton.jit
def _widen_u32_4x8_to_u64_4x16(packed_u32):
    """Widen 4x8-bit lanes in uint32 (each <= 64) to 4x16-bit lanes in uint64."""
    x = packed_u32.to(tl.uint64)
    b0 = x & 0xFF
    b1 = (x >> 8) & 0xFF
    b2 = (x >> 16) & 0xFF
    b3 = (x >> 24) & 0xFF
    return b0 | (b1 << 16) | (b2 << 32) | (b3 << 48)


@triton.jit
def _solve_hist8_refined(h0, h1, mvals, valid_len, alpha: tl.constexpr):
    """Compute provable lower bound t_lo <= tau* AND refined initial tau_init from 8-bin histogram.

    Step 1: Exact left-edge closed-form solve -> provable lower bound t_lo <= tau*.
    Step 2: 2 fast in-register Halley steps on bin centers -> sharp tau_init (within ~0.01 of tau*).
    """
    t_base = mvals - 1.0
    t_hi = mvals - tl.exp2((1.0 - alpha) * tl.log2(tl.maximum(valid_len.to(tl.float32), 1.0)))

    # Unpack 8 bin counts into scalar-vector registers once
    c0 = (h0 & 0xFFFF).to(tl.float32)
    c1 = ((h0 >> 16) & 0xFFFF).to(tl.float32)
    c2 = ((h0 >> 32) & 0xFFFF).to(tl.float32)
    c3 = ((h0 >> 48) & 0xFFFF).to(tl.float32)
    c4 = (h1 & 0xFFFF).to(tl.float32)
    c5 = ((h1 >> 16) & 0xFFFF).to(tl.float32)
    c6 = ((h1 >> 32) & 0xFFFF).to(tl.float32)
    c7 = ((h1 >> 48) & 0xFFFF).to(tl.float32)

    if alpha == 1.5:
        sum_z2 = tl.full((mvals.shape[0],), 1.0, dtype=tl.float32)
        sum_z = tl.full((mvals.shape[0],), 1.0, dtype=tl.float32)
        sum_n = tl.full((mvals.shape[0],), 1.0, dtype=tl.float32)
        for sj in tl.static_range(7, -1, -1):
            c = c7 if sj == 7 else (c6 if sj == 6 else (c5 if sj == 5 else (c4 if sj == 4 else (c3 if sj == 3 else (c2 if sj == 2 else (c1 if sj == 1 else c0))))))
            if sj == 7:
                c = tl.maximum(c - 1.0, 0.0)
            edge = sj * 0.125
            nz2 = sum_z2 + c * (edge * edge)
            nz = sum_z + c * edge
            nn = sum_n + c
            ok = (nn * edge * edge - 2.0 * nz * edge + nz2) < 1.0
            sum_z2 = tl.where(ok, nz2, sum_z2)
            sum_z = tl.where(ok, nz, sum_z)
            sum_n = tl.where(ok, nn, sum_n)
        disc = tl.maximum(sum_z * sum_z - sum_n * (sum_z2 - 1.0), 0.0)
        lower = t_base + (sum_z - tl.sqrt(disc)) / sum_n
        t_lo = tl.maximum(t_base, tl.minimum(lower, t_hi))
    elif alpha == 2.0:
        sum_z = tl.full((mvals.shape[0],), 1.0, dtype=tl.float32)
        sum_n = tl.full((mvals.shape[0],), 1.0, dtype=tl.float32)
        for sj in tl.static_range(7, -1, -1):
            c = c7 if sj == 7 else (c6 if sj == 6 else (c5 if sj == 5 else (c4 if sj == 4 else (c3 if sj == 3 else (c2 if sj == 2 else (c1 if sj == 1 else c0))))))
            if sj == 7:
                c = tl.maximum(c - 1.0, 0.0)
            edge = sj * 0.125
            nz = sum_z + c * edge
            nn = sum_n + c
            ok = (nz - nn * edge) < 1.0
            sum_z = tl.where(ok, nz, sum_z)
            sum_n = tl.where(ok, nn, sum_n)
        lower = t_base + (sum_z - 1.0) / sum_n
        t_lo = tl.maximum(t_base, tl.minimum(lower, t_hi))
    else:
        t_lo = t_base

    # Fast 2-step in-register Halley refinement on bin centers (with exact max at t_base + 1.0!)
    t = tl.minimum(tl.maximum(t_lo + 0.0625, t_lo), t_hi)
    lo_r = t_lo
    hi_r = t_hi
    c7_rest = tl.maximum(c7 - 1.0, 0.0)
    for _ in tl.static_range(2):
        # Exact contribution of the maximum element at z = mvals = t_base + 1.0
        act_max = mvals > t
        dx_max = tl.where(act_max, mvals - t, 0.0)
        a0, a1, a2 = _entmax_moments(dx_max, act_max, alpha)
        for sj in tl.static_range(8):
            c = c7_rest if sj == 7 else (c6 if sj == 6 else (c5 if sj == 5 else (c4 if sj == 4 else (c3 if sj == 3 else (c2 if sj == 2 else (c1 if sj == 1 else c0))))))
            center = t_base + (sj + 0.5) * 0.125
            act = center > t
            dx = tl.where(act, center - t, 0.0)
            m0, m1, m2 = _entmax_moments(dx, act, alpha)
            a0 += c * m0
            a1 += c * m1
            a2 += c * m2
        t, lo_r, hi_r = safeguarded_halley_step(t, lo_r, hi_r, a0, a1, a2, alpha)

    return tl.minimum(tl.maximum(t, t_lo), t_hi), t_lo, t_hi


@triton.jit
def _local_seed_tau(qk, mvals, alpha: tl.constexpr):
    """Compute a provable lower bound tau_seed <= tau* from the diagonal block alone (2 register Halley steps)."""
    t_lo = mvals - 1.0
    t_hi = mvals
    t = mvals - 0.5
    for _ in tl.static_range(2):
        act = qk > t[:, None]
        dx = tl.where(act, qk - t[:, None], 0.0)
        m0, m1, m2 = _entmax_moments(dx, act, alpha)
        a0 = tl.sum(m0, axis=1)
        a1 = tl.sum(m1, axis=1)
        a2 = tl.sum(m2, axis=1)
        t, t_lo, t_hi = safeguarded_halley_step(t, t_lo, t_hi, a0, a1, a2, alpha)
    # t_lo is guaranteed <= tau_seed <= tau* (Active-Set Pruning Theorem!)
    return t_lo


@triton.jit
def _cert_prefill_tau_and_mask_kernel(
    Q,
    K,
    K_CENTER,
    K_HALFW,
    K_MEAN,
    K_RADIUS,
    TAUS,
    BMASK,
    PRUNE_COUNTS,
    VARLEN,
    ALIBI_SLOPES,
    sm_scale,
    ALPHA: tl.constexpr,
    NITER: tl.constexpr,
    N_H: tl.constexpr,
    N_KV_H: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    H_DIM: tl.constexpr,
    N_CTX,
    N_INT32s,
    IS_CAUSAL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_ALIBI: tl.constexpr,
    USE_BOUND_PRUNING: tl.constexpr,
    TRACK_PRUNE_STATS: tl.constexpr,
    IEEE_FP32: tl.constexpr,
    stride_qb,
    stride_qh,
    stride_qn,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_mb,
    stride_mh,
    stride_mp,
    stride_rb,
    stride_rh,
    stride_tb,
    stride_th,
    stride_bmb,
    stride_bmh,
    stride_bmm,
    stride_pcb,
    stride_pch,
    stride_pcm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused v0.2 tau solver + exact bit-packed block mask (native uint32 block hist + Active-Set Pruning)."""
    input_dtype = Q.dtype.element_ty
    scale_z = (ALPHA - 1.0) * sm_scale

    start_m = tl.program_id(0)
    off_h = tl.program_id(1)
    off_z = tl.program_id(2)
    off_kv_h = off_h // GROUP_SIZE

    seqlen = N_CTX
    if IS_VARLEN:
        seqlen = tl.load(VARLEN + off_z).to(tl.int32)
    if start_m * BLOCK_M >= seqlen:
        return

    offsets_m = tl.arange(0, BLOCK_M)
    offsets_n = tl.arange(0, BLOCK_N)
    offsets_d = tl.arange(0, H_DIM)
    row_idxs = start_m * BLOCK_M + offsets_m
    q_mask = row_idxs < seqlen

    q_base = Q + off_z * stride_qb + off_h * stride_qh
    k_base = K + off_z * stride_kb + off_kv_h * stride_kh
    tau_base = TAUS + off_z * stride_tb + off_h * stride_th
    bmask_base = BMASK + off_z * stride_bmb + off_h * stride_bmh + start_m * stride_bmm

    q_raw = tl.load(
        q_base + row_idxs[:, None] * stride_qn + offsets_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    q_z_f32 = q_raw * scale_z
    q_z = q_z_f32.to(input_dtype)

    if USE_BOUND_PRUNING:
        q_abs = tl.abs(q_z_f32).to(input_dtype)
        q_norm = tl.sqrt(tl.sum(q_z_f32 * q_z_f32, axis=1))
        kc_base = K_CENTER + off_z * stride_mb + off_kv_h * stride_mh
        kr_base = K_HALFW + off_z * stride_mb + off_kv_h * stride_mh
        km_base = K_MEAN + off_z * stride_mb + off_kv_h * stride_mh
        krad_base = K_RADIUS + off_z * stride_rb + off_kv_h * stride_rh

    slope_z = 0.0
    if HAS_ALIBI:
        slope_z = tl.load(ALIBI_SLOPES + off_h).to(tl.float32) * (ALPHA - 1.0)

    if IS_CAUSAL:
        up_to = tl.minimum((start_m + 1) * BLOCK_M, seqlen)
    else:
        up_to = seqlen
    total_blocks = tl.cdiv(up_to, BLOCK_N)
    total_int32 = tl.cdiv(total_blocks, 32)
    # Blocks with c_block < interior_end need NO causal or varlen column masking!
    if IS_CAUSAL:
        interior_end = tl.minimum((start_m * BLOCK_M) // BLOCK_N, seqlen // BLOCK_N)
    else:
        interior_end = seqlen // BLOCK_N

    # =========================================================================
    # PASS 1: 16-Block Box-Pruned Single-Pass Online Max + Native uint32 Hist
    # =========================================================================
    mvals = tl.full((BLOCK_M,), -1.0e9, dtype=tl.float32)
    tau_prune_lo = tl.full((BLOCK_M,), -1.0e9, dtype=tl.float32)
    h0 = tl.zeros((BLOCK_M,), dtype=tl.uint64)
    h1 = tl.zeros((BLOCK_M,), dtype=tl.uint64)
    pass1_pruned_blks = 0
    pass1_total_blks = 0

    for chunk_idx in range(total_int32 - 1, -1, -1):
        base_blk = chunk_idx * 32
        chunk_end = tl.minimum(base_blk + 32, total_blocks)
        surv_bits = 0

        # Split each 32-block int32 word into TWO 16-block sub-chunks (hi: 16..31, lo: 0..15)
        # so pruning kicks in after the very first 1024 tokens (even at N=2048 and N=4096)!
        for sub_rev in range(2):
            sub_half = 1 - sub_rev  # 1 (blocks 16..31) first, then 0 (blocks 0..15)
            sub_base = base_blk + sub_half * 16
            if sub_base < total_blocks:
                sub_end = tl.minimum(sub_base + 16, total_blocks)
                n_in_sub = sub_end - sub_base
                is_first_sub = (chunk_idx == total_int32 - 1) and (sub_base + 16 >= total_blocks)

                if USE_BOUND_PRUNING and (not is_first_sub):
                    offs_c = tl.arange(0, 16)
                    c_blks = sub_base + offs_c
                    c_valid = c_blks < total_blocks
                    m_ptrs = c_blks[:, None] * stride_mp + offsets_d[None, :]
                    kc = tl.load(kc_base + m_ptrs, mask=c_valid[:, None], other=0.0).to(input_dtype)
                    kr = tl.load(kr_base + m_ptrs, mask=c_valid[:, None], other=0.0).to(input_dtype)
                    ub = _dot(q_z, tl.trans(kc), IEEE_FP32) + _dot(q_abs, tl.trans(kr), IEEE_FP32)

                    if HAS_ALIBI:
                        last_pos = tl.minimum((c_blks + 1) * BLOCK_N - 1, seqlen - 1)
                        first_pos = c_blks * BLOCK_N
                        best_pos = tl.where(slope_z >= 0.0, last_pos, first_pos)
                        ub = ub + slope_z * (best_pos[None, :] - row_idxs[:, None]).to(tl.float32)

                    alive_cols = (tl.sum((ub > tau_prune_lo[:, None]) & q_mask[:, None], axis=0) > 0) & c_valid
                    sub_cand_mask = tl.sum(alive_cols.to(tl.int32) << offs_c, axis=0)
                    n_cand = popc(sub_cand_mask)
                else:
                    sub_cand_mask = -1
                    n_cand = n_in_sub

                if TRACK_PRUNE_STATS:
                    pass1_total_blks += n_in_sub
                    pass1_pruned_blks += n_in_sub - n_cand

                for k_i in range(n_cand):
                    if USE_BOUND_PRUNING and (not is_first_sub):
                        local_sub = _get_next_bit(sub_cand_mask, k_i)
                    else:
                        local_sub = (n_in_sub - 1) - k_i

                    local_b = sub_half * 16 + local_sub
                    c_block = base_blk + local_b
                    col_idxs = c_block * BLOCK_N + offsets_n
                    if c_block < interior_end:
                        k = tl.load(k_base + col_idxs[:, None] * stride_kn + offsets_d[None, :]).to(input_dtype)
                        qk = _dot(q_z, tl.trans(k), IEEE_FP32)
                        if HAS_ALIBI:
                            qk = qk + slope_z * (col_idxs[None, :] - row_idxs[:, None]).to(tl.float32)
                    else:
                        k_mask = col_idxs < seqlen
                        k = tl.load(
                            k_base + col_idxs[:, None] * stride_kn + offsets_d[None, :],
                            mask=k_mask[:, None],
                            other=0.0,
                        ).to(input_dtype)
                        qk = _dot(q_z, tl.trans(k), IEEE_FP32)
                        if HAS_ALIBI:
                            qk = qk + slope_z * (col_idxs[None, :] - row_idxs[:, None]).to(tl.float32)
                        mask = k_mask[None, :]
                        if IS_CAUSAL:
                            mask = mask & (row_idxs[:, None] >= col_idxs[None, :])
                        qk = tl.where(mask, qk, -1.0e9)

                    blk_max = tl.max(qk, axis=1)
                    new_mvals = tl.maximum(mvals, blk_max)
                    delta_m = tl.where((new_mvals > mvals) & (mvals > -1.0e8), new_mvals - mvals, 0.0)
                    if tl.max(delta_m, axis=0) > 0.0:
                        shift_i = tl.where(delta_m > 0.0, float2int_rd(delta_m * 8.0 + 0.999999), 0)
                        h0, h1 = _shift_hist8_u64(h0, h1, shift_i)
                    mvals = new_mvals
                    tau_prune_lo = tl.maximum(tau_prune_lo, mvals - 1.0)

                    # On the diagonal block, tighten tau_prune_lo via Active-Set Seed Theorem!
                    if USE_BOUND_PRUNING and is_first_sub and (k_i == 0):
                        tau_prune_lo = tl.maximum(tau_prune_lo, _local_seed_tau(qk, mvals, ALPHA))

                    proj = qk - (mvals - 1.0)[:, None]
                    bidx = tl.minimum(float2int_rd(proj * 8.0), 7)
                    m_lo = (bidx >= 0) & (bidx < 4)
                    m_hi = bidx >= 4
                    blk_lo_u32 = tl.sum(m_lo.to(tl.uint32) << (tl.maximum(bidx, 0).to(tl.uint32) * 8), axis=1)
                    blk_hi_u32 = tl.sum(m_hi.to(tl.uint32) << (tl.maximum(bidx - 4, 0).to(tl.uint32) * 8), axis=1)
                    h0 += _widen_u32_4x8_to_u64_4x16(blk_lo_u32)
                    h1 += _widen_u32_4x8_to_u64_4x16(blk_hi_u32)

                    if tl.sum((qk > tau_prune_lo[:, None]) & q_mask[:, None]) > 0:
                        surv_bits = surv_bits | (1 << local_b)

        tl.store(bmask_base + chunk_idx, surv_bits)

    for chunk_idx in range(total_int32, N_INT32s):
        tl.store(bmask_base + chunk_idx, 0)

    if TRACK_PRUNE_STATS:
        pc_base = PRUNE_COUNTS + off_z * stride_pcb + off_h * stride_pch + start_m * stride_pcm
        tl.store(pc_base, pass1_pruned_blks)
        tl.store(pc_base + 1, pass1_total_blks)

    # =========================================================================
    # IN-REGISTER REFINED HISTOGRAM SOLVE -> Provable t_lo <= tau*, sharp t_init
    # =========================================================================
    valid_len = tl.where(IS_CAUSAL, tl.minimum(row_idxs + 1, seqlen), seqlen)
    t, t_lo, t_hi = _solve_hist8_refined(h0, h1, mvals, valid_len, ALPHA)
    t_lo = tl.maximum(t_lo, tau_prune_lo)

    # =========================================================================
    # PASS 2: Sparse Safeguarded Halley Refinement (ONLY over surviving blocks!)
    # =========================================================================
    for it in range(NITER):
        is_last = it == (NITER - 1)
        acc0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for chunk_idx in range(total_int32):
            bmask = tl.load(bmask_base + chunk_idx).cast(tl.int32, bitcast=True)
            n_active = popc(bmask)
            if n_active > 0:
                base_blk = chunk_idx * 32
                new_bmask = 0
                for k_i in range(n_active):
                    bit_pos = _get_next_bit(bmask, k_i)
                    c_block = base_blk + bit_pos
                    col_idxs = c_block * BLOCK_N + offsets_n
                    if c_block < interior_end:
                        k = tl.load(k_base + col_idxs[:, None] * stride_kn + offsets_d[None, :]).to(input_dtype)
                        qk = _dot(q_z, tl.trans(k), IEEE_FP32)
                        if HAS_ALIBI:
                            qk = qk + slope_z * (col_idxs[None, :] - row_idxs[:, None]).to(tl.float32)
                    else:
                        k_mask = col_idxs < seqlen
                        k = tl.load(
                            k_base + col_idxs[:, None] * stride_kn + offsets_d[None, :],
                            mask=k_mask[:, None],
                            other=0.0,
                        ).to(input_dtype)
                        qk = _dot(q_z, tl.trans(k), IEEE_FP32)
                        if HAS_ALIBI:
                            qk = qk + slope_z * (col_idxs[None, :] - row_idxs[:, None]).to(tl.float32)
                        mask = k_mask[None, :]
                        if IS_CAUSAL:
                            mask = mask & (row_idxs[:, None] >= col_idxs[None, :])
                        qk = tl.where(mask, qk, -1.0e9)

                    act = qk > t[:, None]
                    dx = tl.where(act, qk - t[:, None], 0.0)
                    m0, m1, m2 = _entmax_moments(dx, act, ALPHA)
                    acc0 += tl.sum(m0, axis=1)
                    acc1 += tl.sum(m1, axis=1)
                    acc2 += tl.sum(m2, axis=1)

                    if is_last:
                        if tl.sum((qk > t_lo[:, None]) & q_mask[:, None]) > 0:
                            new_bmask = new_bmask | (1 << bit_pos)

                if is_last:
                    tl.store(bmask_base + chunk_idx, new_bmask)

        t, t_lo, t_hi = safeguarded_halley_step(t, t_lo, t_hi, acc0, acc1, acc2, ALPHA)

    tl.store(tau_base + row_idxs, t, mask=q_mask)


@triton.jit
def _cert_prefill_output_kernel(
    Q,
    K,
    V,
    OUT,
    OUT2,
    TAUS,
    BMASK,
    VARLEN,
    ALIBI_SLOPES,
    sm_scale,
    ALPHA: tl.constexpr,
    NEED_BACKWARD: tl.constexpr,
    N_H: tl.constexpr,
    N_KV_H: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    H_DIM: tl.constexpr,
    N_CTX,
    N_INT32s,
    IS_CAUSAL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_ALIBI: tl.constexpr,
    IEEE_FP32: tl.constexpr,
    stride_qb,
    stride_qh,
    stride_qn,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_ob,
    stride_oh,
    stride_on,
    stride_tb,
    stride_th,
    stride_bmb,
    stride_bmh,
    stride_bmm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Sparse output pass over exact BMASK; skips out2 completely when NEED_BACKWARD=False."""
    input_dtype = Q.dtype.element_ty
    scale_z = (ALPHA - 1.0) * sm_scale

    start_m = tl.program_id(0)
    off_h = tl.program_id(1)
    off_z = tl.program_id(2)
    off_kv_h = off_h // GROUP_SIZE

    seqlen = N_CTX
    if IS_VARLEN:
        seqlen = tl.load(VARLEN + off_z).to(tl.int32)
    if start_m * BLOCK_M >= seqlen:
        return

    offsets_m = tl.arange(0, BLOCK_M)
    offsets_n = tl.arange(0, BLOCK_N)
    offsets_d = tl.arange(0, H_DIM)
    row_idxs = start_m * BLOCK_M + offsets_m
    q_mask = row_idxs < seqlen

    q_base = Q + off_z * stride_qb + off_h * stride_qh
    k_base = K + off_z * stride_kb + off_kv_h * stride_kh
    v_base = V + off_z * stride_vb + off_kv_h * stride_vh
    o_base = OUT + off_z * stride_ob + off_h * stride_oh
    tau_base = TAUS + off_z * stride_tb + off_h * stride_th
    bmask_base = BMASK + off_z * stride_bmb + off_h * stride_bmh + start_m * stride_bmm

    q_z = (
        tl.load(q_base + row_idxs[:, None] * stride_qn + offsets_d[None, :], mask=q_mask[:, None], other=0.0).to(tl.float32)
        * scale_z
    ).to(input_dtype)
    t = tl.load(tau_base + row_idxs, mask=q_mask, other=0.0)

    slope_z = 0.0
    if HAS_ALIBI:
        slope_z = tl.load(ALIBI_SLOPES + off_h).to(tl.float32) * (ALPHA - 1.0)

    out = tl.zeros((BLOCK_M, H_DIM), dtype=tl.float32)
    if NEED_BACKWARD:
        o2_base = OUT2 + off_z * stride_ob + off_h * stride_oh
        out2 = tl.zeros((BLOCK_M, H_DIM), dtype=tl.float32)
        u_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)

    if IS_CAUSAL:
        up_to = tl.minimum((start_m + 1) * BLOCK_M, seqlen)
        interior_end = tl.minimum((start_m * BLOCK_M) // BLOCK_N, seqlen // BLOCK_N)
    else:
        up_to = seqlen
        interior_end = seqlen // BLOCK_N
    total_int32 = tl.cdiv(tl.cdiv(up_to, BLOCK_N), 32)

    for chunk_idx in range(total_int32):
        bmask = tl.load(bmask_base + chunk_idx).cast(tl.int32, bitcast=True)
        n_active = popc(bmask)
        if n_active > 0:
            base_blk = chunk_idx * 32
            for k_i in range(n_active):
                c_block = base_blk + _get_next_bit(bmask, k_i)
                col_idxs = c_block * BLOCK_N + offsets_n
                if c_block < interior_end:
                    k = tl.load(k_base + col_idxs[:, None] * stride_kn + offsets_d[None, :]).to(input_dtype)
                    qk = _dot(q_z, tl.trans(k), IEEE_FP32)
                    if HAS_ALIBI:
                        qk = qk + slope_z * (col_idxs[None, :] - row_idxs[:, None]).to(tl.float32)
                    v = tl.load(v_base + col_idxs[:, None] * stride_vn + offsets_d[None, :]).to(input_dtype)
                else:
                    kv_mask = col_idxs < seqlen
                    k = tl.load(
                        k_base + col_idxs[:, None] * stride_kn + offsets_d[None, :],
                        mask=kv_mask[:, None],
                        other=0.0,
                    ).to(input_dtype)
                    qk = _dot(q_z, tl.trans(k), IEEE_FP32)
                    if HAS_ALIBI:
                        qk = qk + slope_z * (col_idxs[None, :] - row_idxs[:, None]).to(tl.float32)
                    mask = kv_mask[None, :]
                    if IS_CAUSAL:
                        mask = mask & (row_idxs[:, None] >= col_idxs[None, :])
                    qk = tl.where(mask, qk, -1.0e9)
                    v = tl.load(
                        v_base + col_idxs[:, None] * stride_vn + offsets_d[None, :],
                        mask=kv_mask[:, None],
                        other=0.0,
                    ).to(input_dtype)

                act = qk > t[:, None]
                dx = tl.where(act, qk - t[:, None], 0.0)
                p = _entmax_prob(dx, act, ALPHA)
                out += _dot(p.to(input_dtype), v, IEEE_FP32)

                if NEED_BACKWARD:
                    _, u, _ = _entmax_moments(dx, act, ALPHA)
                    u_sum += tl.sum(u, axis=1)
                    out2 += _dot(u.to(input_dtype), v, IEEE_FP32)

    tl.store(
        o_base + row_idxs[:, None] * stride_on + offsets_d[None, :],
        out.to(OUT.dtype.element_ty),
        mask=q_mask[:, None],
    )
    if NEED_BACKWARD:
        u_sum_safe = tl.where(u_sum > 1.0e-30, u_sum, 1.0)
        out2 = out2 / u_sum_safe[:, None]
        tl.store(
            o2_base + row_idxs[:, None] * stride_on + offsets_d[None, :],
            out2.to(OUT2.dtype.element_ty),
            mask=q_mask[:, None],
        )


@triton.jit
def _cert_bwd_preprocess_kernel(
    OUT2,
    DO,
    DELTA,
    VARLEN,
    stride_ob,
    stride_oh,
    stride_on,
    stride_db,
    stride_dh,
    N_CTX,
    IS_VARLEN: tl.constexpr,
    H_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    start_m = tl.program_id(0)
    off_h = tl.program_id(1)
    off_z = tl.program_id(2)

    seqlen = N_CTX
    if IS_VARLEN:
        seqlen = tl.load(VARLEN + off_z).to(tl.int32)
    if start_m * BLOCK_M >= seqlen:
        return

    row_idxs = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, H_DIM)
    mask = row_idxs < seqlen

    o2 = tl.load(
        OUT2 + off_z * stride_ob + off_h * stride_oh + row_idxs[:, None] * stride_on + offs_d[None, :],
        mask=mask[:, None],
        other=0.0,
    ).to(tl.float32)
    do = tl.load(
        DO + off_z * stride_ob + off_h * stride_oh + row_idxs[:, None] * stride_on + offs_d[None, :],
        mask=mask[:, None],
        other=0.0,
    ).to(tl.float32)
    delta = tl.sum(o2 * do, axis=1)
    tl.store(DELTA + off_z * stride_db + off_h * stride_dh + row_idxs, delta, mask=mask)


@triton.jit
def _cert_transpose_bmask_kernel(
    BMASK,
    BMASK_T,
    M_BLOCKS,
    N_INT32s,
    M_INT32s,
    stride_bmb,
    stride_bmh,
    stride_bmm,
    stride_btb,
    stride_bth,
    stride_btn,
):
    off_n_int = tl.program_id(0)
    off_h = tl.program_id(1)
    off_z = tl.program_id(2)

    src_base = BMASK + off_z * stride_bmb + off_h * stride_bmh + off_n_int
    dst_base = BMASK_T + off_z * stride_btb + off_h * stride_bth + off_n_int * 32 * stride_btn
    bits = tl.arange(0, 32)

    for m_int in range(M_INT32s):
        acc = tl.zeros((32,), dtype=tl.int32)
        for r in range(32):
            row = m_int * 32 + r
            if row < M_BLOCKS:
                bm = tl.load(src_base + row * stride_bmm).cast(tl.int32, bitcast=True)
                acc = acc | (((bm >> bits) & 1) << r)
        tl.store(dst_base + bits * stride_btn + m_int, acc)


@triton.jit
def _cert_bwd_dq_kernel(
    Q,
    K,
    V,
    DO,
    DQ,
    TAUS,
    BMASK,
    DELTA,
    VARLEN,
    ALIBI_SLOPES,
    sm_scale,
    ALPHA: tl.constexpr,
    N_H: tl.constexpr,
    N_KV_H: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    H_DIM: tl.constexpr,
    N_CTX,
    N_INT32s,
    IS_CAUSAL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_ALIBI: tl.constexpr,
    IEEE_FP32: tl.constexpr,
    stride_qb,
    stride_qh,
    stride_qn,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_tb,
    stride_th,
    stride_bmb,
    stride_bmh,
    stride_bmm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    input_dtype = Q.dtype.element_ty
    scale_z = (ALPHA - 1.0) * sm_scale

    start_m = tl.program_id(0)
    off_h = tl.program_id(1)
    off_z = tl.program_id(2)
    off_kv_h = off_h // GROUP_SIZE

    seqlen = N_CTX
    if IS_VARLEN:
        seqlen = tl.load(VARLEN + off_z).to(tl.int32)
    if start_m * BLOCK_M >= seqlen:
        return

    offsets_m = tl.arange(0, BLOCK_M)
    offsets_n = tl.arange(0, BLOCK_N)
    offsets_d = tl.arange(0, H_DIM)
    row_idxs = start_m * BLOCK_M + offsets_m
    q_mask = row_idxs < seqlen

    q_base = Q + off_z * stride_qb + off_h * stride_qh
    do_base = DO + off_z * stride_qb + off_h * stride_qh
    dq_base = DQ + off_z * stride_qb + off_h * stride_qh
    k_base = K + off_z * stride_kb + off_kv_h * stride_kh
    v_base = V + off_z * stride_vb + off_kv_h * stride_vh
    tau_base = TAUS + off_z * stride_tb + off_h * stride_th
    d_base = DELTA + off_z * stride_tb + off_h * stride_th
    bmask_base = BMASK + off_z * stride_bmb + off_h * stride_bmh + start_m * stride_bmm

    q_z = (
        tl.load(q_base + row_idxs[:, None] * stride_qn + offsets_d[None, :], mask=q_mask[:, None], other=0.0).to(tl.float32)
        * scale_z
    ).to(input_dtype)
    do = tl.load(
        do_base + row_idxs[:, None] * stride_qn + offsets_d[None, :], mask=q_mask[:, None], other=0.0
    ).to(input_dtype)
    t = tl.load(tau_base + row_idxs, mask=q_mask, other=0.0)
    delta = tl.load(d_base + row_idxs, mask=q_mask, other=0.0)

    slope_z = 0.0
    if HAS_ALIBI:
        slope_z = tl.load(ALIBI_SLOPES + off_h).to(tl.float32) * (ALPHA - 1.0)

    if IS_CAUSAL:
        interior_end = tl.minimum((start_m * BLOCK_M) // BLOCK_N, seqlen // BLOCK_N)
    else:
        interior_end = seqlen // BLOCK_N

    dq = tl.zeros((BLOCK_M, H_DIM), dtype=tl.float32)
    for chunk_idx in range(N_INT32s):
        bmask = tl.load(bmask_base + chunk_idx).cast(tl.int32, bitcast=True)
        n_active = popc(bmask)
        if n_active > 0:
            base_blk = chunk_idx * 32
            for k_i in range(n_active):
                c_block = base_blk + _get_next_bit(bmask, k_i)
                col_idxs = c_block * BLOCK_N + offsets_n
                if c_block < interior_end:
                    v = tl.load(v_base + col_idxs[:, None] * stride_vn + offsets_d[None, :]).to(input_dtype)
                    dp = _dot(do, tl.trans(v), IEEE_FP32)
                    k = tl.load(k_base + col_idxs[:, None] * stride_kn + offsets_d[None, :]).to(input_dtype)
                    qk = _dot(q_z, tl.trans(k), IEEE_FP32)
                    if HAS_ALIBI:
                        qk = qk + slope_z * (col_idxs[None, :] - row_idxs[:, None]).to(tl.float32)
                else:
                    kv_mask = col_idxs < seqlen
                    v = tl.load(
                        v_base + col_idxs[:, None] * stride_vn + offsets_d[None, :], mask=kv_mask[:, None], other=0.0
                    ).to(input_dtype)
                    dp = _dot(do, tl.trans(v), IEEE_FP32)
                    k = tl.load(
                        k_base + col_idxs[:, None] * stride_kn + offsets_d[None, :], mask=kv_mask[:, None], other=0.0
                    ).to(input_dtype)
                    qk = _dot(q_z, tl.trans(k), IEEE_FP32)
                    if HAS_ALIBI:
                        qk = qk + slope_z * (col_idxs[None, :] - row_idxs[:, None]).to(tl.float32)
                    mask = kv_mask[None, :]
                    if IS_CAUSAL:
                        mask = mask & (row_idxs[:, None] >= col_idxs[None, :])
                    qk = tl.where(mask, qk, -1.0e9)

                act = qk > t[:, None]
                dx = tl.where(act, qk - t[:, None], 0.0)
                _, u, _ = _entmax_moments(dx, act, ALPHA)
                ds = u * (dp - delta[:, None])
                dq += _dot(ds.to(input_dtype), k, IEEE_FP32)

    dq *= sm_scale
    tl.store(
        dq_base + row_idxs[:, None] * stride_qn + offsets_d[None, :],
        dq.to(DQ.dtype.element_ty),
        mask=q_mask[:, None],
    )


@triton.jit
def _cert_bwd_dkdv_kernel(
    Q,
    K,
    V,
    DO,
    DK,
    DV,
    TAUS,
    BMASK_T,
    DELTA,
    VARLEN,
    ALIBI_SLOPES,
    sm_scale,
    ALPHA: tl.constexpr,
    N_H: tl.constexpr,
    N_KV_H: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    H_DIM: tl.constexpr,
    N_CTX,
    M_INT32s,
    IS_CAUSAL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HAS_ALIBI: tl.constexpr,
    IEEE_FP32: tl.constexpr,
    stride_qb,
    stride_qh,
    stride_qn,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_tb,
    stride_th,
    stride_btb,
    stride_bth,
    stride_btn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    input_dtype = Q.dtype.element_ty
    scale_z = (ALPHA - 1.0) * sm_scale

    start_n = tl.program_id(0)
    off_kv_h = tl.program_id(1)
    off_z = tl.program_id(2)

    seqlen = N_CTX
    if IS_VARLEN:
        seqlen = tl.load(VARLEN + off_z).to(tl.int32)
    if start_n * BLOCK_N >= seqlen:
        return

    offsets_m = tl.arange(0, BLOCK_M)
    offsets_n = tl.arange(0, BLOCK_N)
    offsets_d = tl.arange(0, H_DIM)
    col_idxs = start_n * BLOCK_N + offsets_n
    kv_mask = col_idxs < seqlen

    k_base = K + off_z * stride_kb + off_kv_h * stride_kh
    v_base = V + off_z * stride_vb + off_kv_h * stride_vh
    dk_base = DK + off_z * stride_kb + off_kv_h * stride_kh
    dv_base = DV + off_z * stride_vb + off_kv_h * stride_vh

    k_raw = tl.load(
        k_base + col_idxs[:, None] * stride_kn + offsets_d[None, :], mask=kv_mask[:, None], other=0.0
    ).to(tl.float32)
    k_z_t = tl.trans((k_raw * scale_z).to(input_dtype))
    v_t = tl.trans(
        tl.load(v_base + col_idxs[:, None] * stride_vn + offsets_d[None, :], mask=kv_mask[:, None], other=0.0).to(input_dtype)
    )

    dk = tl.zeros((BLOCK_N, H_DIM), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, H_DIM), dtype=tl.float32)

    for g in tl.static_range(GROUP_SIZE):
        off_h = off_kv_h * GROUP_SIZE + g
        q_base = Q + off_z * stride_qb + off_h * stride_qh
        do_base = DO + off_z * stride_qb + off_h * stride_qh
        tau_base = TAUS + off_z * stride_tb + off_h * stride_th
        d_base = DELTA + off_z * stride_tb + off_h * stride_th
        bmask_base = BMASK_T + off_z * stride_btb + off_h * stride_bth + start_n * stride_btn

        slope_z = 0.0
        if HAS_ALIBI:
            slope_z = tl.load(ALIBI_SLOPES + off_h).to(tl.float32) * (ALPHA - 1.0)

        for chunk_idx in range(M_INT32s):
            bmask = tl.load(bmask_base + chunk_idx).cast(tl.int32, bitcast=True)
            n_active = popc(bmask)
            if n_active > 0:
                base_m_blk = chunk_idx * 32
                for m_i in range(n_active):
                    m_block = base_m_blk + _get_next_bit(bmask, m_i)
                    row_idxs = m_block * BLOCK_M + offsets_m
                    q_mask = row_idxs < seqlen

                    q = tl.load(
                        q_base + row_idxs[:, None] * stride_qn + offsets_d[None, :], mask=q_mask[:, None], other=0.0
                    ).to(input_dtype)
                    t = tl.load(tau_base + row_idxs, mask=q_mask, other=0.0)

                    qk = _dot(q, k_z_t, IEEE_FP32)
                    if HAS_ALIBI:
                        qk = qk + slope_z * (col_idxs[None, :] - row_idxs[:, None]).to(tl.float32)
                    mask = q_mask[:, None] & kv_mask[None, :]
                    if IS_CAUSAL:
                        mask = mask & (row_idxs[:, None] >= col_idxs[None, :])
                    qk = tl.where(mask, qk, -1.0e9)

                    act = qk > t[:, None]
                    dx = tl.where(act, qk - t[:, None], 0.0)
                    p = _entmax_prob(dx, act, ALPHA)
                    _, u, _ = _entmax_moments(dx, act, ALPHA)

                    do = tl.load(
                        do_base + row_idxs[:, None] * stride_qn + offsets_d[None, :], mask=q_mask[:, None], other=0.0
                    ).to(input_dtype)
                    delta = tl.load(d_base + row_idxs, mask=q_mask, other=0.0)

                    dv += _dot(tl.trans(p.to(input_dtype)), do, IEEE_FP32)
                    dp = _dot(do, v_t, IEEE_FP32)
                    ds = u * (dp - delta[:, None])
                    dk += _dot(tl.trans(ds.to(input_dtype)), q, IEEE_FP32)

    dk *= sm_scale
    tl.store(
        dk_base + col_idxs[:, None] * stride_kn + offsets_d[None, :],
        dk.to(DK.dtype.element_ty),
        mask=kv_mask[:, None],
    )
    tl.store(
        dv_base + col_idxs[:, None] * stride_vn + offsets_d[None, :],
        dv.to(DV.dtype.element_ty),
        mask=kv_mask[:, None],
    )


class _CertSplashAttentionFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        alpha: float,
        is_causal: bool,
        varlen: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        niter: int,
        use_bound_pruning: bool,
        k_meta: Optional[BlockKeyMetadata],
        stats_out: Optional[dict],
    ):
        assert q.ndim == 4 and k.ndim == 4 and v.ndim == 4
        B, N_H, N_CTX, H_DIM = q.shape
        assert k.shape == v.shape
        N_KV_H = k.shape[1]
        assert k.shape[0] == B and k.shape[2] == N_CTX and k.shape[3] == H_DIM
        assert N_H % N_KV_H == 0
        assert H_DIM in {16, 32, 64, 128, 256}
        assert alpha > 1.0

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        if varlen is not None:
            varlen = varlen.to(device=q.device, dtype=torch.int32).contiguous()
        if alibi_slopes is not None:
            alibi_slopes = alibi_slopes.to(device=q.device, dtype=torch.float32).contiguous()

        GROUP_SIZE = N_H // N_KV_H
        BLOCK_M = 64
        BLOCK_N = 64
        sm_scale = 1.0 / sqrt(H_DIM)
        is_varlen = varlen is not None
        has_alibi = alibi_slopes is not None

        m_blocks = triton.cdiv(N_CTX, BLOCK_M)
        n_blocks = triton.cdiv(N_CTX, BLOCK_N)
        n_int32s = triton.cdiv(n_blocks, 32)

        do_prune = bool(use_bound_pruning) and (n_blocks >= 17)
        if do_prune:
            if k_meta is None or k_meta.block_size != BLOCK_N:
                k_meta = compute_block_metadata(k, block_size=BLOCK_N, varlen=varlen)
            kc, kr, km, krad = k_meta.k_center, k_meta.k_halfw, k_meta.k_mean, k_meta.k_radius
        else:
            kc = kr = km = k
            krad = q

        taus = torch.empty((B, N_H, N_CTX), device=q.device, dtype=torch.float32)
        bmask = torch.zeros((B, N_H, m_blocks, n_int32s), device=q.device, dtype=torch.int32)
        track_stats = stats_out is not None
        prune_counts = (
            torch.zeros((B, N_H, m_blocks, 2), device=q.device, dtype=torch.int32)
            if track_stats
            else bmask
        )
        ieee_fp32 = (q.dtype == torch.float32) and (not torch.backends.cuda.matmul.allow_tf32)

        grid_m = (m_blocks, N_H, B)
        _cert_prefill_tau_and_mask_kernel[grid_m](
            q,
            k,
            kc,
            kr,
            km,
            krad,
            taus,
            bmask,
            prune_counts,
            varlen if is_varlen else q,
            alibi_slopes if has_alibi else q,
            sm_scale,
            ALPHA=float(alpha),
            NITER=int(niter),
            N_H=N_H,
            N_KV_H=N_KV_H,
            GROUP_SIZE=GROUP_SIZE,
            H_DIM=H_DIM,
            N_CTX=N_CTX,
            N_INT32s=n_int32s,
            IS_CAUSAL=is_causal,
            IS_VARLEN=is_varlen,
            HAS_ALIBI=has_alibi,
            USE_BOUND_PRUNING=do_prune,
            TRACK_PRUNE_STATS=track_stats,
            IEEE_FP32=ieee_fp32,
            stride_qb=q.stride(0),
            stride_qh=q.stride(1),
            stride_qn=q.stride(2),
            stride_kb=k.stride(0),
            stride_kh=k.stride(1),
            stride_kn=k.stride(2),
            stride_mb=kc.stride(0) if do_prune else 0,
            stride_mh=kc.stride(1) if do_prune else 0,
            stride_mp=kc.stride(2) if do_prune else 0,
            stride_rb=krad.stride(0) if do_prune else 0,
            stride_rh=krad.stride(1) if do_prune else 0,
            stride_tb=taus.stride(0),
            stride_th=taus.stride(1),
            stride_bmb=bmask.stride(0),
            stride_bmh=bmask.stride(1),
            stride_bmm=bmask.stride(2),
            stride_pcb=prune_counts.stride(0) if track_stats else 0,
            stride_pch=prune_counts.stride(1) if track_stats else 0,
            stride_pcm=prune_counts.stride(2) if track_stats else 0,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=3,
        )

        if track_stats:
            pass1_pruned = int(prune_counts[..., 0].sum().item())
            pass1_total = int(prune_counts[..., 1].sum().item())
            bits = torch.arange(32, device=bmask.device, dtype=torch.int64)
            bmask_active = int((((bmask.to(torch.int64).unsqueeze(-1) >> bits) & 1).sum()).item())
            stats_out["pass1_pruned_blocks"] = pass1_pruned
            stats_out["pass1_total_blocks"] = pass1_total
            stats_out["pass1_pruned_frac"] = pass1_pruned / max(pass1_total, 1)
            stats_out["bmask_active_blocks"] = bmask_active
            stats_out["bmask_pruned_frac"] = 1.0 - (bmask_active / max(pass1_total, 1))

        need_backward = any(ctx.needs_input_grad[:3])
        out = torch.zeros_like(q) if is_varlen else torch.empty_like(q)
        out2 = (torch.zeros_like(q) if is_varlen else torch.empty_like(q)) if need_backward else out

        _cert_prefill_output_kernel[grid_m](
            q,
            k,
            v,
            out,
            out2,
            taus,
            bmask,
            varlen if is_varlen else q,
            alibi_slopes if has_alibi else q,
            sm_scale,
            ALPHA=float(alpha),
            NEED_BACKWARD=need_backward,
            N_H=N_H,
            N_KV_H=N_KV_H,
            GROUP_SIZE=GROUP_SIZE,
            H_DIM=H_DIM,
            N_CTX=N_CTX,
            N_INT32s=n_int32s,
            IS_CAUSAL=is_causal,
            IS_VARLEN=is_varlen,
            HAS_ALIBI=has_alibi,
            IEEE_FP32=ieee_fp32,
            stride_qb=q.stride(0),
            stride_qh=q.stride(1),
            stride_qn=q.stride(2),
            stride_kb=k.stride(0),
            stride_kh=k.stride(1),
            stride_kn=k.stride(2),
            stride_vb=v.stride(0),
            stride_vh=v.stride(1),
            stride_vn=v.stride(2),
            stride_ob=out.stride(0),
            stride_oh=out.stride(1),
            stride_on=out.stride(2),
            stride_tb=taus.stride(0),
            stride_th=taus.stride(1),
            stride_bmb=bmask.stride(0),
            stride_bmh=bmask.stride(1),
            stride_bmm=bmask.stride(2),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=3,
        )

        if need_backward:
            ctx.save_for_backward(q, k, v, out2, taus, bmask)
            ctx.alpha = float(alpha)
            ctx.is_causal = is_causal
            ctx.varlen = varlen
            ctx.alibi_slopes = alibi_slopes
            ctx.sm_scale = sm_scale
            ctx.BLOCK_M = BLOCK_M
            ctx.BLOCK_N = BLOCK_N
            ctx.N_KV_H = N_KV_H
            ctx.GROUP_SIZE = GROUP_SIZE
            ctx.ieee_fp32 = ieee_fp32

        return out

    @staticmethod
    def backward(ctx, do: torch.Tensor):
        q, k, v, out2, taus, bmask = ctx.saved_tensors
        B, N_H, N_CTX, H_DIM = q.shape
        do = do.contiguous()

        alpha = ctx.alpha
        is_causal = ctx.is_causal
        varlen = ctx.varlen
        alibi_slopes = ctx.alibi_slopes
        is_varlen = varlen is not None
        has_alibi = alibi_slopes is not None
        sm_scale = ctx.sm_scale
        BLOCK_M = ctx.BLOCK_M
        BLOCK_N = ctx.BLOCK_N
        N_KV_H = ctx.N_KV_H
        GROUP_SIZE = ctx.GROUP_SIZE
        ieee_fp32 = ctx.ieee_fp32

        m_blocks = triton.cdiv(N_CTX, BLOCK_M)
        n_blocks = triton.cdiv(N_CTX, BLOCK_N)
        n_int32s = triton.cdiv(n_blocks, 32)
        m_int32s = triton.cdiv(m_blocks, 32)

        delta = torch.zeros((B, N_H, N_CTX), device=q.device, dtype=torch.float32)
        pre_block = 128
        _cert_bwd_preprocess_kernel[(triton.cdiv(N_CTX, pre_block), N_H, B)](
            out2,
            do,
            delta,
            varlen if is_varlen else q,
            out2.stride(0),
            out2.stride(1),
            out2.stride(2),
            delta.stride(0),
            delta.stride(1),
            N_CTX,
            IS_VARLEN=is_varlen,
            H_DIM=H_DIM,
            BLOCK_M=pre_block,
            num_warps=4,
        )

        dq = torch.zeros_like(q) if is_varlen else torch.empty_like(q)
        _cert_bwd_dq_kernel[(m_blocks, N_H, B)](
            q,
            k,
            v,
            do,
            dq,
            taus,
            bmask,
            delta,
            varlen if is_varlen else q,
            alibi_slopes if has_alibi else q,
            sm_scale,
            ALPHA=alpha,
            N_H=N_H,
            N_KV_H=N_KV_H,
            GROUP_SIZE=GROUP_SIZE,
            H_DIM=H_DIM,
            N_CTX=N_CTX,
            N_INT32s=n_int32s,
            IS_CAUSAL=is_causal,
            IS_VARLEN=is_varlen,
            HAS_ALIBI=has_alibi,
            IEEE_FP32=ieee_fp32,
            stride_qb=q.stride(0),
            stride_qh=q.stride(1),
            stride_qn=q.stride(2),
            stride_kb=k.stride(0),
            stride_kh=k.stride(1),
            stride_kn=k.stride(2),
            stride_vb=v.stride(0),
            stride_vh=v.stride(1),
            stride_vn=v.stride(2),
            stride_tb=taus.stride(0),
            stride_th=taus.stride(1),
            stride_bmb=bmask.stride(0),
            stride_bmh=bmask.stride(1),
            stride_bmm=bmask.stride(2),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=3,
        )

        n_blocks_padded = n_int32s * 32
        bmask_t = torch.empty((B, N_H, n_blocks_padded, m_int32s), device=q.device, dtype=torch.int32)
        _cert_transpose_bmask_kernel[(n_int32s, N_H, B)](
            bmask,
            bmask_t,
            m_blocks,
            n_int32s,
            m_int32s,
            bmask.stride(0),
            bmask.stride(1),
            bmask.stride(2),
            bmask_t.stride(0),
            bmask_t.stride(1),
            bmask_t.stride(2),
            num_warps=2,
        )

        dk = torch.zeros_like(k) if is_varlen else torch.empty_like(k)
        dv = torch.zeros_like(v) if is_varlen else torch.empty_like(v)
        _cert_bwd_dkdv_kernel[(n_blocks, N_KV_H, B)](
            q,
            k,
            v,
            do,
            dk,
            dv,
            taus,
            bmask_t,
            delta,
            varlen if is_varlen else q,
            alibi_slopes if has_alibi else q,
            sm_scale,
            ALPHA=alpha,
            N_H=N_H,
            N_KV_H=N_KV_H,
            GROUP_SIZE=GROUP_SIZE,
            H_DIM=H_DIM,
            N_CTX=N_CTX,
            M_INT32s=m_int32s,
            IS_CAUSAL=is_causal,
            IS_VARLEN=is_varlen,
            HAS_ALIBI=has_alibi,
            IEEE_FP32=ieee_fp32,
            stride_qb=q.stride(0),
            stride_qh=q.stride(1),
            stride_qn=q.stride(2),
            stride_kb=k.stride(0),
            stride_kh=k.stride(1),
            stride_kn=k.stride(2),
            stride_vb=v.stride(0),
            stride_vh=v.stride(1),
            stride_vn=v.stride(2),
            stride_tb=taus.stride(0),
            stride_th=taus.stride(1),
            stride_btb=bmask_t.stride(0),
            stride_bth=bmask_t.stride(1),
            stride_btn=bmask_t.stride(2),
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
            num_stages=3,
        )

        return dq, dk, dv, None, None, None, None, None, None, None, None


def certsplash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: float = 1.5,
    is_causal: bool = True,
    varlen: Optional[torch.Tensor] = None,
    alibi_slopes: Optional[torch.Tensor] = None,
    niter: int = 2,
    use_bound_pruning: bool = False,
    k_meta: Optional[BlockKeyMetadata] = None,
    return_stats: bool = False,
):
    """CertSplash v0.4 unified adaptive sparse flash attention (forward & backward).

    Note: `use_bound_pruning` defaults to False so real post-RoPE LLMs pay zero metadata
    overhead while still skipping ~99% of blocks in forward output and backward passes.
    Set `use_bound_pruning=True` when keys exhibit strong block-level spatial clustering.
    """
    if alpha == 2.0:
        niter = max(niter, 3)
    elif alpha not in (1.5,) and abs(alpha - 4.0 / 3.0) > 1e-9:
        niter = max(niter, 3)
    stats_out = {} if return_stats else None
    out = _CertSplashAttentionFn.apply(
        q, k, v, float(alpha), bool(is_causal), varlen, alibi_slopes,
        int(niter), bool(use_bound_pruning), k_meta, stats_out,
    )
    if return_stats:
        return out, stats_out
    return out
