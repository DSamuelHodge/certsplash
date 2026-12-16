"""Fused O(N*D) per-block key metadata kernels for exact Box ∩ Sphere upper bounds.

For each key block B_j of size BLOCK_N:
  - Box center:    c_j = 0.5 * (k_min + k_max)
  - Box halfwidth: r_j = 0.5 * (k_max - k_min) >= 0
  - Mean:          mu_j = mean_{i in B_j}(k_i)
  - Std:           std_j = std_{i in B_j}(k_i)
  - Sphere radius: R_j = max_{i in B_j} ||k_i - mu_j||_2

Key algebraic identity for Tensor-Core Box upper bound:
    sum_d max(q_d * k_min_d, q_d * k_max_d) == q @ c_j + |q| @ r_j
which executes as two pure Tensor-Core GEMMs at 1/BLOCK_N the cost of Q @ K^T!
Combined with the Cauchy-Schwarz Sphere bound:
    U_sphere(q, B_j) = q @ mu_j + ||q||_2 * R_j
the tightened upper bound U(q, B_j) = min(U_box, U_sphere) is provably >= max_{i in B_j} q @ k_i.
"""

import math
from dataclasses import dataclass
from typing import Optional

import torch
import triton
import triton.language as tl


@dataclass
class BlockKeyMetadata:
    """Per-block key statistics for exact bound-pruned prefill/training."""

    k_center: torch.Tensor  # (B, H_kv, n_blocks, D) in K dtype
    k_halfw: torch.Tensor   # (B, H_kv, n_blocks, D) in K dtype
    k_mean: torch.Tensor    # (B, H_kv, n_blocks, D) in K dtype
    k_radius: torch.Tensor  # (B, H_kv, n_blocks) in fp32
    block_size: int


@triton.jit
def _block_metadata_kernel(
    K,
    K_CENTER,
    K_HALFW,
    K_MEAN,
    K_RADIUS,
    VARLEN,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_kd,
    stride_mb,
    stride_mh,
    stride_mp,
    stride_md,
    stride_rb,
    stride_rh,
    N_CTX,
    IS_VARLEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    blk = tl.program_id(0)
    h = tl.program_id(1)
    b = tl.program_id(2)

    seqlen = N_CTX
    if IS_VARLEN:
        seqlen = tl.load(VARLEN + b).to(tl.int32)

    start_n = blk * BLOCK_N
    offs_n = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    valid = offs_n < seqlen

    k_ptrs = (
        K
        + b * stride_kb
        + h * stride_kh
        + offs_n[:, None] * stride_kn
        + offs_d[None, :] * stride_kd
    )
    k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)

    valid_count = tl.sum(valid.to(tl.float32), axis=0)
    out_meta = b * stride_mb + h * stride_mh + blk * stride_mp + offs_d * stride_md
    out_rad = b * stride_rb + h * stride_rh + blk

    if valid_count <= 0.0:
        zeros = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        tl.store(K_CENTER + out_meta, zeros.to(K_CENTER.dtype.element_ty))
        tl.store(K_HALFW + out_meta, zeros.to(K_HALFW.dtype.element_ty))
        tl.store(K_MEAN + out_meta, zeros.to(K_MEAN.dtype.element_ty))
        tl.store(K_RADIUS + out_rad, 0.0)
        return

    k_for_min = tl.where(valid[:, None], k, float("inf"))
    k_for_max = tl.where(valid[:, None], k, -float("inf"))
    k_min = tl.min(k_for_min, axis=0)
    k_max = tl.max(k_for_max, axis=0)

    k_center = 0.5 * (k_min + k_max)
    # Small upward padding in fp16/bf16 rounding ensures the box bound remains strictly sound.
    k_halfw = 0.5 * (k_max - k_min) * 1.002 + 1.0e-4

    k_mean = tl.sum(k, axis=0) / valid_count
    diff = tl.where(valid[:, None], k - k_mean[None, :], 0.0)
    dist2 = tl.sum(diff * diff, axis=1)
    k_rad = tl.sqrt(tl.max(dist2, axis=0)) * 1.002 + 1.0e-4

    tl.store(K_CENTER + out_meta, k_center.to(K_CENTER.dtype.element_ty))
    tl.store(K_HALFW + out_meta, k_halfw.to(K_HALFW.dtype.element_ty))
    tl.store(K_MEAN + out_meta, k_mean.to(K_MEAN.dtype.element_ty))
    tl.store(K_RADIUS + out_rad, k_rad)


def compute_block_metadata(
    k: torch.Tensor,
    block_size: int = 64,
    varlen: Optional[torch.Tensor] = None,
) -> BlockKeyMetadata:
    """Compute per-block Box (center/halfwidth) and Sphere (mean/radius) metadata for K.

    Args:
        k: Key tensor of shape (B, H_kv, N, D).
        block_size: Key block size (must match prefill BLOCK_N, e.g., 64).
        varlen: Optional (B,) int32 sequence lengths.
    """
    assert k.ndim == 4, f"Expected 4D key tensor (B, H_kv, N, D), got {tuple(k.shape)}"
    B, H_kv, N, D = k.shape
    n_blocks = triton.cdiv(N, block_size)

    k_center = torch.empty((B, H_kv, n_blocks, D), device=k.device, dtype=k.dtype)
    k_halfw = torch.empty((B, H_kv, n_blocks, D), device=k.device, dtype=k.dtype)
    k_mean = torch.empty((B, H_kv, n_blocks, D), device=k.device, dtype=k.dtype)
    k_radius = torch.empty((B, H_kv, n_blocks), device=k.device, dtype=torch.float32)

    is_varlen = varlen is not None
    grid = (n_blocks, H_kv, B)
    _block_metadata_kernel[grid](
        k,
        k_center,
        k_halfw,
        k_mean,
        k_radius,
        varlen if is_varlen else k,
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        k_center.stride(0),
        k_center.stride(1),
        k_center.stride(2),
        k_center.stride(3),
        k_radius.stride(0),
        k_radius.stride(1),
        N,
        IS_VARLEN=is_varlen,
        BLOCK_N=block_size,
        HEAD_DIM=D,
        num_warps=4,
    )
    return BlockKeyMetadata(
        k_center=k_center,
        k_halfw=k_halfw,
        k_mean=k_mean,
        k_radius=k_radius,
        block_size=block_size,
    )


@triton.jit
def _paged_metadata_refresh_kernel(
    K_CACHE,
    PHYS_BLOCKS,
    K_CENTER,
    K_HALFW,
    K_MEAN,
    K_STD,
    K_RADIUS,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_mb,
    stride_mh,
    stride_md,
    stride_rb,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Refresh all page stats (Box center/halfw + Gaussian mean/std + Sphere radius) in 1 launch."""
    idx = tl.program_id(0)
    h = tl.program_id(1)
    phys = tl.load(PHYS_BLOCKS + idx).to(tl.int64)

    offs_t = tl.arange(0, PAGE_SIZE)
    offs_d = tl.arange(0, HEAD_DIM)
    k_ptrs = (
        K_CACHE
        + phys * stride_kb
        + offs_t[:, None] * stride_kt
        + h * stride_kh
        + offs_d[None, :] * stride_kd
    )
    k = tl.load(k_ptrs).to(tl.float32)

    k_min = tl.min(k, axis=0)
    k_max = tl.max(k, axis=0)
    k_center = 0.5 * (k_min + k_max)
    k_halfw = 0.5 * (k_max - k_min) * 1.002 + 1.0e-4

    k_mean = tl.sum(k, axis=0) / PAGE_SIZE
    diff = k - k_mean[None, :]
    k_var = tl.sum(diff * diff, axis=0) / PAGE_SIZE
    k_std = tl.sqrt(tl.maximum(k_var, 0.0))
    dist2 = tl.sum(diff * diff, axis=1)
    k_rad = tl.sqrt(tl.max(dist2, axis=0)) * 1.002 + 1.0e-4

    out_m = phys * stride_mb + h * stride_mh + offs_d * stride_md
    tl.store(K_CENTER + out_m, k_center.to(K_CENTER.dtype.element_ty))
    tl.store(K_HALFW + out_m, k_halfw.to(K_HALFW.dtype.element_ty))
    tl.store(K_MEAN + out_m, k_mean.to(K_MEAN.dtype.element_ty))
    tl.store(K_STD + out_m, k_std.to(K_STD.dtype.element_ty))
    tl.store(K_RADIUS + phys * stride_rb + h, k_rad)


def refresh_paged_metadata(
    k_cache: torch.Tensor,
    phys_blocks: torch.Tensor,
    k_center: torch.Tensor,
    k_halfw: torch.Tensor,
    k_mean: torch.Tensor,
    k_std: torch.Tensor,
    k_radius: torch.Tensor,
) -> None:
    """Update Box + Gaussian + Sphere metadata for completed physical KV pages in ONE kernel launch."""
    if phys_blocks.numel() == 0:
        return
    _, page_size, n_kv_heads, head_dim = k_cache.shape
    grid = (phys_blocks.numel(), n_kv_heads)
    _paged_metadata_refresh_kernel[grid](
        k_cache,
        phys_blocks.contiguous(),
        k_center,
        k_halfw,
        k_mean,
        k_std,
        k_radius,
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        k_center.stride(0),
        k_center.stride(1),
        k_center.stride(2),
        k_radius.stride(0),
        PAGE_SIZE=page_size,
        HEAD_DIM=head_dim,
        num_warps=4,
    )


@triton.jit
def _paged_append_and_refresh_kernel(
    K_NEW,
    V_NEW,
    K_ROT_NEW,
    K_CACHE,
    V_CACHE,
    K_Q8,
    K_QSCALE,
    K_QRES,
    K_QNORM,
    BLOCK_TABLE,
    SEQ_LENS,
    OVERFLOW_FLAG,
    K_CENTER,
    K_HALFW,
    K_MEAN,
    K_STD,
    K_RADIUS,
    max_cap_tokens,
    stride_knb,
    stride_knh,
    stride_vnb,
    stride_vnh,
    stride_krb,
    stride_krh,
    stride_kb,
    stride_kt,
    stride_kh,
    stride_kd,
    stride_vb,
    stride_vt,
    stride_vh,
    stride_vd,
    stride_q8b,
    stride_q8h,
    stride_q8t,
    stride_q8d,
    stride_qsb,
    stride_qsh,
    stride_btb,
    stride_mb,
    stride_mh,
    stride_md,
    stride_rb,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    UPDATE_METADATA: tl.constexpr,
    SHARED_KV: tl.constexpr,
    QUANTIZE_K: tl.constexpr,
):
    """Zero-sync fixed-grid (B, H_kv) fused append + overflow guard + conditional metadata refresh.

    If `seq_lens[b] >= max_cap_tokens`, drops the write safely and sets `OVERFLOW_FLAG[0] = 1`.
    Otherwise writes (k_new, v_new) into the paged KV cache and, when `tok_idx == PAGE_SIZE - 1`,
    refreshes that completed page's Box/Gaussian/Sphere metadata in the same CTA.
    """
    b = tl.program_id(0)
    h = tl.program_id(1)
    cur_len = tl.load(SEQ_LENS + b).to(tl.int32)
    if cur_len >= max_cap_tokens:
        if h == 0:
            tl.store(OVERFLOW_FLAG, 1)
        return

    page_idx = cur_len // PAGE_SIZE
    tok_idx = cur_len - page_idx * PAGE_SIZE
    phys = tl.load(BLOCK_TABLE + b * stride_btb + page_idx).to(tl.int64)

    offs_d = tl.arange(0, HEAD_DIM)
    k_val = tl.load(K_NEW + b * stride_knb + h * stride_knh + offs_d)
    tl.store(
        K_CACHE + phys * stride_kb + tok_idx * stride_kt + h * stride_kh + offs_d * stride_kd,
        k_val,
    )
    if not SHARED_KV:
        v_val = tl.load(V_NEW + b * stride_vnb + h * stride_vnh + offs_d)
        tl.store(
            V_CACHE + phys * stride_vb + tok_idx * stride_vt + h * stride_vh + offs_d * stride_vd,
            v_val,
        )

    if QUANTIZE_K:
        kf = tl.load(K_ROT_NEW + b * stride_krb + h * stride_krh + offs_d).to(tl.float32)
        amax = tl.max(tl.abs(kf), axis=0)
        has_nz = amax > 0.0
        scale = tl.where(has_nz, amax * (1.0 / 127.0), 0.0)
        inv_scale = tl.where(has_nz, 127.0 / tl.maximum(amax, 1.0e-30), 0.0)
        q_f = tl.minimum(tl.maximum(tl.floor(kf * inv_scale + 0.5), -127.0), 127.0)
        q_i8 = q_f.to(tl.int8)
        scale_h = scale.to(K_QSCALE.dtype.element_ty)
        diff_q = kf - q_i8.to(tl.float32) * scale_h.to(tl.float32)
        res = tl.sqrt(tl.sum(diff_q * diff_q, axis=0)) * 1.005 + 2.0e-4
        knorm = tl.sqrt(tl.sum(kf * kf, axis=0)) * 1.002 + 1.0e-4
        tl.store(
            K_Q8 + phys * stride_q8b + h * stride_q8h + tok_idx * stride_q8t + offs_d * stride_q8d,
            q_i8,
        )
        tl.store(K_QSCALE + phys * stride_qsb + h * stride_qsh + tok_idx, scale_h)
        tl.store(K_QRES + phys * stride_qsb + h * stride_qsh + tok_idx, res.to(K_QRES.dtype.element_ty))
        tl.store(K_QNORM + phys * stride_qsb + h * stride_qsh + tok_idx, knorm.to(K_QNORM.dtype.element_ty))

    if UPDATE_METADATA and (tok_idx == (PAGE_SIZE - 1)):
        offs_t = tl.arange(0, PAGE_SIZE)
        k_ptrs = (
            K_CACHE
            + phys * stride_kb
            + offs_t[:, None] * stride_kt
            + h * stride_kh
            + offs_d[None, :] * stride_kd
        )
        k = tl.load(k_ptrs).to(tl.float32)

        k_min = tl.min(k, axis=0)
        k_max = tl.max(k, axis=0)
        k_center = 0.5 * (k_min + k_max)
        k_halfw = 0.5 * (k_max - k_min) * 1.002 + 1.0e-4

        k_mean = tl.sum(k, axis=0) / PAGE_SIZE
        diff = k - k_mean[None, :]
        k_var = tl.sum(diff * diff, axis=0) / PAGE_SIZE
        k_std = tl.sqrt(tl.maximum(k_var, 0.0))
        dist2 = tl.sum(diff * diff, axis=1)
        k_rad = tl.sqrt(tl.max(dist2, axis=0)) * 1.002 + 1.0e-4

        out_m = phys * stride_mb + h * stride_mh + offs_d * stride_md
        tl.store(K_CENTER + out_m, k_center.to(K_CENTER.dtype.element_ty))
        tl.store(K_HALFW + out_m, k_halfw.to(K_HALFW.dtype.element_ty))
        tl.store(K_MEAN + out_m, k_mean.to(K_MEAN.dtype.element_ty))
        tl.store(K_STD + out_m, k_std.to(K_STD.dtype.element_ty))
        tl.store(K_RADIUS + phys * stride_rb + h, k_rad)


def paged_append_and_refresh(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    overflow_flag: torch.Tensor,
    k_center: torch.Tensor,
    k_halfw: torch.Tensor,
    k_mean: torch.Tensor,
    k_std: torch.Tensor,
    k_radius: torch.Tensor,
    max_cap_tokens: int,
    *,
    update_metadata: bool = True,
    shared_kv: bool = False,
    k_q8: Optional[torch.Tensor] = None,
    k_qscale: Optional[torch.Tensor] = None,
    k_qres: Optional[torch.Tensor] = None,
    k_qnorm: Optional[torch.Tensor] = None,
    k_qmean: Optional[torch.Tensor] = None,
    h_sign: Optional[torch.Tensor] = None,
) -> None:
    """Zero-sync, overflow-safe, CUDA-Graphable fused append + conditional metadata refresh."""
    batch, n_kv_heads, _, head_dim = k_new.shape
    if batch == 0:
        return
    k3 = k_new[:, :, 0, :].contiguous()
    v3 = k3 if shared_kv else v_new[:, :, 0, :].contiguous()
    quantize_k = k_q8 is not None and k_qscale is not None and k_qres is not None and k_qnorm is not None
    if quantize_k and h_sign is not None:
        k_centered = k3.float() - k_qmean if k_qmean is not None else k3.float()
        k_rot3 = (torch.matmul(k_centered, h_sign.float()) * (1.0 / math.sqrt(head_dim))).contiguous()
    else:
        k_rot3 = k3
    q8_t = k_q8 if quantize_k else k_cache
    qs_t = k_qscale if quantize_k else k_radius
    qr_t = k_qres if quantize_k else k_radius
    qn_t = k_qnorm if quantize_k else k_radius
    page_size = k_cache.shape[1]
    grid = (batch, n_kv_heads)
    _paged_append_and_refresh_kernel[grid](
        k3,
        v3,
        k_rot3,
        k_cache,
        v_cache,
        q8_t,
        qs_t,
        qr_t,
        qn_t,
        block_table,
        seq_lens,
        overflow_flag,
        k_center,
        k_halfw,
        k_mean,
        k_std,
        k_radius,
        int(max_cap_tokens),
        k3.stride(0),
        k3.stride(1),
        v3.stride(0),
        v3.stride(1),
        k_rot3.stride(0),
        k_rot3.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        q8_t.stride(0),
        q8_t.stride(1),
        q8_t.stride(2),
        q8_t.stride(3),
        qs_t.stride(0),
        qs_t.stride(1) if quantize_k else 0,
        block_table.stride(0),
        k_center.stride(0),
        k_center.stride(1),
        k_center.stride(2),
        k_radius.stride(0),
        PAGE_SIZE=page_size,
        HEAD_DIM=head_dim,
        UPDATE_METADATA=bool(update_metadata),
        SHARED_KV=bool(shared_kv),
        QUANTIZE_K=bool(quantize_k),
        num_warps=4,
    )
