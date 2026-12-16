"""CertPagedKVCache: vLLM-compatible paged KV cache with unified fused Box + Gaussian + Sphere metadata.

Layout matches vLLM and EntmaxKV:
    kv          [2, num_blocks, page_size, H_kv, D]  (K = kv[0], V = kv[1])
    block_table [B, max_pages] int32                 logical -> physical
    seq_lens    [B] int32

Per-physical-block metadata (refreshed in 1 fused Triton kernel):
    k_center    [num_blocks, H_kv, D] cache dtype    0.5 * (k_min + k_max)
    k_halfw     [num_blocks, H_kv, D] cache dtype    0.5 * (k_max - k_min)
    k_mean      [num_blocks, H_kv, D] cache dtype    mean(k)
    k_std       [num_blocks, H_kv, D] cache dtype    std(k)
    k_radius    [num_blocks, H_kv]    fp32           max_i ||k_i - mean||_2
"""

import math
from typing import Optional, Sequence

import torch

from .metadata import paged_append_and_refresh, refresh_paged_metadata

DEFAULT_SLACK_PAGES = 64
_HADAMARD_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def get_hadamard_sign_matrix(dim: int, device: torch.device) -> torch.Tensor:
    """Return cached [dim, dim] float16 Sylvester Hadamard sign matrix (exact +/-1.0).

    Dividing by sqrt(dim) gives an exact orthogonal matrix H (H^T H = I) that spreads
    LLM channel outliers uniformly across all head dimensions prior to INT8 quantization.
    """
    if dim < 1 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Hadamard rotation requires power-of-two head_dim, got {dim}")
    key = (dim, device)
    h = _HADAMARD_CACHE.get(key)
    if h is None:
        m = torch.tensor([[1.0]], dtype=torch.float32)
        while m.shape[0] < dim:
            m = torch.cat([torch.cat([m, m], dim=1), torch.cat([m, -m], dim=1)], dim=0)
        h = m.to(device=device, dtype=torch.float16).contiguous()
        _HADAMARD_CACHE[key] = h
    return h


class CertPagedKVCache:
    """Paged KV cache with unified Box ∩ Sphere + Gaussian per-page metadata."""

    def __init__(
        self,
        page_size: int = 16,
        max_seq_len: Optional[int] = None,
        *,
        shared_kv: bool = False,
        quantize_k: bool = False,
    ):
        if page_size < 1 or (page_size & (page_size - 1)) != 0:
            raise ValueError("page_size must be a positive power of two")
        self.page_size = page_size
        self.requested_max_seq_len = max_seq_len
        self.shared_kv = bool(shared_kv)
        self.quantize_k = bool(quantize_k)
        self.kv: Optional[torch.Tensor] = None
        self.k_q8: Optional[torch.Tensor] = None
        self.k_qscale: Optional[torch.Tensor] = None
        self.k_qres: Optional[torch.Tensor] = None
        self.k_qnorm: Optional[torch.Tensor] = None
        self.k_qmean: Optional[torch.Tensor] = None
        self.block_table: Optional[torch.Tensor] = None
        self.seq_lens: Optional[torch.Tensor] = None
        self.k_center: Optional[torch.Tensor] = None
        self.k_halfw: Optional[torch.Tensor] = None
        self.k_mean: Optional[torch.Tensor] = None
        self.k_std: Optional[torch.Tensor] = None
        self.k_radius: Optional[torch.Tensor] = None
        self._seq_lens_host: list[int] = []
        self._row_base: Optional[torch.Tensor] = None
        self.overflow_flag: Optional[torch.Tensor] = None
        self._max_cap_t: Optional[torch.Tensor] = None
        self.workspaces: dict = {}

    @property
    def batch(self) -> int:
        return self.block_table.shape[0]

    @property
    def max_pages(self) -> int:
        return self.block_table.shape[1]

    @property
    def num_kv_heads(self) -> int:
        return self.kv.shape[3]

    @property
    def head_dim(self) -> int:
        return self.kv.shape[4]

    @property
    def seq_lens_host(self) -> tuple[int, ...]:
        return tuple(self._seq_lens_host)

    @property
    def max_seq_len(self) -> int:
        return max(self._seq_lens_host)

    @property
    def capacity_tokens(self) -> int:
        return self.max_pages * self.page_size

    @property
    def overflowed(self) -> bool:
        return self.overflow_flag is not None and int(self.overflow_flag.item()) != 0

    def sync_host(self, *, check_overflow: bool = True) -> tuple[int, ...]:
        """Synchronize host mirror `_seq_lens_host` from device `seq_lens` (call after CUDA-Graph replays).

        If `check_overflow=True` and any graph replay hit capacity, raises RuntimeError.
        """
        assert self.seq_lens is not None
        self._seq_lens_host = [int(x) for x in self.seq_lens.tolist()]
        if check_overflow and self.overflowed:
            raise RuntimeError(
                f"CertPagedKVCache overflowed capacity ({self.capacity_tokens} tokens) during CUDA-Graph replay; "
                "preallocate a larger max_seq_len before capture."
            )
        return tuple(self._seq_lens_host)

    @property
    def live_pages(self) -> int:
        return (self.max_seq_len + self.page_size - 1) // self.page_size

    @property
    def k_cache(self) -> torch.Tensor:
        return self.kv[0]

    @property
    def v_cache(self) -> torch.Tensor:
        return self.kv[0] if self.shared_kv else self.kv[1]

    def _allocate(self, batch: int, heads: int, dim: int, dtype: torch.dtype, device: torch.device, max_pages: int):
        ps = self.page_size
        num_blocks = batch * max_pages
        n_slots = 1 if self.shared_kv else 2
        self.kv = torch.zeros((n_slots, num_blocks, ps, heads, dim), dtype=dtype, device=device)
        rows = torch.arange(batch, device=device, dtype=torch.int32)
        cols = torch.arange(max_pages, device=device, dtype=torch.int32)
        self.block_table = (rows[:, None] * max_pages + cols[None, :]).contiguous()
        self._row_base = rows.to(torch.int64) * max_pages

        meta_shape = (num_blocks, heads, dim)
        self.k_center = torch.zeros(meta_shape, dtype=dtype, device=device)
        self.k_halfw = torch.zeros(meta_shape, dtype=dtype, device=device)
        self.k_mean = torch.zeros(meta_shape, dtype=dtype, device=device)
        self.k_std = torch.zeros(meta_shape, dtype=dtype, device=device)
        self.k_radius = torch.zeros((num_blocks, heads), dtype=torch.float32, device=device)
        if self.quantize_k:
            # Contiguous HND layout per page: 1 contiguous 2 KB burst for k_q8 and 32 B bursts for scale/res/norm
            self.k_q8 = torch.zeros((num_blocks, heads, ps, dim), dtype=torch.int8, device=device)
            self.k_qscale = torch.zeros((num_blocks, heads, ps), dtype=torch.float16, device=device)
            self.k_qres = torch.zeros((num_blocks, heads, ps), dtype=torch.float16, device=device)
            self.k_qnorm = torch.zeros((num_blocks, heads, ps), dtype=torch.float16, device=device)
            self.k_qmean = torch.zeros((batch, heads, dim), dtype=torch.float32, device=device)
        else:
            self.k_q8 = None
            self.k_qscale = None
            self.k_qres = None
            self.k_qnorm = None
            self.k_qmean = None
        self.overflow_flag = torch.zeros((1,), dtype=torch.int32, device=device)
        self._max_cap_t = torch.tensor(max_pages * ps, dtype=torch.int32, device=device)

    def _grow(self, needed_pages: int) -> None:
        old_pages = self.max_pages
        new_pages = max(needed_pages, old_pages + old_pages // 2)
        old = (
            self.kv,
            self.k_center,
            self.k_halfw,
            self.k_mean,
            self.k_std,
            self.k_radius,
            self.k_q8,
            self.k_qscale,
            self.k_qres,
            self.k_qnorm,
            self.k_qmean,
        )
        batch, heads, dim = self.batch, self.num_kv_heads, self.head_dim
        self._allocate(batch, heads, dim, self.kv.dtype, self.kv.device, new_pages)
        ps = self.page_size
        n_slots = 1 if self.shared_kv else 2
        self.kv.view(n_slots, batch, new_pages, ps, heads, dim)[:, :, :old_pages].copy_(
            old[0].view(n_slots, batch, old_pages, ps, heads, dim)
        )
        for dst, src in zip(
            (self.k_center, self.k_halfw, self.k_mean, self.k_std),
            old[1:5],
        ):
            dst.view(batch, new_pages, heads, dim)[:, :old_pages].copy_(
                src.view(batch, old_pages, heads, dim)
            )
        self.k_radius.view(batch, new_pages, heads)[:, :old_pages].copy_(
            old[5].view(batch, old_pages, heads)
        )
        if self.quantize_k and old[6] is not None:
            self.k_q8.view(batch, new_pages, heads, ps, dim)[:, :old_pages].copy_(
                old[6].view(batch, old_pages, heads, ps, dim)
            )
            self.k_qscale.view(batch, new_pages, heads, ps)[:, :old_pages].copy_(
                old[7].view(batch, old_pages, heads, ps)
            )
            self.k_qres.view(batch, new_pages, heads, ps)[:, :old_pages].copy_(
                old[8].view(batch, old_pages, heads, ps)
            )
            self.k_qnorm.view(batch, new_pages, heads, ps)[:, :old_pages].copy_(
                old[9].view(batch, old_pages, heads, ps)
            )
            if old[10] is not None:
                self.k_qmean.copy_(old[10])
        self.workspaces.clear()

    def initialize(
        self,
        k: torch.Tensor,
        v: Optional[torch.Tensor] = None,
        seq_lens: Optional[Sequence[int]] = None,
    ) -> None:
        """Load prefill K, V of shape [B, H_kv, S, D] (v optional when shared_kv=True) and build page metadata."""
        if self.shared_kv:
            assert k.ndim == 4
            srcs = (k,)
        else:
            assert v is not None and k.ndim == 4 and k.shape == v.shape
            srcs = (k, v)
        batch, heads, seq, dim = k.shape
        if seq_lens is None:
            lens = [seq] * batch
        else:
            lens = [int(x) for x in (seq_lens.tolist() if torch.is_tensor(seq_lens) else seq_lens)]
        ps = self.page_size
        pages = (seq + ps - 1) // ps
        needed = (max(lens) + 1 + ps - 1) // ps
        if self.requested_max_seq_len is not None:
            capacity = max(needed, (self.requested_max_seq_len + ps - 1) // ps)
        else:
            capacity = needed + DEFAULT_SLACK_PAGES
        capacity = max(capacity, pages)
        self._allocate(batch, heads, dim, k.dtype, k.device, capacity)
        self.workspaces.clear()

        positions = torch.arange(pages * ps, device=k.device)
        lens_dev = torch.tensor(lens, device=k.device, dtype=torch.int64)
        valid = positions[None, :] < lens_dev[:, None]
        n_slots = 1 if self.shared_kv else 2
        view = self.kv.view(n_slots, batch, capacity, ps, heads, dim)
        for idx, src in enumerate(srcs):
            padded = src.new_zeros((batch, pages * ps, heads, dim))
            padded[:, :seq] = src.transpose(1, 2)
            padded.mul_(valid[:, :, None, None].to(src.dtype))
            view[idx, :, :pages].copy_(padded.view(batch, pages, ps, heads, dim))

        self.seq_lens = lens_dev.to(torch.int32)
        self._seq_lens_host = lens

        # Refresh all full historical pages (tail page is always attended, never metadata-scored)
        page_ids = torch.arange(pages, device=k.device)
        full_pages = page_ids[None, :] < (lens_dev // ps)[:, None]
        phys_blocks = (self._row_base[:, None] + page_ids[None, :])[full_pages].to(torch.int32)
        refresh_paged_metadata(
            self.k_cache, phys_blocks,
            self.k_center, self.k_halfw, self.k_mean, self.k_std, self.k_radius,
        )
        if self.quantize_k:
            self._quantize_k_pages(batch, pages, ps, heads, dim)

    def _quantize_k_pages(self, batch: int, pages: int, ps: int, heads: int, dim: int) -> None:
        """Populate mean-centered, Hadamard-rotated HND INT8 shadow cache + exact L2 residual norms."""
        k_live = (
            self.k_cache.view(batch, self.max_pages, ps, heads, dim)[:, :pages]
            .permute(0, 1, 3, 2, 4)
            .float()
        )
        # Subtract per-(batch, kv_head) mean over live tokens to strip LLM bias/sink DC norms
        pos = torch.arange(pages * ps, device=self.k_cache.device).view(1, pages, 1, ps)
        valid = (pos < self.seq_lens.to(torch.int64).view(batch, 1, 1, 1)).float()
        cnt = valid.sum(dim=(1, 3)).clamp(min=1.0).unsqueeze(-1)  # [B, H_kv, 1]
        k_mean = (k_live * valid.unsqueeze(-1)).sum(dim=(1, 3)) / cnt  # [B, H_kv, D]
        self.k_qmean.copy_(k_mean)
        k_centered = k_live - k_mean[:, None, :, None, :]

        h_sign = get_hadamard_sign_matrix(dim, self.k_cache.device)
        k_rot = torch.matmul(k_centered, h_sign.float()) * (1.0 / math.sqrt(dim))
        amax = k_rot.abs().amax(dim=-1)
        scale = torch.where(amax > 0.0, amax / 127.0, torch.zeros_like(amax))
        inv_scale = torch.where(amax > 0.0, 127.0 / amax.clamp(min=1.0e-30), torch.zeros_like(amax))
        q8 = torch.floor(k_rot * inv_scale.unsqueeze(-1) + 0.5).clamp(-127.0, 127.0).to(torch.int8)
        scale_h = scale.half()
        deq = q8.float() * scale_h.float().unsqueeze(-1)
        res = (k_rot - deq).norm(dim=-1) * 1.005 + 2.0e-4
        knorm = k_rot.norm(dim=-1) * 1.002 + 1.0e-4
        self.k_q8.view(batch, self.max_pages, heads, ps, dim)[:, :pages].copy_(q8)
        self.k_qscale.view(batch, self.max_pages, heads, ps)[:, :pages].copy_(scale_h)
        self.k_qres.view(batch, self.max_pages, heads, ps)[:, :pages].copy_(res.half())
        self.k_qnorm.view(batch, self.max_pages, heads, ps)[:, :pages].copy_(knorm.half())

    def append(self, k_new: torch.Tensor, v_new: Optional[torch.Tensor] = None, *, update_metadata: bool = True) -> None:
        """Append 1 token per batch item ([B, H_kv, 1, D]) with zero host-device sync.

        When `shared_kv=True`, `v_new` is optional (only `K_CACHE` is written).
        When capacity is preallocated via `max_seq_len`, this method performs no host syncs
        or dynamic allocations and is fully CUDA-Graph capturable. If CUDA-Graph replays push
        any sequence past `capacity_tokens`, writes are dropped cleanly, `seq_lens` is clamped,
        and `overflow_flag` is set to 1 (checked by `sync_host()`).
        """
        assert self.kv is not None
        if not self.shared_kv:
            assert v_new is not None
        capturing = k_new.is_cuda and torch.cuda.is_current_stream_capturing()
        if not capturing:
            needed = (self.max_seq_len + 1 + self.page_size - 1) // self.page_size
            if needed > self.max_pages:
                self._grow(needed)

        max_cap_tokens = self.max_pages * self.page_size
        paged_append_and_refresh(
            k_new,
            k_new if self.shared_kv else v_new,
            self.k_cache,
            self.v_cache,
            self.block_table,
            self.seq_lens,
            self.overflow_flag,
            self.k_center,
            self.k_halfw,
            self.k_mean,
            self.k_std,
            self.k_radius,
            max_cap_tokens,
            update_metadata=update_metadata,
            shared_kv=self.shared_kv,
            k_q8=self.k_q8,
            k_qscale=self.k_qscale,
            k_qres=self.k_qres,
            k_qnorm=self.k_qnorm,
            k_qmean=self.k_qmean,
            h_sign=get_hadamard_sign_matrix(self.head_dim, k_new.device) if self.quantize_k else None,
        )
        # Clamp seq_lens at capacity so overflowed graph replays never exceed allocated pages
        torch.minimum(self.seq_lens + 1, self._max_cap_t, out=self.seq_lens)
        if not capturing:
            self._seq_lens_host = [min(n + 1, max_cap_tokens) for n in self._seq_lens_host]

    def dense(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize dense [B, H_kv, max_seq_len, D] K and V (for tests/oracles only)."""
        batch, heads, dim, ps = self.batch, self.num_kv_heads, self.head_dim, self.page_size
        seq = self.max_seq_len
        pages = (seq + ps - 1) // ps
        n_slots = 1 if self.shared_kv else 2
        view = self.kv.view(n_slots, batch, self.max_pages, ps, heads, dim)
        dense = view[:, :, :pages].reshape(n_slots, batch, pages * ps, heads, dim)
        dense = dense[:, :, :seq].transpose(2, 3).clone()
        positions = torch.arange(seq, device=dense.device)
        valid = positions[None, :] < self.seq_lens.to(torch.int64)[:, None]
        dense.mul_(valid[None, :, None, :, None].to(dense.dtype))
        return (dense[0], dense[0]) if self.shared_kv else (dense[0], dense[1])
