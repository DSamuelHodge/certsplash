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

from typing import Optional, Sequence

import torch

from .metadata import refresh_paged_metadata

DEFAULT_SLACK_PAGES = 64


class CertPagedKVCache:
    """Paged KV cache with unified Box ∩ Sphere + Gaussian per-page metadata."""

    def __init__(self, page_size: int = 16, max_seq_len: Optional[int] = None):
        if page_size < 1 or (page_size & (page_size - 1)) != 0:
            raise ValueError("page_size must be a positive power of two")
        self.page_size = page_size
        self.requested_max_seq_len = max_seq_len
        self.kv: Optional[torch.Tensor] = None
        self.block_table: Optional[torch.Tensor] = None
        self.seq_lens: Optional[torch.Tensor] = None
        self.k_center: Optional[torch.Tensor] = None
        self.k_halfw: Optional[torch.Tensor] = None
        self.k_mean: Optional[torch.Tensor] = None
        self.k_std: Optional[torch.Tensor] = None
        self.k_radius: Optional[torch.Tensor] = None
        self._seq_lens_host: list[int] = []
        self._row_base: Optional[torch.Tensor] = None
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
    def live_pages(self) -> int:
        return (self.max_seq_len + self.page_size - 1) // self.page_size

    @property
    def k_cache(self) -> torch.Tensor:
        return self.kv[0]

    @property
    def v_cache(self) -> torch.Tensor:
        return self.kv[1]

    def _allocate(self, batch: int, heads: int, dim: int, dtype: torch.dtype, device: torch.device, max_pages: int):
        ps = self.page_size
        num_blocks = batch * max_pages
        self.kv = torch.zeros((2, num_blocks, ps, heads, dim), dtype=dtype, device=device)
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

    def _grow(self, needed_pages: int) -> None:
        old_pages = self.max_pages
        new_pages = max(needed_pages, old_pages + old_pages // 2)
        old = (self.kv, self.k_center, self.k_halfw, self.k_mean, self.k_std, self.k_radius)
        batch, heads, dim = self.batch, self.num_kv_heads, self.head_dim
        self._allocate(batch, heads, dim, self.kv.dtype, self.kv.device, new_pages)
        ps = self.page_size
        self.kv.view(2, batch, new_pages, ps, heads, dim)[:, :, :old_pages].copy_(
            old[0].view(2, batch, old_pages, ps, heads, dim)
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
        self.workspaces.clear()

    def initialize(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_lens: Optional[Sequence[int]] = None,
    ) -> None:
        """Load prefill K, V of shape [B, H_kv, S, D] and build all page metadata in 1 kernel."""
        assert k.ndim == 4 and k.shape == v.shape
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
        view = self.kv.view(2, batch, capacity, ps, heads, dim)
        for idx, src in enumerate((k, v)):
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

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """Append 1 token per batch item ([B, H_kv, 1, D]) and refresh newly completed pages only."""
        assert self.kv is not None
        needed = (self.max_seq_len + 1 + self.page_size - 1) // self.page_size
        if needed > self.max_pages:
            self._grow(needed)
        ps = self.page_size
        lens = self.seq_lens.to(torch.int64)
        page_idx = lens // ps
        tok_idx = lens % ps
        phys = self._row_base + page_idx
        slots = phys * ps + tok_idx

        heads, dim = self.num_kv_heads, self.head_dim
        self.kv[0].view(-1, heads, dim).index_copy_(0, slots, k_new[:, :, 0])
        self.kv[1].view(-1, heads, dim).index_copy_(0, slots, v_new[:, :, 0])

        # Only refresh metadata when a page just became full (tok_idx == ps - 1)!
        completed = phys[tok_idx == (ps - 1)].to(torch.int32)
        if completed.numel() > 0:
            refresh_paged_metadata(
                self.k_cache, completed,
                self.k_center, self.k_halfw, self.k_mean, self.k_std, self.k_radius,
            )

        self.seq_lens += 1
        self._seq_lens_host = [n + 1 for n in self._seq_lens_host]

    def dense(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialize dense [B, H_kv, max_seq_len, D] K and V (for tests/oracles only)."""
        batch, heads, dim, ps = self.batch, self.num_kv_heads, self.head_dim, self.page_size
        seq = self.max_seq_len
        pages = (seq + ps - 1) // ps
        view = self.kv.view(2, batch, self.max_pages, ps, heads, dim)
        dense = view[:, :, :pages].reshape(2, batch, pages * ps, heads, dim)
        dense = dense[:, :, :seq].transpose(2, 3).clone()
        positions = torch.arange(seq, device=dense.device)
        valid = positions[None, :] < self.seq_lens.to(torch.int64)[:, None]
        dense.mul_(valid[None, :, None, :, None].to(dense.dtype))
        return dense[0], dense[1]
