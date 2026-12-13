"""CertSplash: Certified Support-Pruned Unified Entmax Flash Attention.

Unifies:
  1. Prefill / Training Flash Entmax Attention (`certsplash_attn`):
     - Single-pass online 16-bin SRAM histogram + Exact Active-Set Block Pruning
     - Box ∩ Sphere provable block upper bounds via Tensor Core GEMM
     - Dynamic NEED_BACKWARD (skips out2 during inference)
     - Supports causal & non-causal, GQA, varlen, ALiBi, and alpha in {1.5, 2.0, 4/3} + generic alpha
  2. Paged KV-Cache Decode (`CertPagedKVCache`, `certsplash_decode`):
     - 2-launch GQA-grouped fused SRAM decode (down from 14-54 launches in EntmaxKV)
     - Loads K, V, and page metadata ONCE per KV head (4x-8x less HBM traffic under GQA)
     - Exact Support Certificate mode (0% approximation error, even on Needle-in-a-Haystack)
  3. Standalone fast 1D/row Triton entmax (`cert_entmax`, `cert_entmax15`, `cert_sparsemax`).
"""

__version__ = "0.4.0"


def certsplash_attn(
    q,
    k,
    v,
    alpha: float = 1.5,
    is_causal: bool = True,
    varlen=None,
    alibi_slopes=None,
    niter: int = 2,
    use_bound_pruning: bool = False,
    k_meta=None,
    return_stats: bool = False,
):
    from .prefill_attn import certsplash_attn as _impl

    return _impl(
        q,
        k,
        v,
        alpha=alpha,
        is_causal=is_causal,
        varlen=varlen,
        alibi_slopes=alibi_slopes,
        niter=niter,
        use_bound_pruning=use_bound_pruning,
        k_meta=k_meta,
        return_stats=return_stats,
    )


def compute_block_metadata(k, block_size: int = 64):
    from .metadata import compute_block_metadata as _impl

    return _impl(k, block_size=block_size)


def cert_entmax(x, alpha: float = 1.5, n_iter: int = 2, use_histogram: bool = True):
    from .entmax_ops import cert_entmax as _impl

    return _impl(x, alpha=alpha, n_iter=n_iter, use_histogram=use_histogram)


def cert_entmax15(x, n_iter: int = 2, use_histogram: bool = True):
    return cert_entmax(x, alpha=1.5, n_iter=n_iter, use_histogram=use_histogram)


def cert_sparsemax(x, n_iter: int = 2, use_histogram: bool = True):
    return cert_entmax(x, alpha=2.0, n_iter=n_iter, use_histogram=use_histogram)


def CertPagedKVCache(*args, **kwargs):
    from .kv_cache import CertPagedKVCache as _Cls

    return _Cls(*args, **kwargs)


def certsplash_decode(*args, **kwargs):
    from .decode_attn import certsplash_decode as _impl

    return _impl(*args, **kwargs)


def select_decode_pages(*args, **kwargs):
    from .decode_attn import select_decode_pages as _impl

    return _impl(*args, **kwargs)


__all__ = [
    "__version__",
    "certsplash_attn",
    "compute_block_metadata",
    "cert_entmax",
    "cert_entmax15",
    "cert_sparsemax",
    "CertPagedKVCache",
    "certsplash_decode",
    "select_decode_pages",
]
