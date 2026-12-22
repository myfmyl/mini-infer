"""Reference dense attention and paged attention reading from ``KVCachePool``."""

from __future__ import annotations

from torch import Tensor

from mini_infer.cache.kv_pool import KVCachePool


def dense_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    *,
    causal: bool = True,
) -> Tensor:
    """Plain attention over explicit ``[num_tokens, num_heads, head_dim]`` tensors.

    ``num_heads`` may be a multiple of ``num_kv_heads`` (grouped-query
    attention). When ``causal`` is True the mask is aligned to the
    bottom-right: query row ``i`` (out of ``num_q``) may attend key ``j`` iff
    ``j <= (num_kv - num_q) + i``. That single rule covers full prefill
    (``num_q == num_kv``) and single-token decode (``num_q == 1``).

    Computed in float32 for numerical stability; returns ``query.dtype``.
    """
    raise NotImplementedError("T2-01: dense_attention")


def paged_attention(
    query: Tensor,
    kv_pool: KVCachePool,
    layer_idx: int,
    block_table: list[int],
    *,
    total_tokens: int,
    causal: bool = True,
) -> Tensor:
    """Attention whose keys / values are read from the paged KV pool.

    Args:
        query: ``[num_new_tokens, num_heads, head_dim]``.
        kv_pool: pool that already contains the K/V of the new tokens.
        layer_idx: layer whose cache to read.
        block_table: logical-to-physical block map of the sequence.
        total_tokens: total number of tokens stored in the pool for this
            sequence, including the new tokens processed in the current call.
        causal: bottom-right aligned causal mask (see ``dense_attention``).

    Returns:
        ``[num_new_tokens, num_heads, head_dim]``, same dtype as ``query``.

    v0 reference implementation: ``kv_pool.read`` + ``dense_attention``.
    """
    raise NotImplementedError("T2-02: paged_attention")
