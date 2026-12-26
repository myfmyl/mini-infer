"""Reference dense attention and paged attention reading from ``KVCachePool``."""

from __future__ import annotations

import math

import torch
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
    num_q, num_heads, head_dim = query.shape
    num_kv = key.shape[0]
    num_kv_heads = key.shape[1]
    if num_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be a multiple of num_kv_heads ({num_kv_heads})"
        )
    if causal and num_q > num_kv:
        raise ValueError(
            f"causal attention needs num_q <= num_kv, got num_q={num_q}, num_kv={num_kv}"
        )

    q = query.to(torch.float32)
    k = key.to(torch.float32)
    v = value.to(torch.float32)

    # GQA: every ``num_heads // num_kv_heads`` consecutive query heads share one KV head.
    if num_kv_heads != num_heads:
        repeat = num_heads // num_kv_heads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)

    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(head_dim)
    if causal:
        # Bottom-right aligned mask: row i may attend key j iff j <= (num_kv - num_q) + i.
        offset = num_kv - num_q
        allowed = torch.ones(num_q, num_kv, dtype=torch.bool, device=scores.device)
        allowed = allowed.tril(diagonal=offset)
        scores = scores.masked_fill(~allowed, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    out = torch.einsum("hqk,khd->qhd", weights, v)
    return out.to(query.dtype)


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
    num_q = query.shape[0]
    if total_tokens < 0:
        raise ValueError(f"total_tokens must be non-negative, got {total_tokens}")
    if num_q > total_tokens:
        raise ValueError(
            f"got {num_q} queries but the pool only holds {total_tokens} tokens for this sequence"
        )
    blocks_needed = (total_tokens + kv_pool.block_size - 1) // kv_pool.block_size
    if blocks_needed > len(block_table):
        raise ValueError(
            f"block_table has {len(block_table)} blocks but {blocks_needed} are needed "
            f"for {total_tokens} tokens"
        )

    # ``total_tokens`` counts every token whose K/V is already in the pool, *including*
    # the tokens processed in this call: the caller writes their K/V through
    # ``KVCachePool.write`` before invoking attention. Each query row therefore
    # attends to its own K/V plus those of all earlier positions, and the
    # bottom-right aligned causal mask (num_kv = total_tokens) hides the rows
    # that belong to later positions.
    k, v = kv_pool.read(layer_idx, block_table, total_tokens)
    return dense_attention(query, k, v, causal=causal)
    raise NotImplementedError("T2-02: paged_attention")
