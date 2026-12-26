"""Acceptance tests for T2-01/T2-02: dense reference and paged attention."""

import math

import pytest
import torch

from mini_infer.cache.kv_pool import KVCachePool
from mini_infer.model.attention import dense_attention, paged_attention


def naive_attention(q, k, v, causal):
    nq, h, d = q.shape
    nk, hkv, _ = k.shape
    if hkv != h:
        repeat = h // hkv
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(d)
    if causal:
        offset = nk - nq
        mask = torch.ones(nq, nk, dtype=torch.bool).tril(diagonal=offset)
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return torch.einsum("hqk,khd->qhd", weights, v)


def test_dense_attention_matches_naive_mha_and_gqa():
    torch.manual_seed(0)
    for num_heads, num_kv_heads in [(4, 4), (4, 2)]:
        q = torch.randn(5, num_heads, 8)
        k = torch.randn(5, num_kv_heads, 8)
        v = torch.randn(5, num_kv_heads, 8)
        for causal in (True, False):
            out = dense_attention(q, k, v, causal=causal)
            expected = naive_attention(q, k, v, causal)
            assert torch.allclose(out, expected, atol=1e-5)


def test_dense_attention_decode_case():
    torch.manual_seed(1)
    q = torch.randn(1, 2, 4)
    k = torch.randn(7, 2, 4)
    v = torch.randn(7, 2, 4)
    out = dense_attention(q, k, v, causal=True)
    # A single decode query attends to all 7 keys (bottom-right aligned mask).
    expected = naive_attention(q, k, v, causal=False)
    assert torch.allclose(out, expected, atol=1e-5)


def make_pool_and_data(num_tokens, block_table, block_size=4):
    torch.manual_seed(2)
    num_layers, num_kv_heads, head_dim = 1, 2, 4
    pool = KVCachePool(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        # Block ids are 0-based: the pool must be able to hold the largest id in the
        # block table, plus two spare blocks.
        num_blocks=max(block_table) + 3,
        block_size=block_size,
    )
    k = torch.randn(num_tokens, num_kv_heads, head_dim)
    v = torch.randn(num_tokens, num_kv_heads, head_dim)
    block_ids = torch.tensor([block_table[i // block_size] for i in range(num_tokens)])
    offsets = torch.tensor([i % block_size for i in range(num_tokens)])
    pool.write(0, block_ids, offsets, k, v)
    return pool, k, v


def test_paged_attention_prefill_equals_dense():
    block_table = [4, 1]
    num_tokens = 6
    pool, k, v = make_pool_and_data(num_tokens, block_table)
    q = torch.randn(num_tokens, 4, 4)
    out = paged_attention(q, pool, 0, block_table, total_tokens=num_tokens, causal=True)
    assert torch.allclose(out, dense_attention(q, k, v, causal=True), atol=1e-5)


def test_paged_attention_decode_equals_dense():
    block_table = [2, 4]
    total_tokens = 7
    pool, k, v = make_pool_and_data(total_tokens, block_table)
    # Decode: the pool holds 7 tokens; the query is the 7th (last) token.
    q = torch.randn(1, 4, 4)
    out = paged_attention(q, pool, 0, block_table, total_tokens=total_tokens, causal=True)
    assert torch.allclose(out, dense_attention(q, k, v, causal=True), atol=1e-5)


def test_paged_attention_scattered_blocks_and_partial_last_block():
    block_table = [5, 0, 3]  # 10 tokens = 2 full blocks + a half-filled last block
    num_tokens = 10
    pool, k, v = make_pool_and_data(num_tokens, block_table)

    prefill_q = torch.randn(num_tokens, 4, 4)
    prefill_out = paged_attention(prefill_q, pool, 0, block_table, total_tokens=num_tokens)
    assert prefill_out.shape == prefill_q.shape
    assert torch.allclose(prefill_out, dense_attention(prefill_q, k, v, causal=True), atol=1e-5)

    decode_q = torch.randn(1, 4, 4)
    decode_out = paged_attention(decode_q, pool, 0, block_table, total_tokens=num_tokens)
    assert decode_out.shape == decode_q.shape
    assert torch.allclose(decode_out, dense_attention(decode_q, k, v, causal=True), atol=1e-5)


def test_paged_attention_rejects_block_table_that_is_too_short():
    block_table = [1]
    pool, _, _ = make_pool_and_data(4, block_table)
    q = torch.randn(4, 4, 4)
    with pytest.raises(ValueError, match="block_table"):
        paged_attention(q, pool, 0, block_table, total_tokens=5)
