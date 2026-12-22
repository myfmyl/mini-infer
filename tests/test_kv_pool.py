"""Acceptance tests for T1-02: physical paged KV pool."""

import torch

from mini_infer.cache.kv_pool import KVCachePool


def make_pool() -> KVCachePool:
    return KVCachePool(
        num_layers=2,
        num_kv_heads=2,
        head_dim=4,
        num_blocks=5,
        block_size=4,
    )


def test_write_then_read_roundtrip_across_scattered_blocks():
    pool = make_pool()
    block_table = [3, 1]  # non-contiguous and out of order
    num_tokens = 6  # 1.5 blocks
    block_ids = torch.tensor([3, 3, 3, 3, 1, 1])
    offsets = torch.tensor([0, 1, 2, 3, 0, 1])
    k = torch.randn(num_tokens, 2, 4)
    v = torch.randn(num_tokens, 2, 4)

    pool.write(0, block_ids, offsets, k, v)
    k_out, v_out = pool.read(0, block_table, num_tokens)

    assert k_out.shape == (num_tokens, 2, 4)
    assert torch.allclose(k_out, k)
    assert torch.allclose(v_out, v)


def test_layers_are_independent():
    pool = make_pool()
    block_ids = torch.tensor([0, 0, 0, 0, 2])
    offsets = torch.tensor([0, 1, 2, 3, 0])
    k = torch.ones(5, 2, 4)
    v = torch.full((5, 2, 4), 2.0)
    pool.write(1, block_ids, offsets, k, v)

    k0, v0 = pool.read(0, [0, 2], 5)
    assert torch.count_nonzero(k0) == 0
    assert torch.count_nonzero(v0) == 0

    k1, _ = pool.read(1, [0, 2], 5)
    assert torch.allclose(k1, k)


def test_write_overwrites_slot():
    pool = make_pool()
    block_ids = torch.tensor([0])
    offsets = torch.tensor([1])
    zeros = torch.zeros(1, 2, 4)
    pool.write(0, block_ids, offsets, zeros, zeros)

    k = torch.randn(1, 2, 4)
    pool.write(0, block_ids, offsets, k, k)
    k_out, _ = pool.read(0, [0], 2)
    assert torch.allclose(k_out[1], k[0])
    assert torch.count_nonzero(k_out[0]) == 0
