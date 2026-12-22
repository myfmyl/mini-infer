"""T1-03: randomized property tests and memory accounting for the cache layer."""

import random

import pytest
import torch

from mini_infer.cache.block_manager import BlockManager, OutOfBlocksError
from mini_infer.cache.kv_pool import KVCachePool
from mini_infer.engine.sequence import Sequence


def test_randomized_allocate_free_preserves_block_invariants():
    rng = random.Random(20261222)
    bm = BlockManager(num_blocks=64, block_size=8)
    live: list[Sequence] = []
    expected_blocks: dict[str, int] = {}
    next_id = 0

    for _ in range(500):
        roll = rng.random()
        if not live or roll < 0.35:
            seq = Sequence(
                request_id=f"req-{next_id}",
                prompt_token_ids=[0] * rng.randint(1, 40),
                max_tokens=8,
            )
            next_id += 1
            live.append(seq)
            expected_blocks[seq.request_id] = 0
        elif roll < 0.8:
            seq = rng.choice(live)
            num_tokens = rng.randint(1, 64)
            old_table = list(seq.block_table)
            old_expected = expected_blocks[seq.request_id]
            try:
                bm.ensure_capacity(seq, num_tokens)
            except OutOfBlocksError:
                assert seq.block_table == old_table
                assert expected_blocks[seq.request_id] == old_expected
            else:
                expected = max(old_expected, bm.blocks_needed(num_tokens))
                assert len(seq.block_table) == expected
                expected_blocks[seq.request_id] = expected
        else:
            seq = rng.choice(live)
            bm.free(seq)
            assert seq.block_table == []
            live.remove(seq)
            expected_blocks.pop(seq.request_id)

        all_blocks = [blk for seq in live for blk in seq.block_table]
        assert len(all_blocks) == len(set(all_blocks))
        assert all(0 <= blk < bm.num_blocks for blk in all_blocks)
        assert bm.stats().used_blocks == len(all_blocks)
        assert bm.num_used_blocks + bm.num_free_blocks == bm.num_blocks
        for seq in live:
            assert len(seq.block_table) == expected_blocks[seq.request_id]

    for seq in live:
        bm.free(seq)
    assert bm.num_free_blocks == bm.num_blocks
    assert bm.num_used_blocks == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_kv_pool_supports_low_precision_dtypes(dtype):
    pool = KVCachePool(
        num_layers=1,
        num_kv_heads=2,
        head_dim=3,
        num_blocks=4,
        block_size=4,
        dtype=dtype,
    )
    block_ids = torch.tensor([2, 2, 2, 2, 0])
    offsets = torch.tensor([0, 1, 2, 3, 0])
    k = torch.randn(5, 2, 3, dtype=dtype)
    v = torch.randn(5, 2, 3, dtype=dtype)
    pool.write(0, block_ids, offsets, k, v)

    k_out, v_out = pool.read(0, [2, 0], 5)
    assert k_out.shape == (5, 2, 3)
    assert k_out.dtype == dtype
    assert v_out.shape == (5, 2, 3)
    assert v_out.dtype == dtype
    torch.testing.assert_close(k_out, k, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(v_out, v, rtol=1e-2, atol=1e-2)


def test_interleaved_sequences_and_layers_do_not_overwrite():
    pool = KVCachePool(
        num_layers=2,
        num_kv_heads=1,
        head_dim=2,
        num_blocks=4,
        block_size=4,
    )
    a_ids = torch.tensor([0, 0, 0, 0, 3, 3])
    a_offsets = torch.tensor([0, 1, 2, 3, 0, 1])
    b_ids = torch.tensor([2, 2, 2, 2, 1])
    b_offsets = torch.tensor([0, 1, 2, 3, 0])

    a_layer0 = torch.ones(6, 1, 2)
    a_layer1 = torch.full((6, 1, 2), 3.0)
    b_layer0 = torch.full((5, 1, 2), 2.0)
    b_layer1 = torch.full((5, 1, 2), 4.0)

    pool.write(0, a_ids, a_offsets, a_layer0, a_layer0)
    pool.write(1, a_ids, a_offsets, a_layer1, a_layer1)
    pool.write(0, b_ids, b_offsets, b_layer0, b_layer0)
    pool.write(1, b_ids, b_offsets, b_layer1, b_layer1)

    for layer, a_val, b_val in [(0, 1.0, 2.0), (1, 3.0, 4.0)]:
        ka, va = pool.read(layer, [0, 3], 6)
        kb, vb = pool.read(layer, [2, 1], 5)
        torch.testing.assert_close(ka, torch.full((6, 1, 2), a_val))
        torch.testing.assert_close(va, torch.full((6, 1, 2), a_val))
        torch.testing.assert_close(kb, torch.full((5, 1, 2), b_val))
        torch.testing.assert_close(vb, torch.full((5, 1, 2), b_val))


def test_gpt2_default_pool_memory_matches_formula():
    num_layers = 12
    num_kv_heads = 12
    head_dim = 64
    num_blocks = 256
    block_size = 16
    bytes_per_element = torch.tensor([], dtype=torch.float32).element_size()

    bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * bytes_per_element
    assert bytes_per_token == 72 * 1024

    pool = KVCachePool(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_blocks=num_blocks,
        block_size=block_size,
    )
    pool_bytes = (
        pool.k_cache.numel() * pool.k_cache.element_size()
        + pool.v_cache.numel() * pool.v_cache.element_size()
    )
    assert pool_bytes == num_blocks * block_size * bytes_per_token
    assert pool_bytes == 288 * 1024 * 1024
