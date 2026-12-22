"""Acceptance tests for T1-01: paged block allocator."""

import pytest

from mini_infer.cache.block_manager import BlockManager, OutOfBlocksError
from mini_infer.engine.sequence import Sequence


def make_seq(prompt_len: int, request_id: str = "r") -> Sequence:
    return Sequence(request_id=request_id, prompt_token_ids=list(range(prompt_len)), max_tokens=8)


def test_blocks_needed_rounds_up():
    bm = BlockManager(num_blocks=4, block_size=16)
    assert bm.blocks_needed(0) == 0
    assert bm.blocks_needed(1) == 1
    assert bm.blocks_needed(16) == 1
    assert bm.blocks_needed(17) == 2


def test_ensure_capacity_allocates_lazily():
    bm = BlockManager(num_blocks=4, block_size=16)
    seq = make_seq(20)
    bm.ensure_capacity(seq, seq.prompt_len)
    assert len(seq.block_table) == 2
    assert bm.num_free_blocks == 2
    # Asking for no more than the current capacity is a no-op.
    bm.ensure_capacity(seq, 32)
    assert len(seq.block_table) == 2
    # Crossing into a third block allocates exactly one more block.
    bm.ensure_capacity(seq, 33)
    assert len(seq.block_table) == 3
    assert bm.num_free_blocks == 1


def test_physical_blocks_are_unique_and_in_range():
    bm = BlockManager(num_blocks=4, block_size=16)
    a, b = make_seq(20, "a"), make_seq(20, "b")
    bm.ensure_capacity(a, a.prompt_len)
    bm.ensure_capacity(b, b.prompt_len)
    blocks = a.block_table + b.block_table
    assert len(blocks) == len(set(blocks)) == 4
    assert all(0 <= blk < 4 for blk in blocks)


def test_free_returns_blocks_and_clears_table():
    bm = BlockManager(num_blocks=4, block_size=16)
    seq = make_seq(20)
    bm.ensure_capacity(seq, seq.prompt_len)
    bm.free(seq)
    assert seq.block_table == []
    assert bm.num_free_blocks == 4
    # Freed blocks can be handed out again.
    again = make_seq(16, "again")
    bm.ensure_capacity(again, again.prompt_len)
    assert len(again.block_table) == 1
    assert bm.num_free_blocks == 3


def test_out_of_blocks_leaves_state_unchanged():
    bm = BlockManager(num_blocks=3, block_size=16)
    seq = make_seq(16)
    bm.ensure_capacity(seq, 16)  # uses 1 block, 2 free
    before_table = list(seq.block_table)
    with pytest.raises(OutOfBlocksError):
        bm.ensure_capacity(seq, 49)  # needs 4 blocks total, pool has 3
    assert seq.block_table == before_table
    assert bm.num_free_blocks == 2


def test_can_allocate_and_stats():
    bm = BlockManager(num_blocks=4, block_size=8)
    assert bm.can_allocate(32) is True
    assert bm.can_allocate(33) is False
    seq = make_seq(16)
    bm.ensure_capacity(seq, 16)
    stats = bm.stats()
    assert stats.used_blocks == 2
    assert stats.free_blocks == 2
    assert stats.block_utilization == 0.5


def test_free_is_safe_on_empty_table():
    bm = BlockManager(num_blocks=2, block_size=8)
    bm.free(make_seq(4))
    assert bm.num_free_blocks == 2
