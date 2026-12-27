"""Acceptance tests for T2-04 step 2/3: paged GPT-2 forward, prefill and decode.

K/V of every token are scattered into ``ModelRunner.kv_pool`` through the
sequence's block table and attention runs through ``paged_attention``. The
results are compared with HuggingFace, which never pages anything.

Tolerances: float32 results depend on the shape of the matrices a kernel
multiplies, so single-token decode and a full-sequence HF forward do not agree
bit-for-bit. Measured on the prompts below the gap is below 2.5e-4 for logits up
to ~300, hence ``ATOL = 1e-3`` together with an exact check of the greedy token.
"""

import pytest
import torch
from transformers import GPT2LMHeadModel

from mini_infer.config import EngineConfig
from mini_infer.engine.sequence import Sequence
from mini_infer.model.runner import ModelRunner

pytestmark = pytest.mark.model

ATOL = 1e-3
BLOCK_SIZE = 4
PROMPTS = {
    "five": "Hello, my name is",  # 5 tokens: 1 full block + 1 slot
    "six": "The capital of France is",  # 6 tokens: last block half full
    "block_boundary": "Once upon a time",  # exactly 4 tokens: first decode opens a new block
}


@pytest.fixture(scope="module")
def runner() -> ModelRunner:
    return ModelRunner(EngineConfig(block_size=BLOCK_SIZE, num_blocks=16))


@pytest.fixture(scope="module")
def hf() -> GPT2LMHeadModel:
    return GPT2LMHeadModel.from_pretrained("gpt2").eval()


def hf_next_logits(hf: GPT2LMHeadModel, token_ids: list[int]) -> torch.Tensor:
    with torch.no_grad():
        return hf(torch.tensor([token_ids])).logits[0, -1]


def make_seq(runner: ModelRunner, request_id: str, prompt: str, block_table) -> Sequence:
    """A RUNNING-like sequence whose prompt blocks are a given (scattered) table."""
    seq = Sequence(request_id, runner.encode(prompt), max_tokens=8)
    seq.block_table = list(block_table)
    return seq


def advance(seq: Sequence, token_id: int) -> None:
    """Bookkeeping done by ``LLMEngine`` after sampling ``token_id``."""
    seq.output_token_ids.append(token_id)
    seq.num_computed_tokens = seq.prompt_len + len(seq.output_token_ids) - 1


def assert_same_next_token(ours: torch.Tensor, expected: torch.Tensor) -> None:
    assert ours.shape == expected.shape
    assert torch.allclose(ours, expected, atol=ATOL, rtol=0), (ours - expected).abs().max()
    assert ours.argmax().item() == expected.argmax().item()


@pytest.mark.parametrize("block_table", [[5, 2, 0], [0, 1, 2], [3, 6, 1]])
def test_prefill_matches_hf_through_scattered_blocks(runner, hf, block_table):
    for prompt in PROMPTS.values():
        seq = make_seq(runner, "req", prompt, block_table)
        logits = runner.prefill([seq])

        assert logits.shape == (1, runner.vocab_size)
        assert_same_next_token(logits[0], hf_next_logits(hf, seq.prompt_token_ids))


def test_prefill_writes_kv_only_into_mapped_slots(runner):
    # The runner is shared by this module, so reset the blocks under test first
    # and judge only those blocks: whatever is non-zero there was written below.
    block_table = [12, 8, 15]
    seq = make_seq(runner, "req", PROMPTS["five"], block_table)
    pool = runner.kv_pool
    for cache in (pool.k_cache, pool.v_cache):
        for block in block_table:
            cache[:, block * BLOCK_SIZE : (block + 1) * BLOCK_SIZE].zero_()

    runner.prefill([seq])

    def written_slots(cache: torch.Tensor, layer_idx: int, block: int) -> set[int]:
        rows = cache[layer_idx, block * BLOCK_SIZE : (block + 1) * BLOCK_SIZE]
        local = torch.nonzero(rows.flatten(1).any(dim=-1)).flatten().tolist()
        return {block * BLOCK_SIZE + slot for slot in local}

    # Position p of the 5-token prompt lives in block block_table[p // 4], slot p % 4:
    # four tokens fill block 12, the fifth goes to block 8, block 15 stays empty.
    full_block = {12 * BLOCK_SIZE + slot for slot in range(BLOCK_SIZE)}
    for layer_idx in range(runner.num_layers):
        for cache in (pool.k_cache, pool.v_cache):
            assert written_slots(cache, layer_idx, 12) == full_block
            assert written_slots(cache, layer_idx, 8) == {8 * BLOCK_SIZE}
            assert written_slots(cache, layer_idx, 15) == set()


@pytest.mark.parametrize("prompt_name", list(PROMPTS))
def test_two_consecutive_decode_steps_match_hf(runner, hf, prompt_name):
    seq = make_seq(runner, "req", PROMPTS[prompt_name], [5, 2, 0, 7])
    prompt_ids = seq.prompt_token_ids
    assert len(seq.block_table) * BLOCK_SIZE >= len(prompt_ids) + 2

    first = runner.prefill([seq])[0].argmax().item()
    advance(seq, first)
    step1 = runner.decode([seq])[0]
    assert_same_next_token(step1, hf_next_logits(hf, prompt_ids + [first]))

    second = step1.argmax().item()
    advance(seq, second)
    step2 = runner.decode([seq])[0]
    assert_same_next_token(step2, hf_next_logits(hf, prompt_ids + [first, second]))


def test_batched_decode_keeps_row_order(runner, hf):
    seq_a = make_seq(runner, "a", PROMPTS["five"], [5, 2, 0])
    seq_b = make_seq(runner, "b", PROMPTS["six"], [1, 4, 7])
    for seq in (seq_a, seq_b):
        advance(seq, runner.prefill([seq])[0].argmax().item())

    # Deliberately pass the sequences in the order b, a: row i must belong to seqs[i].
    rows = runner.decode([seq_b, seq_a])

    assert rows.shape == (2, runner.vocab_size)
    assert_same_next_token(
        rows[0], hf_next_logits(hf, seq_b.prompt_token_ids + seq_b.output_token_ids)
    )
    assert_same_next_token(
        rows[1], hf_next_logits(hf, seq_a.prompt_token_ids + seq_a.output_token_ids)
    )

    # Each row must also equal what decoding that sequence alone produces.
    alone_b = runner.decode([seq_b])[0]
    alone_a = runner.decode([seq_a])[0]
    assert torch.allclose(rows[0], alone_b, atol=ATOL, rtol=0)
    assert torch.allclose(rows[1], alone_a, atol=ATOL, rtol=0)

    # Different prompts must yield different logits (no cross-sequence KV leak).
    assert not torch.allclose(rows[0], rows[1], atol=1e-2, rtol=0)


def test_decode_rejects_sequence_without_enough_blocks(runner):
    seq = make_seq(runner, "req", PROMPTS["five"], [5])  # 1 block cannot hold 6 tokens
    advance(
        seq, runner.prefill([make_seq(runner, "twin", PROMPTS["five"], [5, 2])])[0].argmax().item()
    )

    pool_before = runner.kv_pool.k_cache.clone()
    with pytest.raises(ValueError, match="allocate them first"):
        runner.decode([seq])
    assert torch.equal(runner.kv_pool.k_cache, pool_before)  # nothing was written


def test_empty_batches_return_empty_logits(runner):
    assert runner.prefill([]).shape == (0, runner.vocab_size)
    assert runner.decode([]).shape == (0, runner.vocab_size)
