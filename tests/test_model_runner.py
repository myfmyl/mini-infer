"""Acceptance tests for T2-03: ModelRunner loading, tokenizer and KV pool.

Loads the real GPT-2 weights once per session (module-scoped fixture).
"""

import pytest
import torch

from mini_infer.config import EngineConfig
from mini_infer.model.runner import ModelRunner

pytestmark = pytest.mark.model

GPT2_NUM_LAYERS = 12
GPT2_NUM_HEADS = 12
GPT2_HEAD_DIM = 64
GPT2_VOCAB_SIZE = 50257
GPT2_EOS_TOKEN_ID = 50256


@pytest.fixture(scope="module")
def runner() -> ModelRunner:
    config = EngineConfig(num_blocks=8, block_size=4)
    return ModelRunner(config)


def test_encode_matches_hf_tokenizer_default(runner):
    for prompt in ["Once upon a time", "", "Hello,  world!\n"]:
        default = runner.tokenizer(prompt).input_ids
        explicit = runner.tokenizer(prompt, add_special_tokens=False).input_ids
        assert runner.encode(prompt) == default == explicit


def test_encode_does_not_truncate(runner):
    prompt = " ".join(["token"] * 200)
    assert len(runner.encode(prompt)) == len(runner.tokenizer(prompt).input_ids)
    assert len(runner.encode(prompt)) > 100


def test_encode_decode_roundtrip(runner):
    text = "The quick brown fox jumps over the lazy dog."
    assert runner.decode_tokens(runner.encode(text)) == text


def test_decode_tokens_skips_special_tokens(runner):
    # EOS stays in ``output_token_ids``; it must not leak into the displayed text.
    text = "Hello world"
    token_ids = runner.encode(text)
    assert runner.decode_tokens([*token_ids, GPT2_EOS_TOKEN_ID]) == text


def test_eos_token_id_and_vocab_size(runner):
    assert runner.eos_token_id == GPT2_EOS_TOKEN_ID
    assert runner.vocab_size == GPT2_VOCAB_SIZE
    assert runner.model.config.vocab_size == GPT2_VOCAB_SIZE


def test_kv_pool_geometry_and_memory(runner):
    block_size, num_blocks = runner.config.block_size, runner.config.num_blocks
    slots = num_blocks * block_size
    for cache in (runner.kv_pool.k_cache, runner.kv_pool.v_cache):
        assert cache.shape == (GPT2_NUM_LAYERS, slots, GPT2_NUM_HEADS, GPT2_HEAD_DIM)
        assert cache.dtype == torch.float32
        assert cache.device.type == "cpu"

    assert (runner.num_layers, runner.num_kv_heads, runner.head_dim) == (
        GPT2_NUM_LAYERS,
        GPT2_NUM_HEADS,
        GPT2_HEAD_DIM,
    )

    # Task book §5.3: bytes_per_token = 2 (K and V) x num_layers x num_kv_heads
    # x head_dim x bytes_per_element = 72 KiB for GPT-2 in float32.
    bytes_per_token = 2 * GPT2_NUM_LAYERS * GPT2_NUM_HEADS * GPT2_HEAD_DIM * 4
    assert bytes_per_token == 72 * 1024
    measured = runner.kv_pool.k_cache.numel() * runner.kv_pool.k_cache.element_size()
    assert measured * 2 == slots * bytes_per_token


def test_model_is_frozen_and_in_eval_mode(runner):
    assert not runner.model.training
    assert all(not param.requires_grad for param in runner.model.parameters())
    assert all(param.dtype == torch.float32 for param in runner.model.parameters())


def test_unsupported_dtype_is_rejected_before_loading():
    with pytest.raises(ValueError, match="dtype"):
        ModelRunner(EngineConfig(dtype="int8"))
