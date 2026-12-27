"""Acceptance tests for T2-04 step 1: the hand-written GPT-2 forward vs HuggingFace.

``ModelRunner`` executes the GPT-2 layers itself (embedding -> blocks ->
``ln_f`` -> ``lm_head``) with ``dense_attention``. These tests prove that this
forward reproduces ``GPT2LMHeadModel`` before any KV paging is involved.
"""

import pytest
import torch
from transformers import GPT2LMHeadModel

from mini_infer.config import EngineConfig
from mini_infer.model.runner import ModelRunner

pytestmark = pytest.mark.model

PROMPTS = ["Hello, my name is", "The capital of France is", "Once upon a time"]


@pytest.fixture(scope="module")
def runner() -> ModelRunner:
    return ModelRunner(EngineConfig(num_blocks=8))


@pytest.fixture(scope="module")
def hf_sdpa() -> GPT2LMHeadModel:
    """HuggingFace with its default attention implementation (the reference)."""
    return GPT2LMHeadModel.from_pretrained("gpt2").eval()


@pytest.fixture(scope="module")
def hf_eager() -> GPT2LMHeadModel:
    """HuggingFace with ``attn_implementation="eager"``.

    ``dense_attention`` is an eager-style implementation (explicit scores,
    softmax, weighted sum), so this is the closest reference for the
    hand-written forward.
    """
    return GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="eager").eval()


def hf_logits(model: GPT2LMHeadModel, token_ids: list[int]) -> torch.Tensor:
    with torch.no_grad():
        return model(torch.tensor([token_ids])).logits[0]


@pytest.mark.parametrize("prompt", PROMPTS)
def test_manual_forward_matches_hf_within_1e_4(runner, hf_sdpa, prompt):
    token_ids = runner.encode(prompt)
    ours = runner.reference_logits(token_ids)
    expected = hf_logits(hf_sdpa, token_ids)

    assert ours.shape == expected.shape == (len(token_ids), runner.vocab_size)
    # Task book T2-04 step 1: max abs diff < 1e-4 in float32.
    assert torch.allclose(ours, expected, atol=1e-4, rtol=0)


def test_remaining_gap_to_hf_is_hf_own_sdpa_vs_eager_difference(runner, hf_sdpa, hf_eager):
    """The only difference left is HuggingFace's own float32 kernel difference.

    The default HF model uses SDPA while ``dense_attention`` is eager-style, so
    the two never agree bit-for-bit. This check is scale-free: the hand-written
    forward must be at least as close to eager HF as SDPA HF is.
    """
    for prompt in PROMPTS:
        token_ids = runner.encode(prompt)
        ours = runner.reference_logits(token_ids)
        eager = hf_logits(hf_eager, token_ids)
        manual_vs_eager = (ours - eager).abs().max()
        sdpa_vs_eager = (hf_logits(hf_sdpa, token_ids) - eager).abs().max()
        assert manual_vs_eager <= sdpa_vs_eager + 1e-6


def test_runner_rejects_hf_config_it_does_not_support(runner, monkeypatch):
    monkeypatch.setattr(runner.model.config, "scale_attn_weights", False)
    with pytest.raises(RuntimeError, match="not supported by ModelRunner"):
        runner._install_paged_attention()


def test_runner_rejects_renamed_hf_submodule(runner, monkeypatch):
    # Simulates a future transformers release renaming ``c_proj``.
    monkeypatch.setattr(runner.model.transformer.h[0].attn, "c_proj", None)
    with pytest.raises(RuntimeError, match="unsupported transformers layout"):
        runner._install_paged_attention()
