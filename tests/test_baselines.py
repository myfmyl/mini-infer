"""Acceptance tests for T4-01: HuggingFace serial / static-batch baselines.

Downloads GPT-2 (124M); run with ``uv run pytest -m model tests/test_baselines.py``.
"""

import pytest
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from baselines.hf_baseline import run_serial, run_static_batch

pytestmark = pytest.mark.model

PROMPTS = ["Hello, my name is", "The capital of France is", "Once upon a time"]


@pytest.fixture(scope="module")
def hf_model():
    model = GPT2LMHeadModel.from_pretrained("gpt2").eval()
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    return model, tokenizer


def hf_greedy(hf_model, prompt: str, max_tokens: int) -> list[int]:
    model, tokenizer = hf_model
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(
            ids,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return out[0, ids.shape[1] :].tolist()


def test_serial_matches_hf_greedy(hf_model):
    outputs, wall_time = run_serial(PROMPTS, max_tokens=8)

    assert len(outputs) == len(PROMPTS)
    for prompt, output in zip(PROMPTS, outputs, strict=True):
        assert output == hf_greedy(hf_model, prompt, 8)
    assert wall_time > 0


def test_serial_ignore_eos_gives_exact_length():
    generator = torch.Generator().manual_seed(0)
    random_prompts = torch.randint(1, 50256, (4, 12), generator=generator).tolist()
    max_tokens = 10

    outputs, _ = run_serial(random_prompts, max_tokens, ignore_eos=True)
    assert [len(o) for o in outputs] == [max_tokens] * 4

    outputs, _ = run_serial(random_prompts, max_tokens, ignore_eos=False)
    assert all(0 < len(o) <= max_tokens for o in outputs)


def test_static_batch_matches_serial(hf_model):
    tokenizer = hf_model[1]
    prompts: list[str | list[int]] = PROMPTS + [tokenizer(p).input_ids for p in PROMPTS]

    serial_out, _ = run_serial(prompts, max_tokens=8)
    batched_out, _ = run_static_batch(prompts, max_tokens=8, batch_size=3)

    assert batched_out == serial_out
    for prompt, output in zip(PROMPTS, batched_out[: len(PROMPTS)], strict=True):
        assert output == hf_greedy(hf_model, prompt, 8)


def test_static_batch_ignore_eos_matches_serial():
    generator = torch.Generator().manual_seed(1)
    prompts = torch.randint(1, 50256, (5, 20), generator=generator).tolist()

    serial_out, _ = run_serial(prompts, max_tokens=12, ignore_eos=True)
    batched_out, _ = run_static_batch(prompts, max_tokens=12, batch_size=2, ignore_eos=True)

    assert batched_out == serial_out
    assert [len(o) for o in batched_out] == [12] * 5


def test_token_id_prompt_equals_text_prompt(hf_model):
    tokenizer = hf_model[1]
    text_out, _ = run_serial([PROMPTS[0]], max_tokens=8)
    ids_out, _ = run_serial([tokenizer(PROMPTS[0]).input_ids], max_tokens=8)
    assert ids_out == text_out


def test_static_batch_rejects_invalid_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        run_static_batch(PROMPTS, max_tokens=4, batch_size=0)
