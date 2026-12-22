"""End-to-end acceptance tests: greedy outputs must match HuggingFace exactly.

These tests download GPT-2 (124M) and are marked ``model``; run them with
``uv run pytest -m model`` before merging integration work.
"""

import pytest
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from mini_infer.config import EngineConfig
from mini_infer.engine.engine import LLMEngine

pytestmark = pytest.mark.model

PROMPTS = ["Hello, my name is", "The capital of France is"]


def hf_greedy(model_name: str, prompt: str, max_tokens: int) -> list[int]:
    tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name).eval()
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(
            ids,
            max_new_tokens=max_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    return out[0, ids.shape[1] :].tolist()


@pytest.mark.parametrize("block_size", [4, 16])
def test_engine_matches_hf_greedy(block_size):
    config = EngineConfig(block_size=block_size, num_blocks=128, max_num_seqs=2)
    engine = LLMEngine(config)
    rids = [engine.add_request(p, max_tokens=8) for p in PROMPTS]
    results = engine.run()

    for prompt, rid in zip(PROMPTS, rids, strict=True):
        expected = hf_greedy(config.model_name, prompt, 8)
        assert results[rid].output_token_ids == expected


def test_continuous_batching_preserves_outputs():
    prompts = PROMPTS + ["Once upon a time", "The quick brown fox jumps over"]

    serial_cfg = EngineConfig(num_blocks=256, max_num_seqs=1)
    serial = LLMEngine(serial_cfg)
    serial_ids = [serial.add_request(p, max_tokens=8) for p in prompts]
    serial_out = serial.run()

    batched_cfg = EngineConfig(num_blocks=256, max_num_seqs=4)
    batched = LLMEngine(batched_cfg)
    batched_ids = [batched.add_request(p, max_tokens=8) for p in prompts]
    batched_out = batched.run()

    for s_id, b_id in zip(serial_ids, batched_ids, strict=True):
        assert batched_out[b_id].output_token_ids == serial_out[s_id].output_token_ids
