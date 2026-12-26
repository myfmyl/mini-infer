"""Acceptance tests for T3-01: greedy sampling and Sequence token helpers."""

import torch

from mini_infer.engine.sequence import Sequence
from mini_infer.sampling import sample_next_token


def test_sample_next_token_single_row():
    logits = torch.tensor([[-2.0, -0.5, -1.0]])

    assert sample_next_token(logits) == [1]


def test_sample_next_token_batch_rows_and_ties():
    logits = torch.tensor(
        [
            [1.0, 3.0, 2.0],
            [0.5, -1.0, 4.0],
            [5.0, 5.0, 1.0],
        ]
    )

    result = sample_next_token(logits)

    assert result == [1, 2, 0]
    assert all(type(token) is int for token in result)


def test_last_token_id_without_output_uses_prompt_tail():
    seq = Sequence(request_id="req-0", prompt_token_ids=[11, 22, 33], max_tokens=4)

    assert seq.last_token_id == 33


def test_last_token_id_with_output_uses_latest_sampled_token():
    seq = Sequence(
        request_id="req-0",
        prompt_token_ids=[11, 22, 33],
        max_tokens=4,
        output_token_ids=[77],
    )
    assert seq.last_token_id == 77

    seq.output_token_ids.append(88)

    assert seq.last_token_id == 88
