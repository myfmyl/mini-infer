"""Token sampling (v0: greedy only)."""

from __future__ import annotations

from torch import Tensor


def sample_next_token(logits: Tensor) -> list[int]:
    """Pick the next token id from ``[batch, vocab]`` logits.

    v0 implements greedy decoding (``argmax`` per row) so outputs are
    deterministic and can be compared token-for-token with
    ``transformers.GPT2LMHeadModel.generate(do_sample=False)``.
    """
    raise NotImplementedError("T3-01: sample_next_token")
