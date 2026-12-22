"""Reference baselines: plain HuggingFace generation, serial and static-batched."""

from __future__ import annotations


def run_serial(
    prompts: list[str | list[int]],
    max_tokens: int,
    *,
    model_name: str = "gpt2",
    ignore_eos: bool = False,
    device: str = "cpu",
) -> tuple[list[list[int]], float]:
    """B0 baseline: run ``generate`` one prompt at a time.

    Uses greedy decoding (``do_sample=False``). When ``ignore_eos`` is True,
    generation must run the full ``max_tokens`` (e.g. temporarily replace
    ``eos_token_id`` with a never-generated id / pass ``min_new_tokens``;
    document the trick you choose in the report).

    Returns:
        (output token ids per request, total wall time in seconds)
    """
    raise NotImplementedError("T4-01: run_serial")


def run_static_batch(
    prompts: list[str | list[int]],
    max_tokens: int,
    *,
    batch_size: int,
    model_name: str = "gpt2",
    ignore_eos: bool = False,
    device: str = "cpu",
) -> tuple[list[list[int]], float]:
    """B1 baseline: classic static batching of ``batch_size`` prompts.

    A batch only finishes when every sequence in it is done (padding waste
    is part of the baseline's cost). Returns output token ids without padding
    and the total wall time.
    """
    raise NotImplementedError("T4-01: run_static_batch")
