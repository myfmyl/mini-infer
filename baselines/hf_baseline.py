"""Reference baselines: plain HuggingFace generation, serial and static-batched."""

from __future__ import annotations

import time

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

_MODEL_CACHE: dict[tuple[str, str], tuple[GPT2LMHeadModel, GPT2TokenizerFast]] = {}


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
    the EOS stop condition is disabled (``eos_token_id=None`` passed to
    ``generate``) while EOS remains selectable as a normal token, matching the
    engine's ``ignore_eos`` semantics.

    Returns:
        (output token ids per request, total wall time in seconds)
    """
    outputs, _, wall_time_s = run_serial_detailed(
        prompts, max_tokens, model_name=model_name, ignore_eos=ignore_eos, device=device
    )
    return outputs, wall_time_s


def run_serial_detailed(
    prompts: list[str | list[int]],
    max_tokens: int,
    *,
    model_name: str = "gpt2",
    ignore_eos: bool = False,
    device: str = "cpu",
) -> tuple[list[list[int]], list[float], float]:
    """Same as :func:`run_serial`, additionally reporting per-request latency.

    Returns:
        (output token ids per request, per-request generate time in seconds,
        total wall time in seconds)
    """
    model, tokenizer = _get_model(model_name, device)
    gen_kwargs = _generate_kwargs(max_tokens, ignore_eos, model.config.eos_token_id)
    outputs: list[list[int]] = []
    latencies: list[float] = []
    start = time.perf_counter()
    with torch.no_grad():
        for prompt in prompts:
            input_ids, attention_mask = _prepare_inputs(prompt, tokenizer, device)
            request_start = time.perf_counter()
            generated = model.generate(
                input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs
            )
            latencies.append(time.perf_counter() - request_start)
            outputs.append(generated[0, input_ids.shape[1] :].tolist())
    return outputs, latencies, time.perf_counter() - start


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
    outputs, _, wall_time_s = run_static_batch_detailed(
        prompts,
        max_tokens,
        batch_size=batch_size,
        model_name=model_name,
        ignore_eos=ignore_eos,
        device=device,
    )
    return outputs, wall_time_s


def run_static_batch_detailed(
    prompts: list[str | list[int]],
    max_tokens: int,
    *,
    batch_size: int,
    model_name: str = "gpt2",
    ignore_eos: bool = False,
    device: str = "cpu",
) -> tuple[list[list[int]], list[float], float]:
    """Same as :func:`run_static_batch`, additionally reporting per-request latency.

    Every request is charged the wall time of the whole batch it belongs to
    (static batching: a short request waits for the longest one in its batch).

    Returns:
        (output token ids per request, per-request latency in seconds,
        total wall time in seconds)
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    model, tokenizer = _get_model(model_name, device)
    eos_token_id = model.config.eos_token_id
    gen_kwargs = _generate_kwargs(max_tokens, ignore_eos, eos_token_id)
    outputs: list[list[int]] = []
    latencies: list[float] = []
    start = time.perf_counter()
    with torch.no_grad():
        for begin in range(0, len(prompts), batch_size):
            chunk = prompts[begin : begin + batch_size]
            input_ids, attention_mask = _pad_batch(chunk, tokenizer, device)
            batch_start = time.perf_counter()
            generated = model.generate(
                input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs
            )
            batch_time = time.perf_counter() - batch_start
            # Left padding keeps the real prompt at the end of each row, so the
            # new tokens are exactly the ``max_tokens`` right-most columns.
            for row in generated[:, input_ids.shape[1] :].tolist():
                if not ignore_eos and eos_token_id is not None and eos_token_id in row:
                    row = row[: row.index(eos_token_id) + 1]
                outputs.append(row)
                latencies.append(batch_time)
    return outputs, latencies, time.perf_counter() - start


def _get_model(model_name: str, device: str) -> tuple[GPT2LMHeadModel, GPT2TokenizerFast]:
    """Load (and memoize) tokenizer + model so repeated calls do not pay the load cost."""
    key = (model_name, device)
    if key not in _MODEL_CACHE:
        tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
        model = GPT2LMHeadModel.from_pretrained(model_name, dtype=torch.float32)
        model.eval()
        model.requires_grad_(False)
        model.to(device)
        _MODEL_CACHE[key] = (model, tokenizer)
    return _MODEL_CACHE[key]


def _generate_kwargs(
    max_tokens: int, ignore_eos: bool, eos_token_id: int | None
) -> dict[str, object]:
    """``generate`` options shared by both baselines.

    ``ignore_eos`` clears ``eos_token_id`` so generation only stops at
    ``max_new_tokens``. Clearing it (instead of masking the EOS logit with
    ``min_new_tokens``) keeps EOS selectable as a normal greedy token, which
    matches the engine's ``ignore_eos`` semantics and preserves byte-for-byte
    agreement with E1/E2.
    """
    kwargs: dict[str, object] = {
        "do_sample": False,
        "max_new_tokens": max_tokens,
        "pad_token_id": eos_token_id,
    }
    if ignore_eos:
        kwargs["eos_token_id"] = None
    return kwargs


def _prepare_inputs(
    prompt: str | list[int], tokenizer: GPT2TokenizerFast, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """``[1, prompt_len]`` input ids and an all-ones attention mask."""
    if isinstance(prompt, str):
        input_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
    else:
        input_ids = torch.tensor([list(prompt)], dtype=torch.long)
    input_ids = input_ids.to(device)
    return input_ids, torch.ones_like(input_ids)


def _pad_batch(
    prompts: list[str | list[int]], tokenizer: GPT2TokenizerFast, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad a list of prompts to a common length.

    Padding uses ``tokenizer.pad_token_id`` (falls back to EOS: GPT-2 defines
    no pad token) and is masked out through ``attention_mask``.
    """
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    rows = [_single_row(prompt, tokenizer) for prompt in prompts]
    max_len = max(len(row) for row in rows)
    input_ids = torch.full((len(rows), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(rows), max_len), dtype=torch.long)
    for i, row in enumerate(rows):
        input_ids[i, max_len - len(row) :] = torch.tensor(row, dtype=torch.long)
        attention_mask[i, max_len - len(row) :] = 1
    return input_ids.to(device), attention_mask.to(device)


def _single_row(prompt: str | list[int], tokenizer: GPT2TokenizerFast) -> list[int]:
    if isinstance(prompt, str):
        return tokenizer(prompt, add_special_tokens=False).input_ids
    return list(prompt)
