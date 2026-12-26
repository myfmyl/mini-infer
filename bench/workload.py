"""Synthetic offline request workloads for benchmarks."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class RequestSpec:
    prompt_len: int
    output_len: int


# Supported workload patterns (see docs/03-project-task-book.md §9.2)
PATTERNS = ("uniform", "short_in_long_out", "long_in_short_out", "mixed")

# (prompt_low, prompt_high, output_low, output_high), inclusive ranges.
_LENGTH_RANGES: dict[str, tuple[int, int, int, int]] = {
    "uniform": (64, 256, 64, 256),
    "short_in_long_out": (16, 64, 256, 512),
    "long_in_short_out": (512, 768, 16, 64),
}


def make_workload(pattern: str, num_requests: int, *, seed: int = 0) -> list[RequestSpec]:
    """Deterministically generate a list of request specs.

    Length choices per pattern (keep prompt_len + output_len <= 1024):
      uniform            prompt ~ U[64, 256],   output ~ U[64, 256]
      short_in_long_out  prompt ~ U[16, 64],    output ~ U[256, 512]
      long_in_short_out  prompt ~ U[512, 768],  output ~ U[16, 64]
      mixed              random mixture of the three above

    ``mixed`` picks one of the three base patterns per request with equal
    probability, so a mixed workload is reproducible from its seed alone.
    """
    if pattern not in PATTERNS:
        raise ValueError(f"unknown pattern {pattern!r}, expected one of {PATTERNS}")
    if num_requests < 0:
        raise ValueError(f"num_requests must be non-negative, got {num_requests}")
    rng = random.Random(seed)
    return [_sample_spec(rng, pattern) for _ in range(num_requests)]


def make_prompt_token_ids(spec: RequestSpec, vocab_size: int, *, seed: int) -> list[int]:
    """Deterministic random prompt token ids (no EOS; ids in ``[1, vocab_size - 2]``).

    ``vocab_size - 1`` is reserved for EOS (GPT-2: 50256). Two calls with the
    same ``spec.prompt_len``, ``vocab_size`` and ``seed`` return the same ids;
    benchmarks pass a distinct seed per request (for example ``seed=request_index``)
    to get different prompts of equal length.
    """
    if vocab_size < 3:
        raise ValueError(f"vocab_size must be at least 3 to exclude EOS, got {vocab_size}")
    rng = random.Random(seed)
    return [rng.randint(1, vocab_size - 2) for _ in range(spec.prompt_len)]


def _sample_spec(rng: random.Random, pattern: str) -> RequestSpec:
    if pattern == "mixed":
        pattern = rng.choice(tuple(_LENGTH_RANGES))
    prompt_low, prompt_high, output_low, output_high = _LENGTH_RANGES[pattern]
    return RequestSpec(
        prompt_len=rng.randint(prompt_low, prompt_high),
        output_len=rng.randint(output_low, output_high),
    )
