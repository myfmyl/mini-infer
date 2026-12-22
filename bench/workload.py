"""Synthetic offline request workloads for benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestSpec:
    prompt_len: int
    output_len: int


# Supported workload patterns (see docs/03-project-task-book.md §9.2)
PATTERNS = ("uniform", "short_in_long_out", "long_in_short_out", "mixed")


def make_workload(pattern: str, num_requests: int, *, seed: int = 0) -> list[RequestSpec]:
    """Deterministically generate a list of request specs.

    Length choices per pattern (keep prompt_len + output_len <= 1024):
      uniform            prompt ~ U[64, 256],   output ~ U[64, 256]
      short_in_long_out  prompt ~ U[16, 64],    output ~ U[256, 512]
      long_in_short_out  prompt ~ U[512, 768],  output ~ U[16, 64]
      mixed              random mixture of the three above
    """
    raise NotImplementedError("T4-02: make_workload")


def make_prompt_token_ids(spec: RequestSpec, vocab_size: int, *, seed: int) -> list[int]:
    """Deterministic random prompt token ids (no EOS; ids in ``[1, vocab_size - 1]``)."""
    raise NotImplementedError("T4-02: make_prompt_token_ids")
