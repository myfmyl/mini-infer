"""Sequence (request) state shared by the scheduler, model runner and engine."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum


class SequenceStatus(str, Enum):  # noqa: UP042 - keep existing str/Enum semantics
    WAITING = "waiting"  # in scheduler.waiting, no KV blocks allocated
    RUNNING = "running"  # admitted, owns KV blocks
    FINISHED = "finished"  # stop condition reached; blocks freed on next schedule()


@dataclass
class Sequence:
    """One generation request and its live decoding state.

    Token / KV accounting:
        ``num_computed_tokens`` is the number of tokens whose KV entries are
        already written into the pool (positions ``0 .. num_computed_tokens - 1``).
        After prefill it equals ``prompt_len``. Each decode step consumes
        ``last_token_id`` at position ``num_computed_tokens``, writes its KV
        entry, and increments ``num_computed_tokens`` by one.

        ``output_token_ids`` holds every token sampled so far. Its last element
        is the pending input of the next decode step; before the first decode
        step it is the first sampled token produced by prefill.
    """

    request_id: str
    prompt_token_ids: list[int]
    max_tokens: int
    arrival_time: float = field(default_factory=time.perf_counter)
    ignore_eos: bool = False
    status: SequenceStatus = SequenceStatus.WAITING
    block_table: list[int] = field(default_factory=list)
    output_token_ids: list[int] = field(default_factory=list)
    num_computed_tokens: int = 0
    finish_reason: str | None = None  # "stop" (EOS) or "length"
    first_token_time: float | None = None
    finish_time: float | None = None

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def last_token_id(self) -> int:
        """Token fed to the next decode step."""
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED
