"""Per-request latency metrics computed from engine timestamps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mini_infer.engine.sequence import Sequence


@dataclass(frozen=True)
class RequestMetrics:
    request_id: str
    prompt_len: int
    output_len: int
    arrival_time: float
    first_token_time: float | None
    finish_time: float | None

    @property
    def ttft(self) -> float | None:
        """Time to first token: ``first_token_time - arrival_time``."""
        if self.first_token_time is None:
            return None
        return self.first_token_time - self.arrival_time

    @property
    def latency(self) -> float | None:
        if self.finish_time is None:
            return None
        return self.finish_time - self.arrival_time

    @property
    def tpot(self) -> float | None:
        """Average time per output token after the first one."""
        if self.first_token_time is None or self.finish_time is None:
            return None
        if self.output_len <= 1:
            return 0.0
        return (self.finish_time - self.first_token_time) / (self.output_len - 1)

    @classmethod
    def from_sequence(cls, seq: Sequence) -> RequestMetrics:
        return cls(
            request_id=seq.request_id,
            prompt_len=seq.prompt_len,
            output_len=len(seq.output_token_ids),
            arrival_time=seq.arrival_time,
            first_token_time=seq.first_token_time,
            finish_time=seq.finish_time,
        )
