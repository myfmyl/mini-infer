"""Iteration-level scheduler: continuous batching over a paged KV cache."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from mini_infer.cache.block_manager import BlockManager
from mini_infer.config import EngineConfig
from mini_infer.engine.sequence import Sequence


@dataclass
class SchedulerOutput:
    """What one engine iteration must run.

    ``prefill_seqs``: sequences admitted in this iteration (status RUNNING,
    prompt blocks already allocated). The engine runs ``ModelRunner.prefill``
    on them and samples their first token.

    ``decode_seqs``: previously running sequences that get one decode step
    in this iteration. The engine runs ``ModelRunner.decode`` on them.

    A sequence never appears in both lists in the same iteration.
    """

    prefill_seqs: list[Sequence] = field(default_factory=list)
    decode_seqs: list[Sequence] = field(default_factory=list)


class Scheduler:
    """Owns waiting / running queues and decides the work of each step.

    Policy (full contract in ``docs/03-project-task-book.md`` §6.7):

    1. **Reclaim**: sequences with status FINISHED are removed from
       ``running`` and their blocks are freed.
    2. **Admit**: pop from the head of ``waiting`` while
       ``len(running) < max_num_seqs`` and the prompt fits in free blocks;
       allocate prompt blocks, mark RUNNING and put the sequence in
       ``prefill_seqs``. If the head cannot be admitted, stop (FCFS, no
       head-of-line bypass).
    3. **Decode**: every remaining running sequence needs capacity for
       ``seq.num_computed_tokens + 1`` tokens. If blocks are missing, preempt
       the last running sequence (LIFO): free its blocks, reset it to WAITING
       (``num_computed_tokens = 0``, empty ``output_token_ids`` and
       ``block_table``, ``first_token_time = None``), put it at the front of
       ``waiting`` and drop it from this iteration; retry until all remaining
       sequences fit.
    4. **Static-batching mode** (``config.continuous_batching is False``):
       admit a fresh batch only when ``running`` is empty, and never admit
       new sequences while any sequence is running. Used as the E1 ablation
       baseline for continuous batching.
    """

    def __init__(self, config: EngineConfig, block_manager: BlockManager) -> None:
        self.config = config
        self.block_manager = block_manager
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []

    def add(self, seq: Sequence) -> None:
        """Enqueue a WAITING sequence at the back of the waiting queue."""
        raise NotImplementedError("T3-02: Scheduler.add")

    def has_unfinished(self) -> bool:
        """True if any sequence is waiting or running.

        FINISHED sequences that have not been reclaimed yet do not count.
        """
        raise NotImplementedError("T3-02: Scheduler.has_unfinished")

    def schedule(self) -> SchedulerOutput:
        """Plan one iteration according to the policy in the class docstring."""
        raise NotImplementedError("T3-02: Scheduler.schedule")
