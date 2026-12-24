"""Iteration-level scheduler: continuous batching over a paged KV cache."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from mini_infer.cache.block_manager import BlockManager, OutOfBlocksError
from mini_infer.config import EngineConfig
from mini_infer.engine.sequence import Sequence, SequenceStatus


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
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        """True if any sequence is waiting or running.

        FINISHED sequences that have not been reclaimed yet do not count.
        """
        if self.waiting:
            return True
        return any(seq.status is not SequenceStatus.FINISHED for seq in self.running)

    def schedule(self) -> SchedulerOutput:
        """Plan one iteration according to the policy in the class docstring."""
        # 1. Reclaim finished sequences (their blocks are returned lazily here).
        running: list[Sequence] = []
        for seq in self.running:
            if seq.status is SequenceStatus.FINISHED:
                self.block_manager.free(seq)
            else:
                running.append(seq)
        self.running = running

        # 2. Admit from the head of waiting in FCFS order.
        prefill_seqs: list[Sequence] = []
        if self.config.continuous_batching or not self.running:
            while self.waiting and len(self.running) < self.config.max_num_seqs:
                seq = self.waiting[0]
                if not self.block_manager.can_allocate(seq.prompt_len):
                    break
                self.block_manager.ensure_capacity(seq, seq.prompt_len)
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
                prefill_seqs.append(seq)

        # 3. Reserve one fresh slot for every previously running sequence.
        #    Newly admitted sequences already have their prompt blocks and are
        #    prefetched by the engine in this iteration, so they do not decode.
        decode_seqs: list[Sequence] = []
        for seq in list(self.running):
            if any(seq is admitted for admitted in prefill_seqs):
                continue
            if not any(seq is active for active in self.running):
                continue  # preempted while handling an earlier candidate

            while True:
                try:
                    self.block_manager.ensure_capacity(seq, seq.num_computed_tokens + 1)
                except OutOfBlocksError:
                    # Reclaiming the current sequence alone would make no
                    # progress. A valid pool always has room for one request.
                    if len(self.running) == 1:
                        raise OutOfBlocksError(
                            f"cannot reserve a decode slot for {seq.request_id!r}"
                        ) from None

                    # LIFO victim: the most recently admitted active sequence.
                    victim = self.running.pop()
                    self.block_manager.free(victim)
                    victim.status = SequenceStatus.WAITING
                    victim.num_computed_tokens = 0
                    victim.output_token_ids.clear()
                    victim.first_token_time = None
                    victim.finish_time = None
                    victim.finish_reason = None
                    self.waiting.appendleft(victim)
                    prefill_seqs = [admitted for admitted in prefill_seqs if admitted is not victim]
                    if victim is seq:
                        break  # the current candidate itself was preempted
                else:
                    decode_seqs.append(seq)
                    break

        return SchedulerOutput(prefill_seqs=prefill_seqs, decode_seqs=decode_seqs)
