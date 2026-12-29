"""LLMEngine: request admission, iteration loop and sampling."""

from __future__ import annotations

import time

from mini_infer.cache.block_manager import BlockManager
from mini_infer.config import EngineConfig
from mini_infer.engine.scheduler import Scheduler
from mini_infer.engine.sequence import Sequence, SequenceStatus
from mini_infer.metrics import RequestMetrics
from mini_infer.model.runner import ModelRunner
from mini_infer.sampling import sample_next_token


class LLMEngine:
    """High-level entry point: add requests, step the scheduler, collect outputs.

    Request lifecycle (T3-03):
        ``add_request`` -> WAITING (in scheduler.waiting)
        ``schedule()`` admits -> RUNNING, prefill
        prefill -> ``num_computed_tokens = prompt_len``; sample token #1 (set
            ``first_token_time`` when the first output token is appended)
        decode steps -> sample tokens #2.. until ``len(output) == max_tokens``
            (``finish_reason = "length"``) or EOS sampled with
            ``ignore_eos=False`` (``finish_reason = "stop"``); set
            ``status = FINISHED`` and ``finish_time``.
        FINISHED sequences are reclaimed by the scheduler on the next step.
    """

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.block_manager = BlockManager(
            num_blocks=config.num_blocks, block_size=config.block_size
        )
        self.model_runner = ModelRunner(config)
        self.scheduler = Scheduler(config, self.block_manager)
        self._next_request_id = 0
        self._requests: dict[str, Sequence] = {}

    def add_request(
        self,
        prompt: str | list[int],
        max_tokens: int,
        *,
        request_id: str | None = None,
        ignore_eos: bool = False,
    ) -> str:
        """Create and enqueue a request. Returns its request id.

        ``prompt`` is either text (tokenized via ``ModelRunner.encode``) or
        already-tokenized ids (used by benchmarks for exact prompt lengths).
        Raises ``ValueError`` if ``len(prompt_ids) + max_tokens`` exceeds
        ``config.max_model_len``, if the request cannot fit in ``num_blocks``
        physical blocks, or if the prompt is empty.

        Pool capacity is checked per request (``prompt_len + max_tokens``) rather
        than against the global ``max_model_len`` ceiling: any admitted request
        then needs at most ``ceil((prompt_len + max_tokens) / block_size) <=
        num_blocks`` blocks for its whole lifetime and can never hit
        ``OutOfBlocksError`` when running alone. Checking ``max_model_len``
        instead would reject short requests under small block pools and break
        ``test_engine_equivalence.py`` (``block_size=4, num_blocks=128``) and
        ``test_bench_consistency.py`` (``block_size=4, num_blocks=32``).
        """
        prompt_token_ids = (
            list(self.model_runner.encode(prompt)) if isinstance(prompt, str) else list(prompt)
        )
        if not prompt_token_ids:
            raise ValueError("prompt must not be empty")
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        if len(prompt_token_ids) + max_tokens > self.config.max_model_len:
            raise ValueError(
                f"prompt_len + max_tokens ({len(prompt_token_ids)} + {max_tokens}) "
                f"exceeds max_model_len ({self.config.max_model_len})"
            )
        total_tokens = len(prompt_token_ids) + max_tokens
        if self.block_manager.blocks_needed(total_tokens) > self.config.num_blocks:
            raise ValueError(
                f"prompt_len + max_tokens ({total_tokens} tokens) needs "
                f"{self.block_manager.blocks_needed(total_tokens)} blocks, "
                f"exceeding num_blocks={self.config.num_blocks} "
                f"(block_size={self.config.block_size})"
            )

        if request_id is None:
            while f"req-{self._next_request_id}" in self._requests:
                self._next_request_id += 1
            request_id = f"req-{self._next_request_id}"
            self._next_request_id += 1
        elif request_id in self._requests:
            raise ValueError(f"duplicate request_id: {request_id!r}")

        seq = Sequence(
            request_id=request_id,
            prompt_token_ids=prompt_token_ids,
            max_tokens=max_tokens,
            arrival_time=time.perf_counter(),
            ignore_eos=ignore_eos,
        )
        self._requests[request_id] = seq
        self.scheduler.add(seq)
        return request_id

    def has_unfinished_requests(self) -> bool:
        """True while at least one request has not finished.

        Same semantics as ``Scheduler.has_unfinished()``: requests that are
        FINISHED but awaiting block reclamation do not count.
        """
        return self.scheduler.has_unfinished()

    def step(self) -> list[Sequence]:
        """Run one iteration of the engine; returns sequences finished by it.

        Order inside one step::

            out = scheduler.schedule()
            if out.prefill_seqs:
                logits = model_runner.prefill(out.prefill_seqs)
                seq.num_computed_tokens = seq.prompt_len
                sample token #1
            if out.decode_seqs:
                logits = model_runner.decode(out.decode_seqs)
                seq.num_computed_tokens += 1
                sample next token
            apply stop conditions and record timestamps
        """
        out = self.scheduler.schedule()
        finished: list[Sequence] = []

        if out.prefill_seqs:
            logits = self.model_runner.prefill(out.prefill_seqs)
            tokens = sample_next_token(logits)
            for seq, token in zip(out.prefill_seqs, tokens, strict=True):
                seq.num_computed_tokens = seq.prompt_len
                self._accept_token(seq, token)
                if seq.is_finished:
                    finished.append(seq)

        if out.decode_seqs:
            logits = self.model_runner.decode(out.decode_seqs)
            tokens = sample_next_token(logits)
            for seq, token in zip(out.decode_seqs, tokens, strict=True):
                seq.num_computed_tokens += 1
                self._accept_token(seq, token)
                if seq.is_finished:
                    finished.append(seq)

        return finished

    def _accept_token(self, seq: Sequence, token_id: int) -> None:
        seq.output_token_ids.append(token_id)
        now = time.perf_counter()
        if seq.first_token_time is None:
            seq.first_token_time = now

        reason: str | None = None
        if len(seq.output_token_ids) >= seq.max_tokens:
            reason = "length"
        elif not seq.ignore_eos and token_id == self.model_runner.eos_token_id:
            reason = "stop"

        if reason is not None:
            seq.status = SequenceStatus.FINISHED
            seq.finish_reason = reason
            seq.finish_time = now

    def run(self) -> dict[str, Sequence]:
        """Loop ``step()`` until every request finishes; return id -> Sequence."""
        while self.has_unfinished_requests():
            self.step()
        return dict(self._requests)

    def request_metrics(self) -> list[RequestMetrics]:
        """Metrics snapshots for every request seen so far."""
        return [RequestMetrics.from_sequence(seq) for seq in self._requests.values()]
