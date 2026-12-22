"""LLMEngine: request admission, iteration loop and sampling."""

from __future__ import annotations

from mini_infer.cache.block_manager import BlockManager
from mini_infer.config import EngineConfig
from mini_infer.engine.scheduler import Scheduler
from mini_infer.engine.sequence import Sequence
from mini_infer.metrics import RequestMetrics
from mini_infer.model.runner import ModelRunner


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
        ``config.max_model_len`` or the prompt is empty.
        """
        raise NotImplementedError("T3-03: LLMEngine.add_request")

    def has_unfinished_requests(self) -> bool:
        """True while at least one request has not finished.

        Same semantics as ``Scheduler.has_unfinished()``: requests that are
        FINISHED but awaiting block reclamation do not count.
        """
        raise NotImplementedError("T3-03: LLMEngine.has_unfinished_requests")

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
        raise NotImplementedError("T3-03: LLMEngine.step")

    def run(self) -> dict[str, Sequence]:
        """Loop ``step()`` until every request finishes; return id -> Sequence."""
        raise NotImplementedError("T3-03: LLMEngine.run")

    def request_metrics(self) -> list[RequestMetrics]:
        """Metrics snapshots for every request seen so far."""
        raise NotImplementedError("T3-03: LLMEngine.request_metrics")
