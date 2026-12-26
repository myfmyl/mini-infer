"""Unit tests for T4-03: benchmark runner statistics (no model download).

The engine is replaced by a fake built on the real ``BlockManager`` and
``Sequence`` types so the block accounting exercised here is the real one.
"""

import argparse
import json
import time
from collections import deque

import pytest

from bench import run_bench
from bench.run_bench import build_parser, run_config
from mini_infer.cache.block_manager import BlockManager, OutOfBlocksError
from mini_infer.config import EngineConfig
from mini_infer.engine.sequence import Sequence, SequenceStatus


def make_args(config: str, **overrides) -> argparse.Namespace:
    argv = ["--config", config, "--pattern", "uniform", "--num-requests", "3"]
    for key, value in overrides.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return build_parser().parse_args(argv)


class FakeModelRunner:
    eos_token_id = 50256
    vocab_size = 50257


class FakeScheduler:
    def __init__(self) -> None:
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []


class FakeEngine:
    """Minimal FCFS / LIFO-preempting engine that emits deterministic tokens."""

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.block_manager = BlockManager(config.num_blocks, config.block_size)
        self.model_runner = FakeModelRunner()
        self.scheduler = FakeScheduler()
        self._num_requests = 0

    def add_request(self, prompt: list[int], max_tokens: int, *, ignore_eos=False) -> str:
        assert ignore_eos is True
        request_id = f"req-{self._num_requests}"
        self._num_requests += 1
        self.scheduler.waiting.append(
            Sequence(
                request_id=request_id,
                prompt_token_ids=list(prompt),
                max_tokens=max_tokens,
                ignore_eos=ignore_eos,
            )
        )
        return request_id

    def has_unfinished_requests(self) -> bool:
        waiting = self.scheduler.waiting
        running = self.scheduler.running
        return bool(waiting) or any(not s.is_finished for s in running)

    def step(self) -> list[Sequence]:
        scheduler, bm = self.scheduler, self.block_manager
        for seq in scheduler.running:
            if seq.is_finished:
                bm.free(seq)
        scheduler.running = [s for s in scheduler.running if not s.is_finished]

        admitted: list[Sequence] = []
        if self.config.continuous_batching or not scheduler.running:
            while scheduler.waiting and len(scheduler.running) < self.config.max_num_seqs:
                seq = scheduler.waiting[0]
                if not bm.can_allocate(seq.prompt_len):
                    break
                bm.ensure_capacity(seq, seq.prompt_len)
                scheduler.waiting.popleft()
                seq.status = SequenceStatus.RUNNING
                scheduler.running.append(seq)
                admitted.append(seq)
                seq.num_computed_tokens = seq.prompt_len
                self._emit(seq)

        for seq in list(scheduler.running):
            if any(seq is a for a in admitted):
                continue
            while True:
                try:
                    bm.ensure_capacity(seq, seq.num_computed_tokens + 1)
                except OutOfBlocksError:
                    victim = scheduler.running.pop()
                    bm.free(victim)
                    victim.status = SequenceStatus.WAITING
                    victim.num_computed_tokens = 0
                    victim.output_token_ids.clear()
                    victim.first_token_time = None
                    scheduler.waiting.appendleft(victim)
                    if victim is seq:
                        break
                else:
                    seq.num_computed_tokens += 1
                    self._emit(seq)
                    break

        finished = []
        for seq in scheduler.running:
            if seq.is_finished:
                continue
            if len(seq.output_token_ids) >= seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                seq.finish_reason = "length"
                seq.finish_time = time.perf_counter()
                finished.append(seq)
        return finished

    @staticmethod
    def _emit(seq: Sequence) -> None:
        seq.output_token_ids.append((len(seq.output_token_ids) * 7 + seq.prompt_len) % 1000)
        if seq.first_token_time is None:
            seq.first_token_time = time.perf_counter()


@pytest.fixture
def fake_engine(monkeypatch):
    monkeypatch.setattr(run_bench, "LLMEngine", FakeEngine)


def fixed_workload(monkeypatch, specs):
    monkeypatch.setattr(run_bench, "make_workload", lambda *a, **k: list(specs))


def test_engine_result_schema_and_block_accounting(fake_engine, monkeypatch):
    fixed_workload(
        monkeypatch,
        [run_bench.RequestSpec(prompt_len=10, output_len=6) for _ in range(3)],
    )
    args = make_args("E2", num_blocks=64, block_size=4, max_num_seqs=2)
    result = run_config(args)

    assert result["config"] == "E2"
    assert json.dumps(result, allow_nan=False)
    assert [r["output_len"] for r in result["per_request"]] == [6, 6, 6]
    assert [r["prompt_len"] for r in result["per_request"]] == [10, 10, 10]
    assert all(len(r["output_token_ids"]) == 6 for r in result["per_request"])
    assert result["total_output_tokens"] == 18
    assert result["wall_time_s"] > 0
    assert result["throughput_tok_s"] == pytest.approx(18 / result["wall_time_s"])
    assert result["ttft_s"]["p95"] >= result["ttft_s"]["mean"] >= 0
    assert result["tpot_s"]["p95"] >= 0
    assert result["latency_s"]["p95"] >= result["latency_s"]["p50"] >= 0
    for key in ("request_id", "prompt_len", "output_len", "latency_s", "ttft_s", "tpot_s"):
        assert key in result["per_request"][0]
    # Two sequences run concurrently, each holds ceil(15 / 4) = 4 blocks.
    assert result["peak_used_blocks"] == 8
    # Each finished sequence has 16 slots for 15 computed tokens.
    assert result["fragmentation_rate"] == pytest.approx(1 / 16)
    assert 0 < result["avg_block_utilization"] <= 8 / 64
    assert result["num_preemptions"] == 0
    assert result["env"]["platform"]


def test_static_mode_admits_only_when_idle(fake_engine, monkeypatch):
    fixed_workload(
        monkeypatch,
        [run_bench.RequestSpec(prompt_len=8, output_len=4) for _ in range(3)],
    )
    args = make_args("E1", num_blocks=64, block_size=4, max_num_seqs=2)
    result = run_config(args)
    assert result["config"] == "E1"
    assert result["peak_used_blocks"] == 6  # ceil(11 / 4) = 3 blocks x 2 sequences
    assert all(len(r["output_token_ids"]) == 4 for r in result["per_request"])


def test_preemption_is_counted_and_requests_still_complete(fake_engine, monkeypatch):
    fixed_workload(
        monkeypatch,
        [run_bench.RequestSpec(prompt_len=10, output_len=6) for _ in range(3)],
    )
    args = make_args("E2", num_blocks=7, block_size=4, max_num_seqs=2)
    result = run_config(args)

    assert result["num_preemptions"] >= 1
    assert result["num_admission_blocked_steps"] >= 1
    assert result["peak_used_blocks"] <= 7
    assert all(len(r["output_token_ids"]) == 6 for r in result["per_request"])
    # Greedy outputs are unaffected by preemption.
    baseline = run_config(make_args("E2", num_blocks=64, block_size=4, max_num_seqs=2))
    assert [r["output_token_ids"] for r in result["per_request"]] == [
        r["output_token_ids"] for r in baseline["per_request"]
    ]


class FakeHFConfig:
    eos_token_id = 50256
    vocab_size = 50257


@pytest.fixture
def fake_hf(monkeypatch):
    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(_name):
            return FakeHFConfig()

    monkeypatch.setattr(run_bench, "AutoConfig", FakeAutoConfig)


def test_b0_groups_by_output_length_and_restores_order(fake_hf, monkeypatch):
    specs = [
        run_bench.RequestSpec(prompt_len=4, output_len=2),
        run_bench.RequestSpec(prompt_len=4, output_len=3),
        run_bench.RequestSpec(prompt_len=4, output_len=2),
    ]
    fixed_workload(monkeypatch, specs)
    calls = []

    def fake_serial(prompts, max_tokens, **kwargs):
        assert kwargs["ignore_eos"] is True
        calls.append((len(prompts), max_tokens))
        return [[max_tokens] * max_tokens for _ in prompts], [0.5] * len(prompts), 0.5

    monkeypatch.setattr(run_bench, "run_serial_detailed", fake_serial)
    result = run_config(make_args("B0"))

    assert sorted(calls) == [(1, 3), (2, 2)]
    assert [r["output_len"] for r in result["per_request"]] == [2, 3, 2]
    assert result["per_request"][1]["output_token_ids"] == [3, 3, 3]
    assert result["wall_time_s"] == pytest.approx(1.0)
    assert result["latency_s"]["mean"] == pytest.approx(0.5)
    assert result["ttft_s"] is None and result["tpot_s"] is None
    assert result["peak_used_blocks"] is None
    assert result["fragmentation_rate"] is None


def test_b1_runs_batch_at_max_length_and_truncates(fake_hf, monkeypatch):
    specs = [
        run_bench.RequestSpec(prompt_len=4, output_len=2),
        run_bench.RequestSpec(prompt_len=4, output_len=4),
        run_bench.RequestSpec(prompt_len=4, output_len=1),
    ]
    fixed_workload(monkeypatch, specs)
    calls = []

    def fake_static(prompts, max_tokens, *, batch_size, **kwargs):
        assert kwargs["ignore_eos"] is True
        calls.append((len(prompts), max_tokens, batch_size))
        return [[max_tokens] * max_tokens for _ in prompts], [1.0] * len(prompts), 1.0

    monkeypatch.setattr(run_bench, "run_static_batch_detailed", fake_static)
    result = run_config(make_args("B1", max_num_seqs=2))

    assert calls == [(2, 4, 2), (1, 1, 2)]
    assert [r["output_token_ids"] for r in result["per_request"]] == [[4, 4], [4, 4, 4, 4], [1]]
    assert result["wall_time_s"] == pytest.approx(2.0)
    assert [r["latency_s"] for r in result["per_request"]] == [1.0, 1.0, 1.0]
