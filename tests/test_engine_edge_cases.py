"""T3-04: engine validation, ignore_eos, concurrency, preemption and metrics."""

import pytest
import torch

from mini_infer.config import EngineConfig
from mini_infer.engine.engine import LLMEngine
from mini_infer.engine.sequence import SequenceStatus
from mini_infer.model.runner import ModelRunner

pytestmark = pytest.mark.model


def _eos_logits(batch_size: int, eos_id: int = 50256) -> torch.Tensor:
    logits = torch.zeros(batch_size, 50257, dtype=torch.float32)
    logits[:, eos_id] = 100.0
    return logits


def _fake_prefill_eos(seqs):
    return _eos_logits(len(seqs))


def _fake_decode_eos(seqs):
    return _eos_logits(len(seqs))


def test_add_request_rejects_invalid_arguments():
    engine = LLMEngine(EngineConfig(block_size=4, num_blocks=64, max_model_len=32))

    with pytest.raises(ValueError):
        engine.add_request("", 2)
    with pytest.raises(ValueError):
        engine.add_request([], 2)
    with pytest.raises(ValueError):
        engine.add_request([1, 2, 3], 0)
    with pytest.raises(ValueError):
        engine.add_request([1, 2, 3], -1)
    with pytest.raises(ValueError):
        engine.add_request([1] * 30, 3)  # 30 + 3 > max_model_len=32

    # Exact boundary is allowed; custom ids are honoured and cannot clash.
    rid = engine.add_request([1] * 30, 2, request_id="boundary")
    assert rid == "boundary"
    assert engine.has_unfinished_requests()
    with pytest.raises(ValueError):
        engine.add_request([1], 1, request_id="boundary")


def test_add_request_rejects_requests_exceeding_block_pool():
    # Pool holds 4 * 4 = 16 token slots; a request needing 18 tokens (5 blocks)
    # exceeds pool capacity even though 18 <= max_model_len = 32.
    engine = LLMEngine(EngineConfig(block_size=4, num_blocks=4, max_model_len=32))

    with pytest.raises(ValueError):
        engine.add_request([1] * 8, 10)
    # A small request that fits in the pool is still admitted.
    assert engine.add_request([1, 2, 3], 4) == "req-0"


def test_add_request_accepts_token_ids_and_generates_default_ids():
    engine = LLMEngine(EngineConfig(block_size=4, num_blocks=16, max_model_len=64))

    rid0 = engine.add_request([11, 22, 33], max_tokens=2)
    rid_custom = engine.add_request([44], max_tokens=1, request_id="mine")
    rid1 = engine.add_request([55], max_tokens=1)

    assert (rid0, rid_custom, rid1) == ("req-0", "mine", "req-1")
    seqs = list(engine.scheduler.waiting)
    assert [s.prompt_token_ids for s in seqs] == [[11, 22, 33], [44], [55]]
    assert [s.max_tokens for s in seqs] == [2, 1, 1]
    assert all(s.status is SequenceStatus.WAITING for s in seqs)


def test_ignore_eos_keeps_exact_max_tokens(monkeypatch):
    monkeypatch.setattr(ModelRunner, "eos_token_id", property(lambda self: 50256))
    engine = LLMEngine(EngineConfig(block_size=4, num_blocks=16, max_model_len=64))
    monkeypatch.setattr(engine.model_runner, "prefill", _fake_prefill_eos)
    monkeypatch.setattr(engine.model_runner, "decode", _fake_decode_eos)

    rid = engine.add_request([10, 20, 30], max_tokens=4, ignore_eos=True)
    results = engine.run()
    seq = results[rid]

    assert seq.output_token_ids == [50256] * 4
    assert seq.num_output_tokens == 4
    assert seq.num_computed_tokens == 3 + (4 - 1)
    assert seq.finish_reason == "length"
    assert seq.status is SequenceStatus.FINISHED
    assert not engine.has_unfinished_requests()


def test_eos_stops_prefill_or_decode_when_ignore_eos_is_false(monkeypatch):
    monkeypatch.setattr(ModelRunner, "eos_token_id", property(lambda self: 50256))
    engine = LLMEngine(EngineConfig(block_size=4, num_blocks=16, max_model_len=64))
    monkeypatch.setattr(engine.model_runner, "prefill", _fake_prefill_eos)
    monkeypatch.setattr(engine.model_runner, "decode", _fake_decode_eos)

    rid = engine.add_request([10, 20, 30], max_tokens=5, ignore_eos=False)
    seq = engine.run()[rid]

    assert seq.output_token_ids == [50256]
    assert seq.num_computed_tokens == 3  # prompt KV only; EOS not fed back
    assert seq.finish_reason == "stop"
    assert seq.first_token_time is not None and seq.finish_time is not None
    assert seq.first_token_time <= seq.finish_time

    # Second request: first token non-EOS from prefill, then EOS from decode.
    decode_calls = []

    def prefill_then_decode_prefill(seqs):
        logits = torch.zeros(len(seqs), 50257)
        logits[:, 123] = 10.0
        return logits

    def prefill_then_decode_decode(seqs):
        decode_calls.append(len(seqs))
        return _eos_logits(len(seqs))

    monkeypatch.setattr(engine.model_runner, "prefill", prefill_then_decode_prefill)
    monkeypatch.setattr(engine.model_runner, "decode", prefill_then_decode_decode)
    rid2 = engine.add_request([10, 20, 30], max_tokens=5, ignore_eos=False)
    seq2 = engine.run()[rid2]

    assert seq2.output_token_ids == [123, 50256]
    assert seq2.num_computed_tokens == 3 + 1
    assert seq2.finish_reason == "stop"
    assert decode_calls == [1]


def test_variable_length_concurrency_matches_serial_greedy():
    prompts = [
        "Hello, my name is",
        "The capital of France is",
        "Once upon a time",
        "To be or not to be",
    ]
    lengths = [5, 8, 4, 6]

    serial_cfg = EngineConfig(block_size=4, num_blocks=64, max_num_seqs=1, max_model_len=64)
    serial = LLMEngine(serial_cfg)
    serial_rids = [
        serial.add_request(p, max_tokens=n) for p, n in zip(prompts, lengths, strict=True)
    ]
    serial_out = serial.run()
    expected = [serial_out[rid].output_token_ids for rid in serial_rids]

    for continuous in (True, False):
        cfg = EngineConfig(
            block_size=4,
            num_blocks=64,
            max_num_seqs=4,
            max_model_len=64,
            continuous_batching=continuous,
        )
        engine = LLMEngine(cfg)
        rids = [engine.add_request(p, max_tokens=n) for p, n in zip(prompts, lengths, strict=True)]
        out = engine.run()

        assert [out[rid].output_token_ids for rid in rids] == expected
        assert [out[rid].num_output_tokens for rid in rids] == lengths


def test_tight_block_pool_triggers_preemption_and_preserves_outputs():
    prompts = [[11, 22], [33, 44], [55, 66]]
    max_tokens = 5

    tight_cfg = EngineConfig(
        block_size=2,
        num_blocks=4,
        max_num_seqs=3,
        max_model_len=8,
    )
    tight = LLMEngine(tight_cfg)
    tight_rids = [tight.add_request(p, max_tokens=max_tokens) for p in prompts]

    preemptions = 0
    seen_running: set[str] = set()
    while tight.has_unfinished_requests():
        tight.step()
        for seq in tight.scheduler.waiting:
            if seq.request_id in seen_running:
                preemptions += 1
                seen_running.remove(seq.request_id)
        seen_running.update(
            seq.request_id for seq in tight.scheduler.running if not seq.is_finished
        )
    tight_results = [tight._requests[rid].output_token_ids for rid in tight_rids]
    for rid in tight_rids:
        assert tight._requests[rid].finish_reason == "length"

    roomy_cfg = EngineConfig(
        block_size=2,
        num_blocks=32,
        max_num_seqs=3,
        max_model_len=8,
    )
    roomy = LLMEngine(roomy_cfg)
    roomy_rids = [roomy.add_request(p, max_tokens=max_tokens) for p in prompts]
    roomy_results = roomy.run()

    assert preemptions > 0
    assert tight_results == [roomy_results[rid].output_token_ids for rid in roomy_rids]
    assert [len(out) for out in tight_results] == [max_tokens] * len(prompts)
    # Every block is back in the pool once the remaining FINISHED entries are reclaimed.
    tight.step()
    assert tight.block_manager.num_free_blocks == tight.config.num_blocks


def test_request_metrics_are_complete_and_nonnegative():
    engine = LLMEngine(EngineConfig(block_size=4, num_blocks=32, max_num_seqs=3, max_model_len=64))
    prompts = [[1, 2, 3], [4, 5, 6, 7], [8, 9]]
    lengths = [4, 1, 6]
    rids = [
        engine.add_request(p, max_tokens=n, ignore_eos=True)
        for p, n in zip(prompts, lengths, strict=True)
    ]
    engine.run()

    metrics = engine.request_metrics()
    assert [m.request_id for m in metrics] == rids
    for m, p, n in zip(metrics, prompts, lengths, strict=True):
        assert m.prompt_len == len(p)
        assert m.output_len == n
        assert m.first_token_time is not None
        assert m.finish_time is not None
        assert m.ttft is not None and m.ttft >= 0
        assert m.tpot is not None and m.tpot >= 0
        assert m.latency is not None and m.latency >= m.ttft
        if n == 1:
            assert m.tpot == 0.0
