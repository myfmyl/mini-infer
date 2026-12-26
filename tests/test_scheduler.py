"""Acceptance tests for T3-02: scheduler admission, continuous batching, preemption."""

import pytest

from mini_infer.cache.block_manager import BlockManager, OutOfBlocksError
from mini_infer.config import EngineConfig
from mini_infer.engine.scheduler import Scheduler
from mini_infer.engine.sequence import Sequence, SequenceStatus


def make_seq(request_id: str, prompt_len: int, max_tokens: int = 8) -> Sequence:
    return Sequence(
        request_id=request_id,
        prompt_token_ids=[1] * prompt_len,
        max_tokens=max_tokens,
    )


def simulate_prefill(seq: Sequence) -> None:
    """Pretend ModelRunner.prefill + first sampling ran for this sequence."""
    seq.num_computed_tokens = seq.prompt_len
    seq.output_token_ids.append(99)


def test_admission_respects_max_num_seqs_and_fcfs():
    config = EngineConfig(block_size=4, num_blocks=8, max_num_seqs=2)
    bm = BlockManager(num_blocks=8, block_size=4)
    sched = Scheduler(config, bm)
    for rid in ("a", "b", "c"):
        sched.add(make_seq(rid, prompt_len=4))

    out = sched.schedule()
    assert [s.request_id for s in out.prefill_seqs] == ["a", "b"]
    assert out.decode_seqs == []
    assert [s.request_id for s in sched.running] == ["a", "b"]
    assert [s.request_id for s in sched.waiting] == ["c"]
    assert all(s.status is SequenceStatus.RUNNING for s in out.prefill_seqs)
    assert bm.num_used_blocks == 2  # 4 tokens each with block_size 4 -> 1 block


def test_admission_stops_when_head_does_not_fit():
    config = EngineConfig(block_size=4, num_blocks=2, max_num_seqs=2)
    bm = BlockManager(num_blocks=2, block_size=4)
    sched = Scheduler(config, bm)
    sched.add(make_seq("big1", prompt_len=8))  # 2 blocks
    sched.add(make_seq("big2", prompt_len=8))  # 2 blocks, cannot fit
    sched.add(make_seq("small", prompt_len=4))  # would fit, but FCFS -> no bypass

    out = sched.schedule()
    assert [s.request_id for s in out.prefill_seqs] == ["big1"]
    assert [s.request_id for s in sched.waiting] == ["big2", "small"]


def test_continuous_batching_reclaims_finished_and_admits_next():
    config = EngineConfig(block_size=4, num_blocks=8, max_num_seqs=2)
    bm = BlockManager(num_blocks=8, block_size=4)
    sched = Scheduler(config, bm)
    for rid in ("a", "b", "c"):
        sched.add(make_seq(rid, prompt_len=4))

    sched.schedule()  # admits a, b
    for seq in sched.running:
        simulate_prefill(seq)  # 4 computed tokens, first output token pending

    out = sched.schedule()
    assert out.prefill_seqs == []
    assert [s.request_id for s in out.decode_seqs] == ["a", "b"]

    # "a" finishes; the next iteration reclaims it and admits "c" right away,
    # while "b" keeps decoding in the same iteration.
    a = sched.running[0]
    a.status = SequenceStatus.FINISHED
    out = sched.schedule()

    assert [s.request_id for s in out.prefill_seqs] == ["c"]
    assert [s.request_id for s in out.decode_seqs] == ["b"]
    assert a.block_table == []
    assert [s.request_id for s in sched.running] == ["b", "c"]
    # b: 2 blocks (grew for token #5); c: 1 block (prompt of 4)
    assert bm.num_used_blocks == 3


def test_preemption_returns_last_sequence_to_waiting_front():
    config = EngineConfig(block_size=2, num_blocks=2, max_num_seqs=2)
    bm = BlockManager(num_blocks=2, block_size=2)
    sched = Scheduler(config, bm)
    sched.add(make_seq("a", prompt_len=2))
    sched.add(make_seq("b", prompt_len=2))

    out = sched.schedule()
    assert [s.request_id for s in out.prefill_seqs] == ["a", "b"]
    for seq in sched.running:
        simulate_prefill(seq)  # 2 computed tokens each, pool is full (2 blocks)

    out = sched.schedule()
    # a needs a 2nd block for token #3; pool is full -> preempt last running (b).
    a = out.decode_seqs[0]
    assert [s.request_id for s in out.decode_seqs] == ["a"]
    assert out.prefill_seqs == []
    assert [s.request_id for s in sched.waiting] == ["b"]
    assert [s.request_id for s in sched.running] == ["a"]
    b = sched.waiting[0]
    assert b.status is SequenceStatus.WAITING
    assert b.block_table == []
    assert b.output_token_ids == []
    assert b.num_computed_tokens == 0
    assert b.first_token_time is None
    assert len(a.block_table) == 2
    assert bm.num_free_blocks == 0


def test_static_batching_only_admits_when_idle():
    config = EngineConfig(block_size=4, num_blocks=8, max_num_seqs=2, continuous_batching=False)
    bm = BlockManager(num_blocks=8, block_size=4)
    sched = Scheduler(config, bm)
    for rid in ("a", "b", "c"):
        sched.add(make_seq(rid, prompt_len=4))

    out = sched.schedule()
    assert [s.request_id for s in out.prefill_seqs] == ["a", "b"]
    for seq in sched.running:
        simulate_prefill(seq)

    # One slot frees up, but static batching must NOT admit "c" yet.
    sched.running[0].status = SequenceStatus.FINISHED
    out = sched.schedule()
    assert out.prefill_seqs == []
    assert [s.request_id for s in out.decode_seqs] == ["b"]

    # Once the whole batch is finished, the next batch ("c") is admitted.
    sched.running[0].status = SequenceStatus.FINISHED
    out = sched.schedule()
    assert [s.request_id for s in out.prefill_seqs] == ["c"]
    assert out.decode_seqs == []


def test_has_unfinished_ignores_finished_but_unreclaimed_sequences():
    config = EngineConfig(block_size=4, num_blocks=4, max_num_seqs=1)
    sched = Scheduler(config, BlockManager(num_blocks=4, block_size=4))

    assert not sched.has_unfinished()

    sched.add(make_seq("a", prompt_len=4))
    assert sched.has_unfinished()

    sched.schedule()
    a = sched.running[0]
    a.status = SequenceStatus.FINISHED

    assert not sched.has_unfinished()
    assert a.block_table != []
    sched.schedule()
    assert a.block_table == []
    assert sched.block_manager.num_free_blocks == 4
    assert not sched.has_unfinished()


def test_preemption_can_reclaim_a_sequence_admitted_in_the_same_step():
    config = EngineConfig(block_size=2, num_blocks=2, max_num_seqs=2)
    bm = BlockManager(num_blocks=2, block_size=2)
    sched = Scheduler(config, bm)
    sched.add(make_seq("a", prompt_len=2))
    sched.schedule()
    simulate_prefill(sched.running[0])

    # The free block is enough for b's prompt, but not also for a's decode growth.
    sched.add(make_seq("b", prompt_len=2))
    out = sched.schedule()

    assert out.prefill_seqs == []
    assert [s.request_id for s in out.decode_seqs] == ["a"]
    assert [s.request_id for s in sched.running] == ["a"]
    assert [s.request_id for s in sched.waiting] == ["b"]
    b = sched.waiting[0]
    assert b.status is SequenceStatus.WAITING
    assert b.block_table == []
    assert bm.num_used_blocks == 2


def test_preemption_resets_state_and_keeps_victim_ahead_of_waiting_requests():
    config = EngineConfig(block_size=2, num_blocks=2, max_num_seqs=2)
    bm = BlockManager(num_blocks=2, block_size=2)
    sched = Scheduler(config, bm)
    sched.add(make_seq("a", prompt_len=2))
    sched.add(make_seq("b", prompt_len=2))
    sched.schedule()
    for seq in sched.running:
        simulate_prefill(seq)
    b = sched.running[1]
    b.first_token_time = 1.0
    b.finish_time = 2.0
    b.finish_reason = "stale"
    sched.add(make_seq("c", prompt_len=2))

    out = sched.schedule()

    assert [s.request_id for s in out.decode_seqs] == ["a"]
    assert [s.request_id for s in sched.waiting] == ["b", "c"]
    assert b.status is SequenceStatus.WAITING
    assert b.block_table == []
    assert b.output_token_ids == []
    assert b.num_computed_tokens == 0
    assert b.first_token_time is None
    assert b.finish_time is None
    assert b.finish_reason is None


def test_newest_sequence_can_preempt_itself_to_let_older_ones_decode():
    config = EngineConfig(block_size=2, num_blocks=3, max_num_seqs=2)
    bm = BlockManager(num_blocks=3, block_size=2)
    sched = Scheduler(config, bm)
    sched.add(make_seq("a", prompt_len=2))
    sched.add(make_seq("b", prompt_len=2))
    sched.schedule()
    for seq in sched.running:
        simulate_prefill(seq)

    # a takes the last free block to grow; b now cannot grow and is the LIFO victim.
    out = sched.schedule()

    assert [s.request_id for s in out.decode_seqs] == ["a"]
    assert out.prefill_seqs == []
    assert [s.request_id for s in sched.running] == ["a"]
    assert [s.request_id for s in sched.waiting] == ["b"]
    assert sched.waiting[0].status is SequenceStatus.WAITING
    assert bm.num_used_blocks == 2


def test_raises_when_the_only_running_sequence_cannot_grow():
    config = EngineConfig(block_size=2, num_blocks=1, max_num_seqs=1)
    sched = Scheduler(config, BlockManager(num_blocks=1, block_size=2))
    sched.add(make_seq("a", prompt_len=2, max_tokens=2))
    sched.schedule()
    simulate_prefill(sched.running[0])

    with pytest.raises(OutOfBlocksError):
        sched.schedule()
