"""Acceptance tests for T4-02: deterministic synthetic workloads."""

import pytest

from bench.workload import (
    PATTERNS,
    RequestSpec,
    make_prompt_token_ids,
    make_workload,
)

RANGES = {
    "uniform": ((64, 256), (64, 256)),
    "short_in_long_out": ((16, 64), (256, 512)),
    "long_in_short_out": ((512, 768), (16, 64)),
}


@pytest.mark.parametrize("pattern", PATTERNS)
def test_same_seed_gives_same_workload(pattern):
    assert make_workload(pattern, 32, seed=7) == make_workload(pattern, 32, seed=7)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_different_seeds_give_different_workloads(pattern):
    assert make_workload(pattern, 32, seed=0) != make_workload(pattern, 32, seed=1)


@pytest.mark.parametrize("pattern", PATTERNS)
def test_workload_has_requested_count_and_respects_model_len(pattern):
    specs = make_workload(pattern, 50, seed=3)

    assert len(specs) == 50
    assert all(isinstance(s, RequestSpec) for s in specs)
    assert all(0 < s.prompt_len and 0 < s.output_len for s in specs)
    assert all(s.prompt_len + s.output_len <= 1024 for s in specs)


def test_workload_is_empty_for_zero_requests():
    assert make_workload("uniform", 0) == []


@pytest.mark.parametrize("pattern", PATTERNS)
def test_unknown_pattern_raises(pattern):
    assert pattern in PATTERNS
    with pytest.raises(ValueError, match="pattern"):
        make_workload("does_not_exist", 4)


def test_base_patterns_respect_their_length_ranges():
    for pattern, ((p_lo, p_hi), (o_lo, o_hi)) in RANGES.items():
        specs = make_workload(pattern, 200, seed=11)
        assert all(p_lo <= s.prompt_len <= p_hi for s in specs), pattern
        assert all(o_lo <= s.output_len <= o_hi for s in specs), pattern
        # With enough samples every bound of the inclusive range should show up.
        assert {s.prompt_len for s in specs} >= {p_lo, p_hi}, pattern
        assert {s.output_len for s in specs} >= {o_lo, o_hi}, pattern


def test_mixed_pattern_contains_all_three_shapes():
    specs = make_workload("mixed", 300, seed=5)
    shapes = set()
    for s in specs:
        for pattern, ((p_lo, p_hi), (o_lo, o_hi)) in RANGES.items():
            if p_lo <= s.prompt_len <= p_hi and o_lo <= s.output_len <= o_hi:
                shapes.add(pattern)
    assert shapes == set(RANGES)


def test_prompt_token_ids_length_range_and_determinism():
    spec = RequestSpec(prompt_len=37, output_len=5)
    ids = make_prompt_token_ids(spec, vocab_size=50257, seed=0)

    assert len(ids) == 37
    assert ids == make_prompt_token_ids(spec, vocab_size=50257, seed=0)
    assert ids != make_prompt_token_ids(spec, vocab_size=50257, seed=1)
    assert all(1 <= t <= 50256 for t in ids)


def test_prompt_token_ids_respect_small_vocab():
    ids = make_prompt_token_ids(RequestSpec(10, 1), vocab_size=10, seed=0)
    assert len(ids) == 10
    assert all(1 <= t <= 9 for t in ids)


def test_prompt_token_ids_reject_impossible_vocab():
    with pytest.raises(ValueError, match="vocab_size"):
        make_prompt_token_ids(RequestSpec(4, 1), vocab_size=1, seed=0)
