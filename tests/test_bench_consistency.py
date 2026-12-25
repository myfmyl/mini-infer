"""End-to-end consistency for T4-03: every configuration must agree with B0.

Downloads GPT-2 (124M); run with ``uv run pytest -m model tests/test_bench_consistency.py``.
Goes green once the model runner (T2-04) and the engine (T3-03) are merged.
"""

import json

import pytest

from bench import run_bench
from bench.run_bench import build_parser, run_config

pytestmark = pytest.mark.model

TINY_WORKLOAD = [
    run_bench.RequestSpec(prompt_len=8, output_len=4),
    run_bench.RequestSpec(prompt_len=6, output_len=3),
    run_bench.RequestSpec(prompt_len=10, output_len=5),
]


def run_tiny(config: str, **overrides) -> dict:
    argv = [
        "--config",
        config,
        "--num-requests",
        "3",
        "--num-blocks",
        "32",
        "--block-size",
        "4",
    ]
    for key, value in overrides.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    result = run_config(build_parser().parse_args(argv))
    json.dumps(result, allow_nan=False)
    return result


@pytest.fixture(autouse=True)
def tiny_workload(monkeypatch):
    monkeypatch.setattr(run_bench, "make_workload", lambda *a, **k: list(TINY_WORKLOAD))


@pytest.mark.parametrize("config", ["B1", "E1", "E2"])
def test_outputs_match_b0(config):
    reference = run_tiny("B0")
    result = run_tiny(config, max_num_seqs=2)

    assert [r["output_token_ids"] for r in result["per_request"]] == [
        r["output_token_ids"] for r in reference["per_request"]
    ]
    assert [r["output_len"] for r in result["per_request"]] == [s.output_len for s in TINY_WORKLOAD]


def test_engine_block_stats_are_populated():
    for config in ("E1", "E2"):
        result = run_tiny(config, max_num_seqs=2)
        assert 0 < result["peak_used_blocks"] <= 32
        assert 0 < result["avg_block_utilization"] <= 1
        assert 0 <= result["fragmentation_rate"] < 1
        assert result["ttft_s"] is not None and result["tpot_s"] is not None
        assert result["wall_time_s"] > 0 and result["throughput_tok_s"] > 0
