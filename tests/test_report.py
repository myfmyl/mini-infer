"""Unit tests for T4-04: report aggregation and figure generation (synthetic data)."""

import csv
import json

import pytest

from bench import report


def result(
    config, pattern="mixed", max_num_seqs=8, num_blocks=512, block_size=16, seed=0, **overrides
):
    throughput = {"B0": 10.0, "B1": 20.0, "E1": 25.0, "E2": 30.0}[config]
    is_engine = config.startswith("E")
    row = {
        "config": config,
        "pattern": pattern,
        "num_requests": 32,
        "max_num_seqs": max_num_seqs,
        "num_blocks": num_blocks,
        "block_size": block_size,
        "model": "gpt2",
        "device": "cpu",
        "seed": seed,
        "wall_time_s": 100.0,
        "total_output_tokens": 1000,
        "throughput_tok_s": throughput,
        "ttft_s": {"mean": 0.1, "p50": 0.1, "p95": 0.2} if is_engine else None,
        "tpot_s": {"mean": 0.05, "p50": 0.05, "p95": 0.06} if is_engine else None,
        "latency_s": {"mean": 1.0, "p50": 1.0, "p95": 2.0},
        "peak_used_blocks": 300 if is_engine else None,
        "avg_block_utilization": 0.5 if is_engine else None,
        "fragmentation_rate": 0.03 if is_engine else None,
        "num_preemptions": 0,
        "per_request": [],
    }
    row.update(overrides)
    return row


@pytest.fixture
def result_dir(tmp_path):
    def write(name, data):
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
        return tmp_path / name

    return write


def test_aggregate_averages_repeated_runs_and_keeps_null_metrics():
    rows = report.aggregate(
        [
            result("E2", seed=0, throughput_tok_s=30.0),
            result("E2", seed=1, throughput_tok_s=34.0),
            result("B0", seed=0),
        ]
    )
    e2 = next(r for r in rows if r["config"] == "E2")
    b0 = next(r for r in rows if r["config"] == "B0")

    assert e2["repeats"] == 2
    assert e2["seeds"] == [0, 1]
    assert e2["throughput_tok_s"] == pytest.approx(32.0)
    assert e2["ttft_s"]["p95"] == pytest.approx(0.2)
    assert b0["repeats"] == 1
    assert b0["ttft_s"] is None and b0["peak_used_blocks"] is None


def test_aggregate_sorts_by_pattern_then_settings_then_config():
    rows = report.aggregate([result("E2"), result("B1"), result("B0", pattern="uniform")])
    assert [(r["config"], r["pattern"]) for r in rows] == [
        ("B0", "uniform"),
        ("B1", "mixed"),
        ("E2", "mixed"),
    ]


def test_full_report_writes_tables_and_all_four_figures(result_dir, tmp_path, capsys):
    files = []
    for c in (1, 2, 4, 8, 16):
        for config in ("B1", "E1", "E2"):
            files.append(result_dir(f"{config}_mixed_c{c}.json", result(config, max_num_seqs=c)))
    files.append(result_dir("B0_mixed.json", result("B0", max_num_seqs=1)))
    for pattern in ("uniform", "short_in_long_out", "long_in_short_out"):
        for config in ("B0", "B1", "E1", "E2"):
            files.append(result_dir(f"{config}_{pattern}.json", result(config, pattern=pattern)))
    for bs in (4, 8, 32):
        files.append(
            result_dir(f"E2_bs{bs}.json", result("E2", block_size=bs, fragmentation_rate=0.01 * bs))
        )
    for nb in (64, 128, 256):
        files.append(
            result_dir(f"E2_nb{nb}.json", result("E2", num_blocks=nb, peak_used_blocks=nb / 2))
        )
    out = tmp_path / "figures"

    report.main([*[str(f) for f in files], "--out", str(out)])

    for name in report.FIGURES:
        png = out / name
        assert png.exists() and png.stat().st_size > 1000, name
    assert "wrote" in capsys.readouterr().out

    with (out / "summary.csv").open(encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))

    def key(r):
        return (
            r["config"],
            r["pattern"],
            int(r["max_num_seqs"]),
            int(r["block_size"]),
            int(r["num_blocks"]),
        )

    indexed = {key(r): r for r in csv_rows}
    assert float(indexed[("E2", "mixed", 8, 16, 512)]["throughput_tok_s"]) == 30.0
    assert indexed[("B0", "mixed", 1, 16, 512)]["ttft_mean_s"] == ""
    assert float(indexed[("E2", "mixed", 8, 32, 512)]["fragmentation_rate"]) == pytest.approx(0.32)
    assert "| E2 | mixed | 8 | 512 | 16 |" in (out / "summary.md").read_text(encoding="utf-8")


def test_report_skips_figures_without_matching_data(result_dir, tmp_path, capsys):
    files = [result_dir("B0.json", result("B0"))]
    out = tmp_path / "figures"

    report.main([*[str(f) for f in files], "--out", str(out)])

    assert (out / "throughput_vs_concurrency.png").exists()
    assert not (out / "length_patterns.png").exists()
    out_text = capsys.readouterr().out
    assert "skipped ttft_vs_concurrency.png" in out_text
    assert "skipped fragmentation_and_blocks.png" in out_text
    assert "skipped length_patterns.png" in out_text


def test_report_rejects_empty_input():
    with pytest.raises(ValueError, match="no result files"):
        report.load_results([])
