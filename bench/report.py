"""Aggregate benchmark JSON files into tables and figures.

Expected usage (after T4-04 is implemented)::

    uv run python -m bench.report results/bench/*.json --out results/figures

Repeated runs of the same configuration (same pattern / max_num_seqs /
num_blocks / block_size) are averaged into one row. Outputs in ``--out``:

    summary.md / summary.csv       one row per configuration cell
    throughput_vs_concurrency.png  Exp2: throughput vs. concurrency (mixed workload)
    ttft_vs_concurrency.png       Exp2: TTFT mean / p95 vs. concurrency
    fragmentation_and_blocks.png  Exp4 + Exp5: fragmentation by block size,
                                   block usage by block budget
    length_patterns.png            Exp3: throughput per length pattern
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

CONFIG_ORDER = ("B0", "B1", "E1", "E2")
PATTERN_ORDER = ("uniform", "short_in_long_out", "long_in_short_out", "mixed")
COLORS = {"B0": "#000000", "B1": "#1f77b4", "E1": "#ff7f0e", "E2": "#2ca02c"}
MARKERS = {"B1": "o", "E1": "s", "E2": "^"}
SCALAR_METRICS = (
    "wall_time_s",
    "total_output_tokens",
    "throughput_tok_s",
    "peak_used_blocks",
    "avg_block_utilization",
    "fragmentation_rate",
    "num_preemptions",
    "num_admission_blocked_steps",
)
DISTRIBUTION_METRICS = ("ttft_s", "tpot_s", "latency_s")
GROUP_FIELDS = (
    "config",
    "pattern",
    "num_requests",
    "model",
    "device",
    "max_num_seqs",
    "num_blocks",
    "block_size",
)
LENGTH_PATTERNS = ("uniform", "short_in_long_out", "long_in_short_out")
FIGURES = (
    "throughput_vs_concurrency.png",
    "ttft_vs_concurrency.png",
    "fragmentation_and_blocks.png",
    "length_patterns.png",
)


@dataclass(frozen=True)
class SweepSettings:
    """Default experiment settings: the most frequent ones among the results."""

    pattern: str
    num_blocks: int
    block_size: int
    main_concurrency: int


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build tables and figures from bench results")
    p.add_argument("inputs", nargs="+", type=Path, help="bench result JSON files")
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    p.add_argument(
        "--main-concurrency",
        type=int,
        default=8,
        help="max_num_seqs used for the length-pattern / block-ablation figures",
    )
    return p


def load_results(paths: list[Path]) -> list[dict]:
    results = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if not results:
        raise ValueError("no result files given")
    return results


def aggregate(results: list[dict]) -> list[dict]:
    """Average repeated runs that share the fields in ``GROUP_FIELDS``."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in results:
        groups[tuple(r[f] for f in GROUP_FIELDS)].append(r)

    rows = []
    for key, members in groups.items():
        row = dict(zip(GROUP_FIELDS, key, strict=True))
        row["repeats"] = len(members)
        row["seeds"] = sorted({m.get("seed", 0) for m in members})
        for metric in SCALAR_METRICS:
            values = [m[metric] for m in members if m.get(metric) is not None]
            row[metric] = statistics.fmean(values) if values else None
        for metric in DISTRIBUTION_METRICS:
            row[metric] = _mean_distribution([m.get(metric) for m in members])
        rows.append(row)
    rows.sort(
        key=lambda r: (
            PATTERN_ORDER.index(r["pattern"]) if r["pattern"] in PATTERN_ORDER else -1,
            r["block_size"],
            r["num_blocks"],
            r["max_num_seqs"],
            _config_rank(r["config"]),
        )
    )
    return rows


def _mean_distribution(dists: list[dict | None]) -> dict | None:
    present = [d for d in dists if d]
    if not present:
        return None
    return {stat: statistics.fmean(d[stat] for d in present) for stat in ("mean", "p50", "p95")}


def _config_rank(config: str) -> int:
    return CONFIG_ORDER.index(config) if config in CONFIG_ORDER else len(CONFIG_ORDER)


def sweep_settings(rows: list[dict], main_concurrency: int) -> SweepSettings:
    """Mixed workload when available (Exp2/4/5 use it); otherwise the most frequent pattern."""
    pattern = Counter(r["pattern"] for r in rows).most_common(1)[0][0]
    if any(r["pattern"] == "mixed" for r in rows):
        pattern = "mixed"
    base = [r for r in rows if r["pattern"] == pattern]
    num_blocks = Counter(r["num_blocks"] for r in base).most_common(1)[0][0]
    block_size = Counter(r["block_size"] for r in base).most_common(1)[0][0]
    return SweepSettings(pattern, num_blocks, block_size, main_concurrency)


def _pick(rows: list[dict], **fields) -> list[dict]:
    return [r for r in rows if all(r[f] == v for f, v in fields.items())]


def _pick_one(rows: list[dict], **fields) -> dict | None:
    matches = _pick(rows, **fields)
    return matches[0] if matches else None


def _mean_metric(rows: list[dict], metric: str) -> float | None:
    values = [r[metric] for r in rows if r[metric] is not None]
    return statistics.fmean(values) if values else None


# --------------------------------------------------------------------------- tables


def write_tables(rows: list[dict], out_dir: Path) -> None:
    flat = []
    for r in rows:
        item = {f: r[f] for f in GROUP_FIELDS}
        item["repeats"] = r["repeats"]
        item["seeds"] = " ".join(map(str, r["seeds"]))
        for metric in SCALAR_METRICS:
            item[metric] = r[metric]
        for metric in DISTRIBUTION_METRICS:
            for stat in ("mean", "p50", "p95"):
                item[f"{metric.removesuffix('_s')}_{stat}_s"] = (
                    r[metric][stat] if r[metric] else None
                )
        flat.append(item)

    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)

    header = (
        "| config | pattern | c | blocks | bs | reps | tok/s | TTFT mean/p95 (s) | "
        "TPOT mean (s) | latency mean/p95 (s) | peak blocks | util | frag | preempt |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for r in rows:
        lines.append(
            "| {config} | {pattern} | {max_num_seqs} | {num_blocks} | {block_size} | {repeats} "
            "| {thr} | {ttft} | {tpot} | {lat} | {peak} | {util} | {frag} | {pre} |".format(
                **r,
                thr=_fmt(r["throughput_tok_s"], 2),
                ttft=_fmt_pair(r["ttft_s"]),
                tpot=_fmt(r["tpot_s"]["mean"] if r["tpot_s"] else None, 4),
                lat=_fmt_pair(r["latency_s"]),
                peak=_fmt(r["peak_used_blocks"], 1),
                util=_fmt(r["avg_block_utilization"], 3),
                frag=_fmt(r["fragmentation_rate"], 4),
                pre=_fmt(r["num_preemptions"], 1),
            )
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def _fmt(value: float | None, digits: int) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _fmt_pair(dist: dict | None) -> str:
    if not dist:
        return "-"
    return f"{dist['mean']:.3f} / {dist['p95']:.3f}"


# --------------------------------------------------------------------------- figures


def plot_throughput_vs_concurrency(rows: list[dict], settings: SweepSettings, out: Path) -> bool:
    sweep = _pick(
        rows,
        pattern=settings.pattern,
        num_blocks=settings.num_blocks,
        block_size=settings.block_size,
    )
    if not sweep:
        return False
    fig, ax = plt.subplots(figsize=(6, 4))
    for config in ("B1", "E1", "E2"):
        points = sorted(
            (r["max_num_seqs"], r["throughput_tok_s"]) for r in sweep if r["config"] == config
        )
        if points:
            ax.plot(
                [p[0] for p in points],
                [p[1] for p in points],
                marker=MARKERS[config],
                color=COLORS[config],
                label=config,
            )
    serial = _mean_metric(_pick(sweep, config="B0"), "throughput_tok_s")
    if serial is not None:
        ax.axhline(serial, color=COLORS["B0"], linestyle="--", label="B0 (batch=1)")
    ax.set_xlabel("concurrency: max_num_seqs (B1 batch size)")
    ax.set_ylabel("throughput (output tokens / s)")
    ax.set_title(f"Exp2: throughput vs. concurrency\n{_note(settings)}", fontsize=11)
    ax.set_xticks(sorted({r["max_num_seqs"] for r in sweep}))
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, out / "throughput_vs_concurrency.png")
    return True


def plot_ttft_vs_concurrency(rows: list[dict], settings: SweepSettings, out: Path) -> bool:
    sweep = _pick(
        rows,
        pattern=settings.pattern,
        num_blocks=settings.num_blocks,
        block_size=settings.block_size,
    )
    if not any(r["ttft_s"] for r in sweep):
        return False
    fig, ax = plt.subplots(figsize=(6, 4))
    for config in ("E1", "E2"):
        points = sorted(
            (r["max_num_seqs"], r["ttft_s"]) for r in sweep if r["config"] == config and r["ttft_s"]
        )
        if not points:
            continue
        xs = [p[0] for p in points]
        ax.plot(
            xs,
            [p[1]["mean"] for p in points],
            marker=MARKERS[config],
            color=COLORS[config],
            label=f"{config} mean",
        )
        ax.plot(
            xs,
            [p[1]["p95"] for p in points],
            linestyle="--",
            color=COLORS[config],
            label=f"{config} p95",
        )
    ax.set_xlabel("concurrency: max_num_seqs")
    ax.set_ylabel("TTFT (s)")
    ax.set_title(f"Exp2: time to first token vs. concurrency\n{_note(settings)}", fontsize=11)
    ax.set_xticks(sorted({r["max_num_seqs"] for r in sweep}))
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, out / "ttft_vs_concurrency.png")
    return True


def plot_fragmentation_and_blocks(rows: list[dict], settings: SweepSettings, out: Path) -> bool:
    base = _pick(rows, pattern=settings.pattern)
    frag = sorted(
        (r["block_size"], r["fragmentation_rate"])
        for r in _pick(
            base,
            config="E2",
            num_blocks=settings.num_blocks,
            max_num_seqs=settings.main_concurrency,
        )
        if r["fragmentation_rate"] is not None
    )
    usage = sorted(
        (r["num_blocks"], r["peak_used_blocks"], r["avg_block_utilization"])
        for r in _pick(
            base,
            config="E2",
            block_size=settings.block_size,
            max_num_seqs=settings.main_concurrency,
        )
        if r["peak_used_blocks"] is not None
    )
    if not frag and not usage:
        return False

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    if frag:
        left.plot([p[0] for p in frag], [p[1] for p in frag], marker="o", color=COLORS["E2"])
        left.set_xticks([p[0] for p in frag])
    left.set_xlabel("block_size (tokens per block)")
    left.set_ylabel("fragmentation rate (unused / allocated slots)")
    left.set_title(f"Exp4: fragmentation vs. block_size (E2, num_blocks={settings.num_blocks})")
    left.grid(alpha=0.3)

    if usage:
        xs = [u[0] for u in usage]
        peaks = [u[1] for u in usage]
        utils = [u[2] for u in usage]
        bars = right.bar(
            [str(x) for x in xs], peaks, color=COLORS["E2"], alpha=0.6, label="peak used blocks"
        )
        ax2 = right.twinx()
        ax2.plot(
            [b.get_x() + b.get_width() / 2 for b in bars],
            utils,
            marker="^",
            color="#d62728",
            label="avg utilization",
        )
        ax2.set_ylabel("avg block utilization (used / total)")
        ax2.set_ylim(0, 1)
        ax2.legend(loc="upper left")
        right.legend(loc="upper right")
    right.set_xlabel("num_blocks (block budget)")
    right.set_ylabel("peak used blocks")
    right.set_title(f"Exp5: block usage vs. budget (E2, block_size={settings.block_size})")
    right.grid(alpha=0.3)

    fig.tight_layout()
    _save(fig, out / "fragmentation_and_blocks.png")
    return True


def plot_length_patterns(rows: list[dict], settings: SweepSettings, out: Path) -> bool:
    base = _pick(rows, num_blocks=settings.num_blocks, block_size=settings.block_size)
    concurrencies = {r["max_num_seqs"] for r in base}
    concurrency = (
        settings.main_concurrency
        if settings.main_concurrency in concurrencies
        else min(concurrencies, default=0)
    )
    base = _pick(base, max_num_seqs=concurrency)
    patterns = [p for p in LENGTH_PATTERNS if any(r["pattern"] == p for r in base)]
    if not patterns:
        return False

    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.2
    for offset, config in enumerate(CONFIG_ORDER):
        heights = [
            _mean_metric(_pick(base, config=config, pattern=p), "throughput_tok_s") or 0.0
            for p in patterns
        ]
        xs = [i + (offset - 1.5) * width for i in range(len(patterns))]
        ax.bar(xs, heights, width=width, color=COLORS[config], label=config)
    ax.set_xticks(range(len(patterns)))
    ax.set_xticklabels(patterns)
    ax.set_ylabel("throughput (output tokens / s)")
    ax.set_title(
        f"Exp3: throughput by length pattern (max_num_seqs={concurrency})\n{_note(settings)}",
        fontsize=11,
    )
    ax.grid(alpha=0.3, axis="y")
    ax.legend()
    _save(fig, out / "length_patterns.png")
    return True


def _note(settings: SweepSettings) -> str:
    return (
        f"pattern={settings.pattern}, num_blocks={settings.num_blocks}, "
        f"block_size={settings.block_size}"
    )


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    rows = aggregate(load_results(args.inputs))
    settings = sweep_settings(rows, args.main_concurrency)
    args.out.mkdir(parents=True, exist_ok=True)
    write_tables(rows, args.out)
    plots = {
        "throughput_vs_concurrency.png": plot_throughput_vs_concurrency,
        "ttft_vs_concurrency.png": plot_ttft_vs_concurrency,
        "fragmentation_and_blocks.png": plot_fragmentation_and_blocks,
        "length_patterns.png": plot_length_patterns,
    }
    for name, plot in plots.items():
        if not plot(rows, settings, args.out):
            print(f"skipped {name}: no matching results")


if __name__ == "__main__":
    main()
