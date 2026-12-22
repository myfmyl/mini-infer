"""Aggregate benchmark JSON files into tables and figures.

Expected usage (after T4-04 is implemented)::

    uv run python -m bench.report results/bench/*.json --out results/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

# Figures required by docs/03-project-task-book.md §9.4 (titles are free; keep names):
#   throughput_vs_concurrency.png
#   ttft_vs_concurrency.png
#   fragmentation_and_blocks.png
#   length_patterns.png


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build tables and figures from bench results")
    p.add_argument("inputs", nargs="+", type=Path, help="bench result JSON files")
    p.add_argument("--out", type=Path, default=Path("results/figures"))
    return p


def main() -> None:
    raise NotImplementedError("T4-04: bench.report")


if __name__ == "__main__":
    main()
