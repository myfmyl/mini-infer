"""Benchmark runner for mini-infer.

Compares four configurations on the same workload:
  B0  serial HuggingFace ``generate``
  B1  static-batched HuggingFace ``generate``
  E1  mini-infer with paged KV cache, ``continuous_batching=False`` (static batching)
  E2  mini-infer with paged KV cache, ``continuous_batching=True`` (full system)

Usage (after T4-03 is implemented)::

    uv run python -m bench.run_bench --config E2 --pattern mixed \\
        --num-requests 64 --max-num-seqs 8 --num-blocks 512 \\
        --out results/bench/E2_mixed_c8.json
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run one benchmark configuration")
    p.add_argument("--config", choices=["B0", "B1", "E1", "E2"], required=True)
    p.add_argument("--pattern", default="mixed")
    p.add_argument("--num-requests", type=int, default=64)
    p.add_argument("--max-num-seqs", type=int, default=8)
    p.add_argument("--num-blocks", type=int, default=512)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--model", default="gpt2")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-model-len", type=int, default=1024)
    p.add_argument("--out", type=Path, default=None)
    return p


def run_config(args: argparse.Namespace) -> dict:
    """Execute one configuration and return a JSON-serializable result dict.

    Required result keys (schema shared with ``bench/report.py``):
      config, pattern, num_requests, max_num_seqs, num_blocks, block_size,
      model, device, seed, wall_time_s, total_output_tokens, throughput_tok_s,
      ttft_s: {mean, p50, p95} | null,
      tpot_s: {mean, p50, p95} | null,
      latency_s: {mean, p50, p95} | null,
      peak_used_blocks, avg_block_utilization, fragmentation_rate,
      per_request: [{request_id, prompt_len, output_len, latency_s, ttft_s, tpot_s}]
    """
    raise NotImplementedError("T4-03: run_config")


def main() -> None:
    import json

    args = build_parser().parse_args()
    result = run_config(args)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
