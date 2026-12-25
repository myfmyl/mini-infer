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
import datetime as dt
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
from transformers import AutoConfig

from baselines.hf_baseline import run_serial_detailed, run_static_batch_detailed
from bench.workload import RequestSpec, make_prompt_token_ids, make_workload
from mini_infer.config import EngineConfig
from mini_infer.engine.engine import LLMEngine
from mini_infer.metrics import RequestMetrics

CONFIGS = ("B0", "B1", "E1", "E2")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run one benchmark configuration")
    p.add_argument("--config", choices=CONFIGS, required=True)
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

    Additional keys: ``output_token_ids`` per request (for cross-config
    consistency checks), ``env`` (git commit / platform / date) and, for the
    engine configs, ``num_preemptions`` / ``num_admission_blocked_steps``.
    Block statistics are ``null`` for the HuggingFace baselines, which do not
    use blocks; ``ttft_s`` / ``tpot_s`` are ``null`` for B0 / B1.
    """
    if args.config in ("B0", "B1"):
        hf_config = AutoConfig.from_pretrained(args.model)
        workload = make_workload(args.pattern, args.num_requests, seed=args.seed)
        # GPT-2's EOS (50256) is the last real vocabulary id, so bounding the ids
        # by ``eos_token_id`` keeps EOS out of the prompts.
        prompts = [
            make_prompt_token_ids(spec, hf_config.eos_token_id, seed=args.seed + i)
            for i, spec in enumerate(workload)
        ]
        return _run_hf_baseline(args, workload, prompts)
    return _run_engine_config(args)


def _run_hf_baseline(
    args: argparse.Namespace, workload: list[RequestSpec], prompts: list[list[int]]
) -> dict:
    output_lens = [spec.output_len for spec in workload]
    if args.config == "B0":
        outputs, latencies, wall_time_s = _run_serial_per_length(args, prompts, output_lens)
    else:
        outputs, latencies, wall_time_s = _run_static_batch_truncated(args, prompts, output_lens)
    per_request = [
        {
            "request_id": f"req-{i}",
            "prompt_len": len(prompt),
            "output_len": len(output),
            "output_token_ids": output,
            "latency_s": latencies[i],
            "ttft_s": None,
            "tpot_s": None,
        }
        for i, (prompt, output) in enumerate(zip(prompts, outputs, strict=True))
    ]
    return _assemble(
        args,
        per_request=per_request,
        wall_time_s=wall_time_s,
        peak_used_blocks=None,
        avg_block_utilization=None,
        fragmentation_rate=None,
    )


def _run_serial_per_length(
    args: argparse.Namespace, prompts: list[list[int]], output_lens: list[int]
) -> tuple[list[list[int]], list[float], float]:
    """B0: group requests by output length so each one runs exactly its own budget.

    ``run_serial_detailed`` takes a single ``max_tokens``; the baseline is
    serial, so running same-length groups one after another costs the same as
    running the requests in order with individual lengths.
    """
    outputs: list[list[int] | None] = [None] * len(prompts)
    latencies: list[float] = [0.0] * len(prompts)
    wall_time_s = 0.0
    groups: dict[int, list[int]] = {}
    for index, output_len in enumerate(output_lens):
        groups.setdefault(output_len, []).append(index)
    for output_len, indices in groups.items():
        group_outputs, group_latencies, group_time = run_serial_detailed(
            [prompts[i] for i in indices],
            output_len,
            model_name=args.model,
            ignore_eos=True,
            device=args.device,
        )
        for i, output, latency in zip(indices, group_outputs, group_latencies, strict=True):
            outputs[i] = output
            latencies[i] = latency
        wall_time_s += group_time
    return [o for o in outputs if o is not None], latencies, wall_time_s


def _run_static_batch_truncated(
    args: argparse.Namespace, prompts: list[list[int]], output_lens: list[int]
) -> tuple[list[list[int]], list[float], float]:
    """B1: batches of ``max_num_seqs`` requests in arrival order.

    A static batch runs until every request in it is done, so each batch
    generates ``max(output_len)`` tokens and shorter requests keep the greedy
    prefix of their exact length (greedy outputs are prefix-stable).
    """
    outputs: list[list[int] | None] = [None] * len(prompts)
    latencies: list[float] = [0.0] * len(prompts)
    wall_time_s = 0.0
    batch_size = args.max_num_seqs
    for begin in range(0, len(prompts), batch_size):
        end = min(begin + batch_size, len(prompts))
        max_tokens = max(output_lens[begin:end])
        batch_outputs, batch_latencies, batch_time = run_static_batch_detailed(
            prompts[begin:end],
            max_tokens,
            batch_size=batch_size,
            model_name=args.model,
            ignore_eos=True,
            device=args.device,
        )
        for offset, (output, latency) in enumerate(
            zip(batch_outputs, batch_latencies, strict=True)
        ):
            outputs[begin + offset] = output[: output_lens[begin + offset]]
            latencies[begin + offset] = latency
        wall_time_s += batch_time
    return [o for o in outputs if o is not None], latencies, wall_time_s


def _run_engine_config(args: argparse.Namespace) -> dict:
    """E1 / E2: step the engine manually to sample block usage after every iteration."""
    config = EngineConfig(
        model_name=args.model,
        device=args.device,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        continuous_batching=args.config == "E2",
        seed=args.seed,
    )
    engine = LLMEngine(config)
    workload = make_workload(args.pattern, args.num_requests, seed=args.seed)
    prompts = [
        make_prompt_token_ids(spec, engine.model_runner.eos_token_id, seed=args.seed + i)
        for i, spec in enumerate(workload)
    ]
    return _assemble(args, **_run_engine(engine, prompts, [spec.output_len for spec in workload]))


def _run_engine(engine: LLMEngine, prompts: list[list[int]], output_lens: list[int]) -> dict:
    """Offline workload: submit everything, then step until all requests finish.

    Block usage is sampled after every engine iteration (for the utilization
    average and the peak). Fragmentation is sampled per request the moment it
    finishes, before the scheduler frees its blocks on the next iteration.
    """
    start = time.perf_counter()
    request_ids = [
        engine.add_request(prompt, max_tokens=output_len, ignore_eos=True)
        for prompt, output_len in zip(prompts, output_lens, strict=True)
    ]
    per_request: dict[str, dict] = {}
    utilization_samples: list[float] = []
    peak_used_blocks = 0
    fragmentation_samples: list[float] = []
    num_preemptions = 0
    num_admission_blocked_steps = 0
    seen_running: set[str] = set()
    num_blocks = engine.config.num_blocks
    block_size = engine.config.block_size
    continuous = engine.config.continuous_batching

    while engine.has_unfinished_requests():
        for seq in engine.step():
            metrics = RequestMetrics.from_sequence(seq)
            allocated_slots = len(seq.block_table) * block_size
            fragmentation_samples.append(
                (allocated_slots - seq.num_computed_tokens) / allocated_slots
            )
            per_request[seq.request_id] = {
                "request_id": seq.request_id,
                "prompt_len": seq.prompt_len,
                "output_len": metrics.output_len,
                "output_token_ids": list(seq.output_token_ids),
                "latency_s": metrics.latency,
                "ttft_s": metrics.ttft,
                "tpot_s": metrics.tpot,
            }
        used_blocks = engine.block_manager.num_used_blocks
        peak_used_blocks = max(peak_used_blocks, used_blocks)
        utilization_samples.append(used_blocks / num_blocks)
        # A sequence that was running and is back in ``waiting`` has been preempted.
        for seq in engine.scheduler.waiting:
            if seq.request_id in seen_running:
                num_preemptions += 1
                seen_running.remove(seq.request_id)
        seen_running.update(seq.request_id for seq in engine.scheduler.running)
        if (
            continuous
            and engine.scheduler.waiting
            and len(engine.scheduler.running) < engine.config.max_num_seqs
        ):
            num_admission_blocked_steps += 1

    return {
        "per_request": [per_request[rid] for rid in request_ids],
        "wall_time_s": time.perf_counter() - start,
        "peak_used_blocks": peak_used_blocks,
        "avg_block_utilization": float(np.mean(utilization_samples)),
        "fragmentation_rate": float(np.mean(fragmentation_samples)),
        "num_preemptions": num_preemptions,
        "num_admission_blocked_steps": num_admission_blocked_steps,
    }


def _assemble(
    args: argparse.Namespace,
    per_request: list[dict],
    wall_time_s: float,
    peak_used_blocks: int | None,
    avg_block_utilization: float | None,
    fragmentation_rate: float | None,
    **extra: object,
) -> dict:
    total_output_tokens = sum(r["output_len"] for r in per_request)
    result = {
        "config": args.config,
        "pattern": args.pattern,
        "num_requests": args.num_requests,
        "max_num_seqs": args.max_num_seqs,
        "num_blocks": args.num_blocks,
        "block_size": args.block_size,
        "model": args.model,
        "device": args.device,
        "seed": args.seed,
        "wall_time_s": wall_time_s,
        "total_output_tokens": total_output_tokens,
        "throughput_tok_s": total_output_tokens / wall_time_s if wall_time_s > 0 else 0.0,
        "ttft_s": _summarize([r["ttft_s"] for r in per_request]),
        "tpot_s": _summarize([r["tpot_s"] for r in per_request]),
        "latency_s": _summarize([r["latency_s"] for r in per_request]),
        "peak_used_blocks": peak_used_blocks,
        "avg_block_utilization": avg_block_utilization,
        "fragmentation_rate": fragmentation_rate,
        "per_request": per_request,
        "env": _env_snapshot(),
    }
    result.update(extra)
    return result


def _summarize(values: list[float | None]) -> dict | None:
    """mean / p50 / p95 over the non-null values; ``None`` if there are none."""
    present = [v for v in values if v is not None]
    if not present:
        return None
    if any(math.isnan(v) for v in present):
        raise ValueError("NaN in latency metric")
    return {
        "mean": float(np.mean(present)),
        "p50": float(np.percentile(present, 50)),
        "p95": float(np.percentile(present, 95)),
    }


def _env_snapshot() -> dict:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "platform": platform.platform(),
        "processor": platform.processor(),
    }


def main() -> None:
    import json

    args = build_parser().parse_args()
    result = run_config(args)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
