"""Tiny command-line demo for the engine."""

from __future__ import annotations

import argparse

from mini_infer.config import EngineConfig
from mini_infer.engine.engine import LLMEngine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate text with mini-infer")
    p.add_argument("--model", default="gpt2")
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--block-size", type=int, default=16)
    p.add_argument("--num-blocks", type=int, default=256)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="float32")
    return p


def main() -> None:
    args = build_parser().parse_args()
    config = EngineConfig(
        model_name=args.model,
        device=args.device,
        dtype=args.dtype,
        block_size=args.block_size,
        num_blocks=args.num_blocks,
    )
    engine = LLMEngine(config)
    rid = engine.add_request(args.prompt, max_tokens=args.max_tokens)
    seq = engine.run()[rid]
    print(engine.model_runner.decode_tokens(seq.output_token_ids))


if __name__ == "__main__":
    main()
