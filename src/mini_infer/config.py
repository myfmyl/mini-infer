"""Global configuration for the mini-infer engine."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EngineConfig:
    """Engine-wide configuration.

    Attributes:
        model_name: HuggingFace model id used for weights and tokenizer.
        device: Torch device string (``"cpu"``, ``"mps"`` or ``"cuda"``).
        dtype: Weight / KV-cache dtype: ``"float32"``, ``"float16"`` or ``"bfloat16"``.
        block_size: Number of token slots per physical KV block.
        num_blocks: Total number of physical KV blocks in the pool (the
            "GPU memory budget" of the engine).
        max_num_seqs: Maximum number of sequences decoded in one batch.
        max_model_len: Maximum prompt + output tokens for one sequence.
        continuous_batching: When ``False`` the scheduler behaves like classic
            static batching (see ``docs/03-project-task-book.md`` §6.7 and §8 T3-02).
        seed: Random seed used by benchmarks and sampling.
    """

    model_name: str = "gpt2"
    device: str = "cpu"
    dtype: str = "float32"
    block_size: int = 16
    num_blocks: int = 256
    max_num_seqs: int = 8
    max_model_len: int = 1024
    continuous_batching: bool = True
    seed: int = 0
