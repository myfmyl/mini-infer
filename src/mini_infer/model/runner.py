"""ModelRunner: loads HuggingFace GPT-2 weights and runs prefill/decode on the pool."""

from __future__ import annotations

from torch import Tensor

from mini_infer.cache.kv_pool import KVCachePool
from mini_infer.config import EngineConfig
from mini_infer.engine.sequence import Sequence


class ModelRunner:
    """Executes forward passes for the engine using the paged KV cache.

    Responsibilities (T2-03):
      * load tokenizer + weights from ``config.model_name`` (eval mode,
        gradients disabled), infer KV geometry from the HF config
        (``num_layers``, ``num_kv_heads``, ``head_dim``) and create
        ``self.kv_pool = KVCachePool(...)`` using ``config.num_blocks`` and
        ``config.block_size``;
      * replace the model's attention with paged attention that reads / writes
        ``self.kv_pool`` according to ``seq.block_table``;
      * expose tokenization helpers so the engine never touches HF directly.
    """

    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model()
        self.kv_pool = self._build_kv_pool()
        self._install_paged_attention()

    # ---- public API used by LLMEngine -------------------------------------
    def encode(self, text: str) -> list[int]:
        """Tokenize a prompt without truncation (engine validates length)."""
        raise NotImplementedError("T2-03: ModelRunner.encode")

    def decode_tokens(self, token_ids: list[int]) -> str:
        """Detokenize generated tokens for the final answer."""
        raise NotImplementedError("T2-03: ModelRunner.decode_tokens")

    @property
    def eos_token_id(self) -> int:
        raise NotImplementedError("T2-03: ModelRunner.eos_token_id")

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError("T2-03: ModelRunner.vocab_size")

    def prefill(self, seqs: list[Sequence]) -> Tensor:
        """Compute and store KV for each sequence's prompt, return logits.

        For every sequence in ``seqs``: run its prompt tokens through the
        model at positions ``0 .. prompt_len - 1``, writing K/V through the
        paged cache into the blocks already listed in ``seq.block_table``.
        May be executed one sequence at a time (batching prefill is optional).

        Returns:
            ``[len(seqs), vocab_size]`` logits of the last prompt position.
        """
        raise NotImplementedError("T2-03: ModelRunner.prefill")

    def decode(self, seqs: list[Sequence]) -> Tensor:
        """One batched decode step for running sequences.

        For every sequence in ``seqs`` the input token is
        ``seq.last_token_id`` at position ``seq.num_computed_tokens``; the new
        K/V is written to the pool and the next-token logits are returned.
        Must support ``len(seqs) > 1`` (batch across sequences).

        Returns:
            ``[len(seqs), vocab_size]`` next-token logits.
        """
        raise NotImplementedError("T2-03: ModelRunner.decode")

    # ---- internal setup helpers -------------------------------------------
    def _load_tokenizer(self):
        raise NotImplementedError("T2-03: ModelRunner._load_tokenizer")

    def _load_model(self):
        raise NotImplementedError("T2-03: ModelRunner._load_model")

    def _build_kv_pool(self) -> KVCachePool:
        raise NotImplementedError("T2-03: ModelRunner._build_kv_pool")

    def _install_paged_attention(self) -> None:
        raise NotImplementedError("T2-03: ModelRunner._install_paged_attention")
