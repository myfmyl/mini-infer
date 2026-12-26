"""ModelRunner: loads HuggingFace GPT-2 weights and runs prefill/decode on the pool."""

from __future__ import annotations

import torch
from torch import Tensor
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from mini_infer.cache.kv_pool import KVCachePool
from mini_infer.config import EngineConfig
from mini_infer.engine.sequence import Sequence

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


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
        self.torch_dtype = _resolve_dtype(config.dtype)
        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model()
        self.kv_pool = self._build_kv_pool()
        self._install_paged_attention()

    # ---- public API used by LLMEngine -------------------------------------
    def encode(self, text: str) -> list[int]:
        """Tokenize a prompt without truncation (engine validates length)."""
        # GPT-2 has no BOS token, so ``add_special_tokens=False`` is equivalent to
        # the tokenizer default; it is passed explicitly to make that contract hold
        # even if the tokenizer configuration changes.
        return self.tokenizer(text, add_special_tokens=False).input_ids

    def decode_tokens(self, token_ids: list[int]) -> str:
        """Detokenize generated tokens for the final answer.

        Special tokens (such as EOS) are skipped in the text only; they stay in
        ``Sequence.output_token_ids``, which is what the HF-equivalence checks compare.
        """
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    @property
    def eos_token_id(self) -> int:
        return self.model.config.eos_token_id

    @property
    def vocab_size(self) -> int:
        return self.model.config.vocab_size

    def prefill(self, seqs: list[Sequence]) -> Tensor:
        """Compute and store KV for each sequence's prompt, return logits.

        For every sequence in ``seqs``: run its prompt tokens through the
        model at positions ``0 .. prompt_len - 1``, writing K/V through the
        paged cache into the blocks already listed in ``seq.block_table``.
        May be executed one sequence at a time (batching prefill is optional).

        Returns:
            ``[len(seqs), vocab_size]`` logits of the last prompt position.
        """
        raise NotImplementedError("T2-04: ModelRunner.prefill")

    def decode(self, seqs: list[Sequence]) -> Tensor:
        """One batched decode step for running sequences.

        For every sequence in ``seqs`` the input token is
        ``seq.last_token_id`` at position ``seq.num_computed_tokens``; the new
        K/V is written to the pool and the next-token logits are returned.
        Must support ``len(seqs) > 1`` (batch across sequences).

        Returns:
            ``[len(seqs), vocab_size]`` next-token logits.
        """
        raise NotImplementedError("T2-04: ModelRunner.decode")

    # ---- internal setup helpers -------------------------------------------
    def _load_tokenizer(self) -> GPT2TokenizerFast:
        return GPT2TokenizerFast.from_pretrained(self.config.model_name)

    def _load_model(self) -> GPT2LMHeadModel:
        model = GPT2LMHeadModel.from_pretrained(self.config.model_name, dtype=self.torch_dtype)
        model.eval()
        model.requires_grad_(False)
        model.to(self.config.device)
        return model

    def _build_kv_pool(self) -> KVCachePool:
        hf_config = self.model.config
        # GPT-2 uses multi-head attention (``n_head`` KV heads). The names follow the
        # GQA-capable interface so that grouped-query models can be added later.
        self.num_layers: int = hf_config.n_layer
        self.num_kv_heads: int = hf_config.n_head
        self.head_dim: int = hf_config.n_embd // hf_config.n_head
        return KVCachePool(
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            num_blocks=self.config.num_blocks,
            block_size=self.config.block_size,
            dtype=self.torch_dtype,
            device=self.config.device,
        )

    def _install_paged_attention(self) -> None:
        """Hook that swaps the model's attention for ``paged_attention``.

        No-op in T2-03: until T2-04 lands the model is untouched and
        ``prefill`` / ``decode`` stay unimplemented.
        """


def _resolve_dtype(name: str) -> torch.dtype:
    try:
        return _DTYPES[name]
    except KeyError:
        supported = ", ".join(sorted(_DTYPES))
        raise ValueError(f"unsupported dtype {name!r}, expected one of: {supported}") from None
