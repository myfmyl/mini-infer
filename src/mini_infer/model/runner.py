"""ModelRunner: loads HuggingFace GPT-2 weights and runs prefill/decode on the pool."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from mini_infer.cache.kv_pool import KVCachePool
from mini_infer.config import EngineConfig
from mini_infer.engine.sequence import Sequence
from mini_infer.model.attention import dense_attention, paged_attention

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


@dataclass
class _Chunk:
    """Tokens of one sequence fed to a single forward pass.

    The ``start_pos``-th token of the sequence is stored at logical position
    ``start_pos`` of the block table, i.e. in block ``block_table[start_pos //
    block_size]`` at slot ``start_pos % block_size``.
    """

    seq: Sequence
    token_ids: list[int]
    start_pos: int
    # Rows of this chunk inside the flattened ``[num_tokens, hidden]`` batch.
    row_start: int
    row_end: int
    block_ids: Tensor
    slot_offsets: Tensor

    @property
    def total_tokens(self) -> int:
        """Tokens stored in the pool for this sequence once this chunk is written."""
        return self.start_pos + len(self.token_ids)


class ModelRunner:
    """Executes forward passes for the engine using the paged KV cache.

    Responsibilities:
      * load tokenizer + weights from ``config.model_name`` (eval mode,
        gradients disabled), infer KV geometry from the HF config
        (``num_layers``, ``num_kv_heads``, ``head_dim``) and create
        ``self.kv_pool = KVCachePool(...)`` using ``config.num_blocks`` and
        ``config.block_size``;
      * run GPT-2 with paged attention that reads / writes ``self.kv_pool``
        according to ``seq.block_table`` (see ``_install_paged_attention`` for
        why the runner executes the layers itself instead of patching HF);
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
        rows = [
            self._forward_paged([self._make_chunk(seq, seq.prompt_token_ids, 0)])[0] for seq in seqs
        ]
        if not rows:
            return torch.empty(
                0, self.vocab_size, dtype=self.torch_dtype, device=self.config.device
            )
        return torch.stack(rows)

    def decode(self, seqs: list[Sequence]) -> Tensor:
        """One batched decode step for running sequences.

        For every sequence in ``seqs`` the input token is
        ``seq.last_token_id`` at position ``seq.num_computed_tokens``; the new
        K/V is written to the pool and the next-token logits are returned.
        Must support ``len(seqs) > 1`` (batch across sequences).

        Returns:
            ``[len(seqs), vocab_size]`` next-token logits, in the order of ``seqs``.
        """
        chunks = [
            self._make_chunk(seq, [seq.last_token_id], seq.num_computed_tokens) for seq in seqs
        ]
        return self._forward_paged(chunks)

    def reference_logits(self, token_ids: list[int] | Tensor) -> Tensor:
        """Dense reference forward of the same layers (no KV pool involved).

        Runs every layer by hand with ``dense_attention`` over the full
        sequence, positions starting at 0, and returns ``[num_tokens, vocab]``
        logits. Used by ``tests/test_runner_logits.py`` to prove that the
        hand-written layer-by-layer forward reproduces ``GPT2LMHeadModel``.
        """
        with torch.inference_mode():
            ids = torch.as_tensor(token_ids, dtype=torch.long, device=self.config.device).reshape(
                -1
            )
            num_tokens = ids.numel()
            positions = torch.arange(num_tokens, device=self.config.device)
            hidden = self._embed(ids, positions)
            for layer_idx in range(self.num_layers):
                hidden = self._block(
                    layer_idx,
                    hidden,
                    lambda q, k, v: dense_attention(q, k, v, causal=True),
                )
            hidden = self.model.transformer.ln_f(hidden)
            return self.model.lm_head(hidden)

    # ---- forward helpers ---------------------------------------------------
    @torch.inference_mode()
    def _forward_paged(self, chunks: list[_Chunk]) -> Tensor:
        """Run the flattened batch ``chunks`` through the paged model.

        Every token-wise GPT-2 op (embedding, LayerNorm, ``c_attn``,
        ``c_proj``, MLP) is applied to all ``[num_tokens, hidden]`` rows at
        once. Only attention is per sequence, because each sequence reads its
        own rows of the pool.

        Returns:
            ``[len(chunks), vocab_size]`` logits of the last token of each chunk.
        """
        if not chunks:
            return torch.empty(
                0, self.vocab_size, dtype=self.torch_dtype, device=self.config.device
            )
        device = self.config.device
        token_ids: list[int] = []
        positions: list[int] = []
        num_tokens = 0
        for chunk in chunks:
            # Assign the rows of this chunk inside the flattened batch.
            chunk.row_start, chunk.row_end = num_tokens, num_tokens + len(chunk.token_ids)
            num_tokens = chunk.row_end
            token_ids.extend(chunk.token_ids)
            positions.extend(range(chunk.start_pos, chunk.total_tokens))

        ids = torch.tensor(token_ids, dtype=torch.long, device=device)
        pos = torch.tensor(positions, dtype=torch.long, device=device)
        hidden = self._embed(ids, pos)
        for layer_idx in range(self.num_layers):
            hidden = self._paged_block(layer_idx, hidden, chunks)
        hidden = self.model.transformer.ln_f(hidden)
        return torch.stack([self.model.lm_head(hidden[chunk.row_end - 1]) for chunk in chunks])

    def _paged_block(self, layer_idx: int, hidden: Tensor, chunks: list[_Chunk]) -> Tensor:
        return self._block(
            layer_idx,
            hidden,
            lambda q, k, v: self._paged_layer_attention(layer_idx, q, k, v, chunks),
        )

    def _paged_layer_attention(
        self, layer_idx: int, q: Tensor, k: Tensor, v: Tensor, chunks: list[_Chunk]
    ) -> Tensor:
        """Write the K/V of every token into the pool, then attend per sequence."""
        block_ids = torch.cat([chunk.block_ids for chunk in chunks])
        slot_offsets = torch.cat([chunk.slot_offsets for chunk in chunks])
        self.kv_pool.write(layer_idx, block_ids, slot_offsets, k, v)

        outputs = [
            paged_attention(
                q[chunk.row_start : chunk.row_end],
                self.kv_pool,
                layer_idx,
                chunk.seq.block_table,
                total_tokens=chunk.total_tokens,
                causal=True,
            )
            for chunk in chunks
        ]
        return torch.cat(outputs, dim=0)

    def _make_chunk(self, seq: Sequence, token_ids: list[int], start_pos: int) -> _Chunk:
        """Build the per-sequence slot map used to scatter K/V into the pool."""
        if not token_ids:
            raise ValueError(f"{seq.request_id!r}: cannot run an empty chunk of tokens")
        if start_pos < 0:
            raise ValueError(f"{seq.request_id!r}: start_pos must be non-negative, got {start_pos}")
        total_tokens = start_pos + len(token_ids)
        needed = (total_tokens + self.config.block_size - 1) // self.config.block_size
        if needed > len(seq.block_table):
            raise ValueError(
                f"{seq.request_id!r}: block_table has {len(seq.block_table)} blocks but "
                f"{needed} are needed for {total_tokens} tokens; allocate them first"
            )
        block_size = self.config.block_size
        logical = range(start_pos, total_tokens)
        return _Chunk(
            seq=seq,
            token_ids=list(token_ids),
            start_pos=start_pos,
            row_start=0,
            row_end=len(token_ids),
            block_ids=torch.tensor([seq.block_table[p // block_size] for p in logical]),
            slot_offsets=torch.tensor([p % block_size for p in logical]),
        )

    def _embed(self, ids: Tensor, positions: Tensor) -> Tensor:
        transformer = self.model.transformer
        return transformer.wte(ids) + transformer.wpe(positions)

    def _block(self, layer_idx: int, hidden: Tensor, attention) -> Tensor:
        """One GPT-2 block on a flattened ``[num_tokens, hidden]`` batch.

        ``attention(q, k, v)`` receives ``[num_tokens, num_heads, head_dim]``
        tensors and returns the attended values in the same layout. Dropout is
        omitted because the model is in eval mode (it would be the identity).
        """
        blk = self.model.transformer.h[layer_idx]
        num_tokens = hidden.shape[0]
        residual = hidden
        q, k, v = self._split_qkv(blk, blk.ln_1(hidden))
        attn = attention(q, k, v).reshape(num_tokens, -1)
        hidden = residual + blk.attn.c_proj(attn)
        return hidden + blk.mlp(blk.ln_2(hidden))

    def _split_qkv(self, blk, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """``c_attn`` + head split; each result is ``[num_tokens, num_heads, head_dim]``.

        Head order is HF's: ``[num_tokens, heads * head_dim]`` is viewed as
        ``[num_tokens, heads, head_dim]``, which pairs with the inverse reshape
        before ``c_proj``.
        """
        hidden_size = self.model.config.n_embd
        q, k, v = blk.attn.c_attn(x).split(hidden_size, dim=-1)
        shape = (-1, self.num_heads, self.head_dim)
        return q.view(shape), k.view(shape), v.view(shape)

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
        self.num_heads: int = hf_config.n_head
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
        """Check that the runner's own GPT-2 forward matches the loaded model.

        The runner does not patch the HF modules: the attention function of
        ``GPT2Attention`` is looked up in HF's internal registry on every
        forward (``ALL_ATTENTION_FUNCTIONS.get_interface``), which is
        version-dependent. Following the task book's fallback for T2-04, the
        paged path is implemented by ``ModelRunner`` itself, reusing the HF
        weights through the long-lived submodule names. This method fails fast
        if a future ``transformers`` release renames one of them or changes a
        default that the hand-written forward relies on.
        """
        model = self.model
        transformer = model.transformer
        blocks = list(transformer.h)
        # Dotted paths are resolved step by step: ``hasattr`` cannot look into
        # nested modules such as ``blk.attn.c_attn`` on its own.
        required = [("model.transformer", transformer, n) for n in ("wte", "wpe", "h", "ln_f")] + [
            ("model", model, "lm_head")
        ]
        for layer_idx, blk in enumerate(blocks):
            prefix = f"model.transformer.h[{layer_idx}]"
            required += [
                (prefix, blk, name)
                for name in ("ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp")
            ]
        missing = []
        for prefix, module, dotted in required:
            target: object = module
            for name in dotted.split("."):
                target = getattr(target, name, None)
                if target is None:
                    break
            if target is None:
                missing.append(f"{prefix}.{dotted}")
        if missing:
            raise RuntimeError(
                "unsupported transformers layout for paged attention; missing "
                + ", ".join(missing)
                + ". Pin the transformers version from uv.lock or extend ModelRunner."
            )

        hf_config = model.config
        # Each entry: (what the hand-written forward assumes, whether it holds).
        assumptions = [
            (
                "scale_attn_weights must be True (scores are divided by sqrt(head_dim))",
                hf_config.scale_attn_weights,
            ),
            (
                "scale_attn_by_inverse_layer_idx must be False",
                not hf_config.scale_attn_by_inverse_layer_idx,
            ),
            ("reorder_and_upcast_attn must be False", not hf_config.reorder_and_upcast_attn),
            ("n_embd must be divisible by n_head", hf_config.n_embd % hf_config.n_head == 0),
            ("len(transformer.h) must equal n_layer", len(blocks) == hf_config.n_layer),
        ]
        violated = [text for text, holds in assumptions if not holds]
        if violated:
            raise RuntimeError(
                "GPT-2 configuration is not supported by ModelRunner: " + "; ".join(violated)
            )
        if hf_config.add_cross_attention or hf_config.is_encoder_decoder:
            raise RuntimeError("ModelRunner only supports decoder-only GPT-2 models")


def _resolve_dtype(name: str) -> torch.dtype:
    try:
        return _DTYPES[name]
    except KeyError:
        supported = ", ".join(sorted(_DTYPES))
        raise ValueError(f"unsupported dtype {name!r}, expected one of: {supported}") from None
