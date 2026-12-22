"""Physical storage for the paged KV cache."""

from __future__ import annotations

import torch
from torch import Tensor


class KVCachePool:
    """Fixed-capacity paged KV cache for every layer of a transformer.

    Layout::

        self.k_cache[layer, block_id * block_size + slot, kv_head, head_dim]
        self.v_cache[layer, block_id * block_size + slot, kv_head, head_dim]

    Memory for all blocks is allocated once in ``__init__`` so that
    "out of memory" surfaces as ``OutOfBlocksError`` in ``BlockManager``
    instead of an OOM crash inside a forward pass.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        num_blocks: int,
        block_size: int,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> None:
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.dtype = dtype
        self.device = device
        slots = num_blocks * block_size
        self.k_cache: Tensor = torch.zeros(
            num_layers, slots, num_kv_heads, head_dim, dtype=dtype, device=device
        )
        self.v_cache: Tensor = torch.zeros_like(self.k_cache)

    def write(
        self,
        layer_idx: int,
        block_ids: Tensor,
        slot_offsets: Tensor,
        k: Tensor,
        v: Tensor,
    ) -> None:
        """Scatter new K/V entries into the pool.

        Args:
            layer_idx: Transformer layer index.
            block_ids: ``[num_tokens]`` int64 physical block id per token.
            slot_offsets: ``[num_tokens]`` int64 slot inside its block
                (``0 .. block_size - 1``).
            k, v: ``[num_tokens, num_kv_heads, head_dim]`` new entries.
        """
        raise NotImplementedError("T1-02: KVCachePool.write")

    def read(
        self,
        layer_idx: int,
        block_table: list[int],
        num_tokens: int,
    ) -> tuple[Tensor, Tensor]:
        """Gather the first ``num_tokens`` K/V entries in logical token order.

        Returns:
            ``(k, v)`` each of shape ``[num_tokens, num_kv_heads, head_dim]``.
        """
        raise NotImplementedError("T1-02: KVCachePool.read")
