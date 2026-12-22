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
        flat = block_ids.to(
            dtype=torch.int64, device=self.device
        ) * self.block_size + slot_offsets.to(dtype=torch.int64, device=self.device)
        k_flat = k.to(dtype=self.dtype, device=self.device)
        v_flat = v.to(dtype=self.dtype, device=self.device)
        self.k_cache[layer_idx].index_copy_(0, flat, k_flat)
        self.v_cache[layer_idx].index_copy_(0, flat, v_flat)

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
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
        if num_tokens == 0:
            empty = torch.empty(
                0, self.num_kv_heads, self.head_dim, dtype=self.dtype, device=self.device
            )
            return empty, empty.clone()
        num_blocks_used = (num_tokens + self.block_size - 1) // self.block_size
        ids = torch.tensor(block_table[:num_blocks_used], dtype=torch.int64, device=self.device)
        k = self.k_cache[layer_idx].view(
            self.num_blocks, self.block_size, self.num_kv_heads, self.head_dim
        )[ids]
        v = self.v_cache[layer_idx].view(
            self.num_blocks, self.block_size, self.num_kv_heads, self.head_dim
        )[ids]
        return (
            k.reshape(-1, self.num_kv_heads, self.head_dim)[:num_tokens],
            v.reshape(-1, self.num_kv_heads, self.head_dim)[:num_tokens],
        )
