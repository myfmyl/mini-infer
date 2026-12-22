"""Paged KV-cache block allocator (the "page table" of the engine)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mini_infer.engine.sequence import Sequence


class OutOfBlocksError(RuntimeError):
    """Raised when the KV pool does not have enough free blocks for a request."""


@dataclass(frozen=True)
class BlockStats:
    total_blocks: int
    used_blocks: int
    block_size: int

    @property
    def free_blocks(self) -> int:
        return self.total_blocks - self.used_blocks

    @property
    def block_utilization(self) -> float:
        return self.used_blocks / self.total_blocks if self.total_blocks else 0.0


class BlockManager:
    """Allocates physical KV blocks and keeps each sequence's block table.

    A sequence's logical token position ``p`` lives in physical block
    ``seq.block_table[p // block_size]`` at slot ``p % block_size``.
    Blocks are allocated lazily: only as many blocks as needed for the
    requested token count. ``free()`` returns all blocks of a sequence.

    Invariants:
      * a physical block id appears in at most one live block table;
      * after a successful ``ensure_capacity(seq, n)``,
        ``len(seq.block_table) == ceil(n / block_size)`` (never shrinks);
      * a failed ``ensure_capacity`` leaves the block table and free list
        untouched.
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.num_blocks = num_blocks
        self.block_size = block_size
        # Stack of free block ids; pop() allocates, append() frees.
        self._free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    @property
    def num_used_blocks(self) -> int:
        return self.num_blocks - len(self._free_blocks)

    def blocks_needed(self, num_tokens: int) -> int:
        """Number of blocks required to hold ``num_tokens`` tokens."""
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
        return (num_tokens + self.block_size - 1) // self.block_size

    def can_allocate(self, num_tokens: int) -> bool:
        """True if the free list can hold a fresh sequence of ``num_tokens`` tokens."""
        return self.num_free_blocks >= self.blocks_needed(num_tokens)

    def num_new_blocks_needed(self, seq: Sequence, num_tokens: int) -> int:
        """How many more blocks ``seq`` needs to reach ``num_tokens`` slots."""
        return max(0, self.blocks_needed(num_tokens) - len(seq.block_table))

    def ensure_capacity(self, seq: Sequence, num_tokens: int) -> None:
        """Grow ``seq.block_table`` so it can hold at least ``num_tokens`` slots.

        Never shrinks the table; allocates only the missing blocks.
        On failure nothing is modified.

        Raises:
            OutOfBlocksError: if the free list is too short.
        """
        missing = self.num_new_blocks_needed(seq, num_tokens)
        if missing > self.num_free_blocks:
            raise OutOfBlocksError(
                f"need {missing} free blocks, only {self.num_free_blocks} available"
            )
        for _ in range(missing):
            seq.block_table.append(self._free_blocks.pop())

    def free(self, seq: Sequence) -> None:
        """Release every block of ``seq`` back to the free list.

        Clears ``seq.block_table``. Safe to call on an empty table.
        """
        self._free_blocks.extend(seq.block_table)
        seq.block_table.clear()

    def stats(self) -> BlockStats:
        """Snapshot of pool usage for benchmarks."""
        return BlockStats(
            total_blocks=self.num_blocks,
            used_blocks=self.num_used_blocks,
            block_size=self.block_size,
        )
