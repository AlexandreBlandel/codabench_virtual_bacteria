"""Trainable attention pooling of compressed genomic representations.

Fixed biological blocks are aggregated using a shared trainable
query and projected into a lower-dimensional genomic embedding.

Attention scores, normalization and weighted aggregation are
computed in FP32 for numerical stability.
"""

import math
from numbers import Integral

import torch
from torch import nn

from src.models.biological_pooling import (
    N_BLOCKS,
    BLOCK_DIM,
)


DEFAULT_GENOMIC_DIM = 512


def masked_attention_pool(blocks, block_masks, query):
    """Aggregate genomic blocks using masked static attention.

    Args:
        blocks (torch.Tensor): Finite floating-point block embeddings
            of shape (batch_size, n_blocks, block_dim).
        block_masks (torch.Tensor): Boolean validity masks of shape
            (batch_size, n_blocks).
        query (torch.Tensor): Trainable attention query of shape
            (block_dim,).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: FP32 pooled representations
            of shape (batch_size, block_dim) and attention weights
            of shape (batch_size, n_blocks).

    Raises:
        ValueError: If input shapes or dtypes are invalid.
    """
    if (
        blocks.ndim != 3
        or blocks.shape[1] == 0
        or blocks.shape[2] == 0
    ):
        raise ValueError(
            "Invalid genomic block shape."
        )

    if block_masks.shape != blocks.shape[:2]:
        raise ValueError(
            "Invalid genomic block mask shape."
        )

    if query.shape != (blocks.shape[-1],):
        raise ValueError(
            "Attention query dimension must match "
            "the genomic block dimension."
        )

    if (
        not blocks.is_floating_point()
        or not query.is_floating_point()
    ):
        raise ValueError(
            "Genomic blocks and attention query "
            "must be floating-point."
        )

    if block_masks.dtype != torch.bool:
        raise ValueError(
            "Genomic block masks must be boolean."
        )

    if (
        blocks.device != block_masks.device
        or blocks.device != query.device
    ):
        raise ValueError(
            "Genomic pooling inputs must share "
            "the same device."
        )

    # Keep attention reductions in FP32, even under
    # mixed-precision training.
    with torch.autocast(
        device_type=blocks.device.type,
        enabled=False,
    ):
        blocks_fp32 = blocks.float()

        scores = torch.matmul(
            blocks_fp32,
            query.float(),
        ) / math.sqrt(blocks.shape[-1])

        scores = scores.masked_fill(
            ~block_masks,
            float("-inf"),
        )

        has_valid_blocks = block_masks.any(
            dim=1,
            keepdim=True,
        )

        # Avoid undefined softmax when every block is masked.
        scores = torch.where(
            has_valid_blocks,
            scores,
            0.0,
        )

        attention_weights = torch.softmax(
            scores,
            dim=1,
        )

        attention_weights = attention_weights.masked_fill(
            ~block_masks,
            0.0,
        )

        pooled = torch.bmm(
            attention_weights.unsqueeze(1),
            blocks_fp32,
        ).squeeze(1)

    return pooled, attention_weights


class GenomicAttentionPool(nn.Module):
    """Convert fixed biological blocks into trainable genomic embeddings.

    A shared attention query selects relevant block information
    independently of experimental conditions. The weighted block
    representation is then projected into the genomic embedding space.
    """

    def __init__(
        self,
        output_dim=DEFAULT_GENOMIC_DIM,
    ):
        """Initialize trainable genomic attention pooling.

        Args:
            output_dim (int): Dimension of the genomic embedding.
        """
        super().__init__()

        if (
            not isinstance(output_dim, Integral)
            or isinstance(output_dim, bool)
            or output_dim <= 0
        ):
            raise ValueError(
                "Genomic embedding dimension must "
                "be a positive integer."
            )

        self.n_blocks = N_BLOCKS
        self.block_dim = BLOCK_DIM
        self.output_dim = int(output_dim)

        # A zero query initially gives uniform attention
        # over all valid biological blocks.
        self.query = nn.Parameter(
            torch.zeros(self.block_dim)
        )

        self.projection = nn.Linear(
            self.block_dim,
            self.output_dim,
        )

    def forward(
        self,
        blocks,
        block_masks,
        return_attention=False,
    ):
        """Compute genomic embeddings from compressed biological blocks.

        Args:
            blocks (torch.Tensor): Fixed genomic block embeddings
                of shape (batch_size, n_blocks, block_dim).
            block_masks (torch.Tensor): Boolean block validity masks
                of shape (batch_size, n_blocks).
            return_attention (bool): Whether to return attention
                weights alongside genomic embeddings.

        Returns:
            torch.Tensor or tuple[torch.Tensor, torch.Tensor]:
                Genomic embeddings of shape
                (batch_size, output_dim), optionally accompanied
                by FP32 attention weights of shape
                (batch_size, n_blocks).

        Raises:
            ValueError: If genomic block dimensions are invalid.
        """
        if (
            blocks.ndim != 3
            or blocks.shape[1] != self.n_blocks
            or blocks.shape[2] != self.block_dim
        ):
            raise ValueError(
                "Unexpected compressed genomic block shape."
            )

        pooled, attention_weights = (
            masked_attention_pool(
                blocks,
                block_masks,
                self.query,
            )
        )

        genomic_embeddings = self.projection(
            pooled.to(
                dtype=self.projection.weight.dtype
            )
        )

        # Fully masked representations must remain zero,
        # including after the biased linear projection.
        genomic_embeddings = genomic_embeddings.masked_fill(
            ~block_masks.any(
                dim=1,
                keepdim=True,
            ),
            0.0,
        )

        if return_attention:
            return (
                genomic_embeddings,
                attention_weights,
            )

        return genomic_embeddings
