"""Fixed biological pooling of contextual genomic embeddings.

Genomic windows are divided into upstream, CDS and downstream blocks.
DNA tokens are assigned to blocks using their genomic midpoints.

Block statistics are accumulated in FP32 across sequence chunks.
The resulting mean and maximum embeddings are stored in FP16.
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from src.models.encoder import EMBEDDING_DIM


REGION_BLOCKS = (6, 8, 2)

N_BLOCKS = sum(REGION_BLOCKS)
BLOCK_DIM = 2 * EMBEDDING_DIM


def get_token_spans(tokenizer, sequence, dna_token_ids):
    """Recover the genomic span of each DNA token.

    Coordinates are zero-based and half-open.

    Args:
        tokenizer: Nucleotide Transformer tokenizer.
        sequence (str): Original strand-oriented genomic sequence.
        dna_token_ids (array-like): Token IDs excluding CLS and padding.

    Returns:
        np.ndarray: Token intervals of shape (n_tokens, 2).

    Raises:
        ValueError: If token coordinates cannot be reconstructed
            without ambiguity.
    """
    token_ids = list(dna_token_ids)

    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    if "".join(tokens) != sequence:
        # Recover original token strings when vocabulary conversion
        # has replaced ambiguous genomic symbols with unknown IDs.
        tokens = tokenizer.tokenize(sequence)

        if tokenizer.convert_tokens_to_ids(tokens) != token_ids:
            raise ValueError(
                "Recovered tokens do not match the encoded token IDs."
            )

    if "".join(tokens) != sequence:
        raise ValueError(
            "Cannot reconstruct genomic sequence from tokenizer output."
        )

    if not tokens or any(not token for token in tokens):
        raise ValueError("Invalid DNA token sequence.")

    lengths = np.array(
        [len(token) for token in tokens],
        dtype=np.int64,
    )

    ends = np.cumsum(lengths)
    starts = ends - lengths

    return np.column_stack((starts, ends))


def get_block_boundaries(
    upstream_length,
    cds_length,
    downstream_length,
):
    """Divide each biological region into approximately equal blocks.

    Args:
        upstream_length (int): Actual upstream region length.
        cds_length (int): Actual CDS genomic span.
        downstream_length (int): Actual downstream region length.

    Returns:
        np.ndarray: The 17 boundaries defining the 16 blocks.

    Raises:
        ValueError: If the biological region lengths are invalid.
    """
    lengths = (
        upstream_length,
        cds_length,
        downstream_length,
    )

    if any(length < 0 for length in lengths) or cds_length == 0:
        raise ValueError("Invalid biological region lengths.")

    boundaries = [0]
    offset = 0

    for length, n_blocks in zip(lengths, REGION_BLOCKS):
        region_ends = (
            offset
            + np.arange(1, n_blocks + 1, dtype=np.int64)
            * length // n_blocks
        )

        boundaries.extend(region_ends.tolist())
        offset += length

    return np.asarray(boundaries, dtype=np.int64)


def assign_tokens_to_blocks(token_spans, boundaries):
    """Assign DNA tokens to blocks using their genomic midpoints.

    Tokens exactly on a boundary are assigned to the block on the
    right. Zero-width blocks never receive tokens.

    Args:
        token_spans (np.ndarray): Token intervals of shape (T, 2).
        boundaries (np.ndarray): Biological block boundaries.

    Returns:
        np.ndarray: Block index for each token.

    Raises:
        ValueError: If token spans or block boundaries are invalid.
    """
    token_spans = np.asarray(token_spans, dtype=np.int64)
    boundaries = np.asarray(boundaries, dtype=np.int64)

    if token_spans.ndim != 2 or token_spans.shape[1] != 2:
        raise ValueError("Invalid token span shape.")

    if (
        boundaries.shape != (N_BLOCKS + 1,)
        or boundaries[0] != 0
        or np.any(np.diff(boundaries) < 0)
    ):
        raise ValueError("Invalid block boundaries.")

    starts = token_spans[:, 0]
    ends = token_spans[:, 1]

    if (
        np.any(starts < 0)
        or np.any(ends <= starts)
        or np.any(ends > boundaries[-1])
    ):
        raise ValueError("Token span outside the genomic window.")

    # Compare doubled coordinates to avoid floating-point rounding.
    doubled_midpoints = starts + ends

    return np.searchsorted(
        2 * boundaries[1:],
        doubled_midpoints,
        side="right",
    )
