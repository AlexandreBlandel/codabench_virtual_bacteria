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

@dataclass
class CompressedBatch:
    """Store completed biological representations.

    Attributes:
        representation_indices (np.ndarray): Representation IDs.
        blocks (torch.Tensor): FP16 CPU tensor of shape
            (batch_size, 16, 1024).
        block_masks (torch.Tensor): Boolean CPU tensor of shape
            (batch_size, 16).
    """

    representation_indices: np.ndarray
    blocks: torch.Tensor
    block_masks: torch.Tensor


@torch.inference_mode()
def reduce_encoded_batch(
    encoded_batch,
    tokenizer,
    sequences,
    representations_by_sequence,
):
    """Compute partial biological block statistics on the encoder device.

    Multiple representations of the same DNA sequence reuse the
    same contextual embeddings.

    Args:
        encoded_batch (EncodedBatch): Contextual token embeddings.
        tokenizer: Nucleotide Transformer tokenizer.
        sequences (list[str]): Unique genomic sequences.
        representations_by_sequence (dict): Mapping from sequence IDs
            to pairs of representation IDs and block boundaries.

    Returns:
        tuple: Representation IDs, expected token counts, block sums,
            block maxima and observed token counts.
    """
    hidden = encoded_batch.hidden_states

    batch_size, width, dimension = hidden.shape

    if dimension != EMBEDDING_DIM:
        raise ValueError("Unexpected embedding dimension.")

    representation_ids = []
    representation_slots = {}
    expected_tokens = []

    flat_token_indices = []
    flat_block_indices = []

    spans_by_sequence = {}

    for row, chunk in enumerate(encoded_batch.chunks):
        sequence_idx = chunk.sequence_idx

        if sequence_idx not in spans_by_sequence:
            spans_by_sequence[sequence_idx] = get_token_spans(
                tokenizer,
                sequences[sequence_idx],
                chunk.dna_token_ids,
            )

        spans = spans_by_sequence[sequence_idx][
            chunk.token_start:chunk.token_stop
        ]

        n_tokens = len(spans)

        if n_tokens != len(chunk.input_ids) - 1:
            raise ValueError("Inconsistent chunk token coordinates.")

        # Position zero is CLS. Padding is excluded by construction.
        token_indices = (
            row * width
            + np.arange(1, n_tokens + 1, dtype=np.int64)
        )

        for representation_idx, boundaries in (
            representations_by_sequence[sequence_idx]
        ):
            if representation_idx not in representation_slots:
                representation_slots[representation_idx] = len(
                    representation_ids
                )

                representation_ids.append(representation_idx)
                expected_tokens.append(len(chunk.dna_token_ids))

            slot = representation_slots[representation_idx]

            block_indices = assign_tokens_to_blocks(
                spans,
                boundaries,
            )

            # Each representation receives its own 16 block indices.
            flat_block_indices.append(
                slot * N_BLOCKS + block_indices
            )

            flat_token_indices.append(token_indices)

    if not representation_ids:
        raise ValueError("No biological representations to compress.")

    flat_token_indices = np.concatenate(flat_token_indices)
    flat_block_indices = np.concatenate(flat_block_indices)

    n_representations = len(representation_ids)
    n_groups = n_representations * N_BLOCKS

    counts = np.bincount(
        flat_block_indices,
        minlength=n_groups,
    ).reshape(n_representations, N_BLOCKS)

    token_index = torch.as_tensor(
        flat_token_indices,
        device=hidden.device,
        dtype=torch.long,
    )

    block_index = torch.as_tensor(
        flat_block_indices,
        device=hidden.device,
        dtype=torch.long,
    )

    values = hidden.reshape(-1, dimension).index_select(
        0,
        token_index,
    ).float()

    sums = torch.zeros(
        (n_groups, dimension),
        device=hidden.device,
        dtype=torch.float32,
    )

    maxima = torch.full(
        (n_groups, dimension),
        -torch.inf,
        device=hidden.device,
        dtype=torch.float32,
    )

    sums.index_add_(0, block_index, values)

    maxima.scatter_reduce_(
        0,
        block_index[:, None].expand_as(values),
        values,
        reduce="amax",
        include_self=True,
    )

    return (
        np.asarray(representation_ids, dtype=np.int32),
        np.asarray(expected_tokens, dtype=np.int64),
        sums.reshape(n_representations, N_BLOCKS, dimension),
        maxima.reshape(n_representations, N_BLOCKS, dimension),
        counts,
    )


@torch.inference_mode()
def finalize_block_statistics(sums, maxima, counts):
    """Convert complete block statistics into fixed representations.

    Empty blocks are filled with zeros and marked as invalid.

    Args:
        sums (torch.Tensor): FP32 block sums.
        maxima (torch.Tensor): FP32 block maxima.
        counts (np.ndarray): Number of DNA tokens in each block.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: FP16 compressed blocks
            and Boolean validity masks on CPU.
    """
    counts = torch.as_tensor(
        counts,
        device=sums.device,
    )

    mask = counts > 0

    means = sums / counts.clamp_min(1).unsqueeze(-1)

    means = means.masked_fill(
        ~mask.unsqueeze(-1),
        0.0,
    )

    maxima = maxima.masked_fill(
        ~mask.unsqueeze(-1),
        0.0,
    )

    blocks = torch.cat((means, maxima), dim=-1)

    return blocks.to(torch.float16).cpu(), mask.cpu()


def iter_biological_pooling(
    encoder,
    genomic_data,
    representation_indices,
    batch_size=16,
    tokenizer_batch_size=2048,
):
    """Stream fixed biological representations from frozen embeddings.

    Each unique DNA sequence is encoded once. Partial statistics for
    long sequences are retained until all their chunks are processed.

    Args:
        encoder (FrozenGenomicEncoder): Frozen genomic encoder.
        genomic_data (dict): Output of deduplicate_windows.
        representation_indices (array-like): Representations to compute.
        batch_size (int): Maximum short-segment batch size.
        tokenizer_batch_size (int): Tokenization group size.

    Yields:
        CompressedBatch: Completed FP16 biological representations
            and their validity masks on CPU.

    Raises:
        ValueError: If requested representations are invalid.
        RuntimeError: If chunk aggregation is incomplete or inconsistent.
    """
    representation_indices = list(
        map(int, representation_indices)
    )

    if len(set(representation_indices)) != len(
        representation_indices
    ):
        raise ValueError("Duplicate representation indices.")

    if not representation_indices:
        return

    sequences = genomic_data["sequences"]

    representations = genomic_data[
        "representations"
    ].set_index(
        "representation_idx",
        verify_integrity=True,
    )

    if not set(representation_indices).issubset(
        representations.index
    ):
        raise ValueError("Unknown representation indices.")

    selected = representations.loc[
        representation_indices
    ].reset_index()

    representations_by_sequence = defaultdict(list)

    for row in selected.itertuples(index=False):
        sequence_idx = int(row.sequence_idx)

        if not 0 <= sequence_idx < len(sequences):
            raise ValueError("Invalid sequence index.")

        boundaries = get_block_boundaries(
            row.upstream_length,
            row.cds_length,
            row.downstream_length,
        )

        if boundaries[-1] != len(sequences[sequence_idx]):
            raise ValueError(
                "Region lengths do not match the DNA sequence."
            )

        representations_by_sequence[sequence_idx].append(
            (int(row.representation_idx), boundaries)
        )

    sequence_indices = sorted(representations_by_sequence)

    # Only incomplete representations retain their FP32 statistics.
    pending = {}
    completed = set()

    for encoded_batch in encoder.iter_encoded_batches(
        sequences,
        sequence_indices,
        batch_size=batch_size,
        tokenizer_batch_size=tokenizer_batch_size,
    ):
        with torch.inference_mode():
            (
                representation_ids,
                expected_tokens,
                sums,
                maxima,
                counts,
            ) = reduce_encoded_batch(
                encoded_batch,
                encoder.tokenizer,
                sequences,
                representations_by_sequence,
            )

            ready_slots = []

            for slot, representation_idx in enumerate(
                representation_ids
            ):
                representation_idx = int(representation_idx)

                if representation_idx in completed:
                    raise RuntimeError(
                        "Representation was already completed."
                    )

                if representation_idx in pending:
                    (
                        previous_sums,
                        previous_maxima,
                        previous_counts,
                        previous_total,
                    ) = pending.pop(representation_idx)

                    if previous_total != expected_tokens[slot]:
                        raise RuntimeError(
                            "Inconsistent expected token count."
                        )

                    sums[slot].add_(previous_sums)

                    maxima[slot] = torch.maximum(
                        maxima[slot],
                        previous_maxima,
                    )

                    counts[slot] += previous_counts

                observed_tokens = counts[slot].sum()
                total_tokens = expected_tokens[slot]

                if observed_tokens > total_tokens:
                    raise RuntimeError(
                        "Too many tokens accumulated."
                    )

                if observed_tokens == total_tokens:
                    ready_slots.append(slot)
                    completed.add(representation_idx)

                else:
                    # Clone partial statistics to avoid retaining
                    # the complete batch tensor in GPU memory.
                    pending[representation_idx] = (
                        sums[slot].clone(),
                        maxima[slot].clone(),
                        counts[slot].copy(),
                        total_tokens,
                    )

            result = None

            if ready_slots:
                ready = np.asarray(
                    ready_slots,
                    dtype=np.int64,
                )

                ready_tensor = torch.as_tensor(
                    ready,
                    device=sums.device,
                    dtype=torch.long,
                )

                blocks, block_masks = finalize_block_statistics(
                    sums.index_select(0, ready_tensor),
                    maxima.index_select(0, ready_tensor),
                    counts[ready],
                )

                result = CompressedBatch(
                    representation_indices=representation_ids[ready],
                    blocks=blocks,
                    block_masks=block_masks,
                )

        # Release contextual embeddings before yielding compressed data.
        del encoded_batch, sums, maxima

        if result is not None:
            yield result

    if pending:
        raise RuntimeError("Incomplete genomic representations.")

    if completed != set(representation_indices):
        raise RuntimeError("Some representations were not compressed.")