"""Frozen genomic encoding with Nucleotide Transformer.

This module provides memory-efficient token-level genomic embeddings
using native FP16 inference, optimized attention and length-aware
batching.

Long sequences are segmented without truncation. Chunk metadata
preserves the positions of DNA tokens within the original sequence.
"""

import warnings
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForMaskedLM, AutoTokenizer


MODEL_ID = "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species"
REVISION = "f34324c6fde36a4f635f0f1f06cac5d25acd6798"

EMBEDDING_DIM = 512
MAX_TOKENS = 2048

BUCKETS = (128, 256, 512, 768, 1024, 1536, 2048)

BACKENDS = {
    "flash": SDPBackend.FLASH_ATTENTION,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
}


def resolve_model_snapshot(project_root):
    """Resolve the pinned local Nucleotide Transformer checkpoint.

    Args:
        project_root (str or Path): Project root directory.

    Returns:
        Path: Directory containing the pinned model snapshot.

    Raises:
        FileNotFoundError: If a required model asset is missing.
    """
    cache = Path(project_root) / "cache" / "huggingface"

    snapshot = (
        cache
        / f"models--{MODEL_ID.replace('/', '--')}"
        / "snapshots"
        / REVISION
    )

    required_files = (
        "config.json",
        "model.safetensors",
        "modeling_esm.py",
        "vocab.txt",
    )

    for filename in required_files:
        if not (snapshot / filename).is_file():
            raise FileNotFoundError(
                f"Missing model asset: {snapshot / filename}"
            )

    return snapshot


@dataclass(frozen=True)
class TokenChunk:
    """Represent a tokenized segment of a genomic sequence.

    Attributes:
        sequence_idx (int): Index of the original unique DNA sequence.
        token_start (int): Start index among the original DNA tokens.
        input_ids (tuple): Segment token IDs, including the CLS token.
        dna_token_ids (tuple): Complete original DNA token IDs,
            excluding CLS.
    """

    sequence_idx: int
    token_start: int
    input_ids: tuple[int, ...]
    dna_token_ids: tuple[int, ...]

    @property
    def token_stop(self):
        """Return the exclusive DNA token end index."""
        return self.token_start + len(self.input_ids) - 1


def split_tokens(sequence_idx, tokens, cls_id):
    """Segment tokenized DNA without dropping any genomic tokens.

    Each segment contains at most 2,047 DNA tokens and one CLS token.

    Args:
        sequence_idx (int): Unique DNA sequence index.
        tokens (list): Complete tokenized sequence, including CLS.
        cls_id (int): CLS token identifier.

    Returns:
        list[TokenChunk]: Consecutive segments of the sequence.

    Raises:
        ValueError: If the expected CLS token or DNA tokens are missing.
    """
    if len(tokens) < 2 or tokens[0] != cls_id:
        raise ValueError("Expected CLS followed by DNA tokens.")

    dna_tokens = tuple(tokens[1:])
    capacity = MAX_TOKENS - 1

    chunks = []

    for start in range(0, len(dna_tokens), capacity):
        segment = dna_tokens[start:start + capacity]

        chunks.append(
            TokenChunk(
                sequence_idx=int(sequence_idx),
                token_start=start,
                input_ids=(cls_id, *segment),
                dna_token_ids=dna_tokens,
            )
        )

    return chunks


def tokenize_sequences(tokenizer, sequences, sequence_indices):
    """Tokenize genomic sequences and preserve their identities.

    Args:
        tokenizer: Pinned Nucleotide Transformer tokenizer.
        sequences (list[str]): Complete genomic sequence collection.
        sequence_indices (array-like): Indices to tokenize.

    Returns:
        list[TokenChunk]: Tokenized genomic segments.
    """
    sequence_indices = list(sequence_indices)

    if not sequence_indices:
        return []

    selected_sequences = [
        sequences[idx] for idx in sequence_indices
    ]

    tokenized = tokenizer(
        selected_sequences,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        verbose=False,
    )["input_ids"]

    chunks = []

    for sequence_idx, tokens in zip(sequence_indices, tokenized):
        chunks.extend(
            split_tokens(
                sequence_idx,
                tokens,
                tokenizer.cls_token_id,
            )
        )

    return chunks


def iter_length_batches(chunks, batch_size=16):
    """Group tokenized segments into length-aware batches.

    Long segments use smaller batches to limit peak memory consumption.

    Args:
        chunks (list[TokenChunk]): Tokenized genomic segments.
        batch_size (int): Maximum batch size for short segments.

    Yields:
        list[TokenChunk]: Length-sorted batches.
    """
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")

    buckets = defaultdict(list)

    for chunk in chunks:
        length = len(chunk.input_ids)

        if not 2 <= length <= MAX_TOKENS:
            raise ValueError("Invalid token chunk length.")

        upper = BUCKETS[
            np.searchsorted(BUCKETS, length, side="left")
        ]

        buckets[upper].append(chunk)

    for upper, entries in sorted(buckets.items()):
        entries.sort(key=lambda chunk: len(chunk.input_ids))

        if upper <= 512:
            size = batch_size
        elif upper <= 1024:
            size = min(batch_size, 8)
        else:
            size = min(batch_size, 4)

        for start in range(0, len(entries), size):
            yield entries[start:start + size]


def collate_chunks(chunks, pad_id):
    """Construct a dynamically right-padded token batch.

    Args:
        chunks (list[TokenChunk]): Tokenized segments.
        pad_id (int): Padding token identifier.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Input IDs and Boolean
            attention mask, both on CPU.
    """
    if not chunks:
        raise ValueError("Cannot collate an empty batch.")

    lengths = np.array(
        [len(chunk.input_ids) for chunk in chunks],
        dtype=np.int64,
    )

    width = int(lengths.max())

    if lengths.min() < 2 or width > MAX_TOKENS:
        raise ValueError("Invalid batch token lengths.")

    input_ids = np.full(
        (len(chunks), width),
        pad_id,
        dtype=np.int64,
    )

    for i, chunk in enumerate(chunks):
        input_ids[i, :lengths[i]] = chunk.input_ids

    attention_mask = (
        np.arange(width)[None, :] < lengths[:, None]
    )

    return (
        torch.from_numpy(input_ids),
        torch.from_numpy(attention_mask),
    )

def _match_value_dtype(attention, module, inputs, output):
    """Match eager attention probabilities to the value projection."""
    return output.to(dtype=attention.value.weight.dtype)


def _sdpa_forward(
    attention,
    original,
    runner,
    hidden_states,
    attention_mask=None,
    head_mask=None,
    encoder_hidden_states=None,
    encoder_attention_mask=None,
    past_key_value=None,
    output_attentions=False,
):
    """Replace supported frozen self-attention calls with SDPA.

    Unsupported attention configurations retain the original
    checkpoint implementation.
    """
    if (
        attention.training
        or head_mask is not None
        or encoder_hidden_states is not None
        or past_key_value is not None
        or output_attentions
        or attention.is_decoder
        or attention.position_embedding_type != "rotary"
        or not runner.inside_sdpa
    ):
        return original(
            hidden_states,
            attention_mask,
            head_mask,
            encoder_hidden_states,
            encoder_attention_mask,
            past_key_value,
            output_attentions,
        )

    query = attention.query(hidden_states)
    key = attention.key(hidden_states)
    value = attention.value(hidden_states)

    query = attention.transpose_for_scores(query)
    key = attention.transpose_for_scores(key)
    value = attention.transpose_for_scores(value)

    # Preserve the checkpoint's scaling order before RoPE.
    query = query * attention.attention_head_size ** -0.5

    query, key = attention.rotary_embeddings(query, key)

    # RoPE may promote query and key to FP32.
    # SDPA requires a common dtype for Q, K and V.
    context = F.scaled_dot_product_attention(
        query.to(value.dtype),
        key.to(value.dtype),
        value,
        attn_mask=runner.key_mask,
        dropout_p=0.0,
        is_causal=False,
        scale=1.0,
    )

    context = context.transpose(1, 2).contiguous()

    return (
        context.view(
            *context.shape[:2],
            attention.all_head_size,
        ),
    )

