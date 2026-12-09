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

@dataclass
class EncodedBatch:
    """Store token embeddings and their genomic chunk metadata.

    Attributes:
        chunks (tuple[TokenChunk, ...]): Encoded genomic segments.
        hidden_states (torch.Tensor): Padded token embeddings of shape
            (batch_size, padded_length, embedding_dim).
        backend (str): Attention execution path used for this batch.
    """

    chunks: tuple[TokenChunk, ...]
    hidden_states: torch.Tensor
    backend: str

    def dna_embeddings(self, index):
        """Return embeddings excluding CLS and padding.

        Args:
            index (int): Position of the chunk within the batch.

        Returns:
            torch.Tensor: DNA token embeddings for the chunk.
        """
        length = len(self.chunks[index].input_ids)

        return self.hidden_states[index, 1:length]


class FrozenGenomicEncoder:
    """Frozen Nucleotide Transformer encoder for genomic windows."""

    def __init__(
        self,
        model_path,
        device=None,
        dtype=None,
        backend="auto",
    ):
        """Initialize the frozen encoder and tokenizer.

        Args:
            model_path (str or Path): Local pinned model snapshot.
            device (str or torch.device, optional): Execution device.
            dtype (torch.dtype, optional): Model precision.
                Defaults to FP16 on CUDA and FP32 on CPU.
            backend (str): Auto, eager, flash or efficient attention.
                Automatic selection falls back to corrected eager
                attention if optimized kernels are unavailable.
        """
        if backend not in ("auto", "eager", "flash", "efficient"):
            raise ValueError(f"Unknown attention backend: {backend}")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)

        if dtype is None:
            dtype = (
                torch.float16
                if self.device.type == "cuda"
                else torch.float32
            )

        if dtype not in (torch.float16, torch.float32):
            raise ValueError("Unsupported encoder precision.")

        if self.device.type == "cpu" and dtype == torch.float16:
            raise ValueError("Use FP32 for CPU encoding.")

        if (
            self.device.type != "cuda"
            and backend in BACKENDS
        ):
            raise ValueError("Optimized backends require CUDA.")

        self.dtype = dtype
        self.backend = backend

        self.inside_sdpa = False
        self.key_mask = None

        self._hooks = []
        self._patched_attention = []
        self._unavailable_backends = set()

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
        )

        if (
            self.tokenizer.padding_side != "right"
            or self.tokenizer.model_max_length != MAX_TOKENS
        ):
            raise ValueError("Unexpected tokenizer configuration.")

        model = AutoModelForMaskedLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_safetensors=True,
            torch_dtype=dtype,
            local_files_only=True,
        )

        # Only the contextual encoder is required.
        self.encoder = model.esm

        del model

        if self.encoder.config.hidden_size != EMBEDDING_DIM:
            raise ValueError("Unexpected genomic embedding dimension.")

        self.encoder.requires_grad_(False)
        self.encoder.eval()
        self.encoder.to(self.device)

        self._configure_attention()

    def _configure_attention(self):
        """Install inference-only attention optimizations."""
        for layer in self.encoder.encoder.layer:
            attention = layer.attention.self

            if self.dtype == torch.float16:
                handle = attention.dropout.register_forward_hook(
                    partial(_match_value_dtype, attention)
                )

                self._hooks.append(handle)

            if self.backend != "eager":
                original = attention.forward

                self._patched_attention.append(
                    (attention, original)
                )

                attention.forward = partial(
                    _sdpa_forward,
                    attention,
                    original,
                    self,
                )

    def _backend_candidates(self, padded):
        """Return attention backends in order of preference."""
        if self.backend != "auto":
            return [self.backend]

        if (
            self.device.type != "cuda"
            or self.dtype != torch.float16
        ):
            return ["eager"]

        major, _ = torch.cuda.get_device_capability(
            self.device
        )

        if major >= 8 and not padded:
            return ["flash", "efficient", "eager"]

        return ["efficient", "eager"]

    def _forward(self, input_ids, attention_mask, backend, padded):
        """Run one frozen encoder forward pass."""
        self.inside_sdpa = backend != "eager"

        try:
            if self.inside_sdpa and padded:
                keep = attention_mask[:, None, None, :]

                # Align mask row strides without adding visible tokens.
                width = keep.shape[-1]
                aligned = (width + 7) // 8 * 8

                self.key_mask = F.pad(
                    keep,
                    (0, aligned - width),
                )[..., :width]

            def forward():
                return self.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                    output_attentions=False,
                    return_dict=True,
                ).last_hidden_state

            with torch.autocast(
                device_type=self.device.type,
                enabled=False,
            ):
                if backend == "eager":
                    return forward()

                with sdpa_kernel([BACKENDS[backend]]):
                    return forward()

        finally:
            self.inside_sdpa = False
            self.key_mask = None

    @staticmethod
    def _kernel_unavailable(error):
        """Identify unsupported SDPA kernel errors."""
        message = str(error).lower()

        return any(
            pattern in message
            for pattern in (
                "no available kernel",
                "no viable backend",
                "no suitable kernel",
            )
        )

    @torch.inference_mode()
    def encode_batch(self, chunks):
        """Encode a batch of genomic token segments.

        Args:
            chunks (list[TokenChunk]): Segments to encode.

        Returns:
            EncodedBatch: Padded contextual embeddings and metadata.

        Raises:
            RuntimeError: If encoding fails for reasons other than
                an unavailable optimized attention kernel.
        """
        if self.encoder is None:
            raise RuntimeError("The genomic encoder is closed.")

        input_ids, attention_mask = collate_chunks(
            chunks,
            self.tokenizer.pad_token_id,
        )

        padded = not bool(attention_mask.all())

        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)

        for backend in self._backend_candidates(padded):
            backend_key = (backend, padded)

            if backend_key in self._unavailable_backends:
                continue

            try:
                hidden_states = self._forward(
                    input_ids,
                    attention_mask,
                    backend,
                    padded,
                )

            except RuntimeError as error:
                if (
                    self.backend != "auto"
                    or backend == "eager"
                    or not self._kernel_unavailable(error)
                ):
                    raise

                self._unavailable_backends.add(backend_key)

                warnings.warn(
                    f"{backend} SDPA is unavailable. "
                    "Trying the next attention backend.",
                    RuntimeWarning,
                )

                continue

            return EncodedBatch(
                chunks=tuple(chunks),
                hidden_states=hidden_states,
                backend=backend,
            )

        raise RuntimeError("No compatible attention backend.")

    def iter_encoded_batches(
        self,
        sequences,
        sequence_indices,
        batch_size=16,
        tokenizer_batch_size=2048,
    ):
        """Stream contextual genomic embeddings in bounded batches.

        Sequences are tokenized in groups to limit CPU memory usage.
        Segments within each group are bucketed by token length.

        Args:
            sequences (list[str]): Unique genomic sequence collection.
            sequence_indices (array-like): Sequence indices to encode.
            batch_size (int): Maximum short-segment batch size.
            tokenizer_batch_size (int): Number of sequences tokenized
                before constructing length-aware batches.

        Yields:
            EncodedBatch: Contextual embeddings on the encoder device.
        """
        sequence_indices = list(map(int, sequence_indices))

        if batch_size < 1 or tokenizer_batch_size < 1:
            raise ValueError("Batch sizes must be positive.")

        if len(set(sequence_indices)) != len(sequence_indices):
            raise ValueError("Duplicate sequence indices.")

        if any(
            idx < 0 or idx >= len(sequences)
            for idx in sequence_indices
        ):
            raise ValueError("Invalid sequence index.")

        for start in range(
            0, len(sequence_indices), tokenizer_batch_size
        ):
            group = sequence_indices[
                start:start + tokenizer_batch_size
            ]

            chunks = tokenize_sequences(
                self.tokenizer,
                sequences,
                group,
            )

            for batch in iter_length_batches(chunks, batch_size):
                yield self.encode_batch(batch)

    def close(self):
        """Restore original attention methods and release the model."""
        for handle in self._hooks:
            handle.remove()

        for attention, original in self._patched_attention:
            attention.forward = original

        self._hooks.clear()
        self._patched_attention.clear()

        self.encoder = None

    def __enter__(self):
        """Return the encoder for context-managed execution."""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Release model resources when leaving the context."""
        self.close()