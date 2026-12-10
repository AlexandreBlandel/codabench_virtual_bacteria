"""Disk-backed cache for fixed genomic representations.

Compressed biological embeddings are stored in immutable NumPy
shards and accessed by representation index.

The cache supports incremental population and selective memory-mapped
reads. A manifest prevents reuse across incompatible genomic data
or encoder configurations.
"""

import hashlib
import json
import os
import shutil
import struct
import tempfile

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from src.models.encoder import (
    MODEL_ID,
    REVISION,
    MAX_TOKENS,
    EMBEDDING_DIM,
)

from src.models.biological_pooling import (
    REGION_BLOCKS,
    N_BLOCKS,
    BLOCK_DIM,
)


CACHE_VERSION = 1
DEFAULT_SHARD_SIZE = 1024
DEFAULT_MAX_OPEN_SHARDS = 32


def fingerprint_genomic_data(genomic_data):
    """Fingerprint genomic sequences and biological representations.

    The fingerprint is sensitive to sequence contents, sequence indices,
    representation indices and biological region lengths.

    Args:
        genomic_data (dict): Output of deduplicate_windows.

    Returns:
        str: SHA-256 fingerprint.

    Raises:
        ValueError: If representation indices or geometries are invalid.
    """
    sequences = genomic_data["sequences"]

    representations = genomic_data[
        "representations"
    ].sort_values("representation_idx")

    columns = [
        "representation_idx",
        "sequence_idx",
        "upstream_length",
        "cds_length",
        "downstream_length",
    ]

    geometry = representations[
        columns
    ].to_numpy(dtype=np.int64)

    if not np.array_equal(
        geometry[:, 0],
        np.arange(len(geometry)),
    ):
        raise ValueError(
            "Representation indices must be consecutive."
        )

    sequence_indices = geometry[:, 1]

    if (
        np.any(sequence_indices < 0)
        or np.any(sequence_indices >= len(sequences))
    ):
        raise ValueError("Invalid sequence indices.")

    if (
        np.any(geometry[:, 2:] < 0)
        or np.any(geometry[:, 3] == 0)
    ):
        raise ValueError("Invalid biological region lengths.")

    sequence_lengths = np.asarray(
        [len(sequence) for sequence in sequences],
        dtype=np.int64,
    )

    if not np.array_equal(
        geometry[:, 2:].sum(axis=1),
        sequence_lengths[sequence_indices],
    ):
        raise ValueError(
            "Biological region lengths do not match sequences."
        )

    digest = hashlib.sha256()

    digest.update(
        struct.pack("<QQ", len(sequences), len(geometry))
    )

    for sequence in sequences:
        encoded = sequence.encode("ascii")

        # Include the length to delimit successive sequences.
        digest.update(struct.pack("<Q", len(encoded)))
        digest.update(encoded)

    # Use a fixed byte order for portable fingerprints.
    digest.update(
        geometry.astype("<i8", copy=False).tobytes()
    )

    return digest.hexdigest()


def build_cache_manifest(
    genomic_data,
    encoder_dtype="float16",
    encoder_backend="auto",
):
    """Describe the configuration required to reuse a cache.

    Args:
        genomic_data (dict): Indexed genomic data.
        encoder_dtype (str): Precision used by the frozen encoder.
        encoder_backend (str): Requested attention backend policy.

    Returns:
        dict: Serializable cache compatibility manifest.
    """
    return {
        "cache_version": CACHE_VERSION,
        "genomic_fingerprint": fingerprint_genomic_data(
            genomic_data
        ),
        "n_sequences": len(genomic_data["sequences"]),
        "n_representations": len(
            genomic_data["representations"]
        ),
        "encoder": {
            "model_id": MODEL_ID,
            "revision": REVISION,
            "dtype": str(encoder_dtype).removeprefix("torch."),
            "backend": encoder_backend,
            "max_tokens": MAX_TOKENS,
            "embedding_dim": EMBEDDING_DIM,
        },
        "pooling": {
            "region_blocks": list(REGION_BLOCKS),
            "assignment": "token_midpoint_right",
            "statistics": ["mean", "max"],
            "reduction_dtype": "float32",
        },
        "storage": {
            "n_blocks": N_BLOCKS,
            "block_dim": BLOCK_DIM,
            "embedding_dtype": "float16",
            "mask_dtype": "bool",
            "index_dtype": "int32",
        },
    }


def initialize_cache_manifest(root, expected):
    """Create or validate the cache compatibility manifest.

    Args:
        root (Path): Cache directory.
        expected (dict): Expected configuration.

    Returns:
        dict: Validated manifest.

    Raises:
        ValueError: If the existing cache is incompatible or invalid.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    path = root / "manifest.json"

    if path.exists():
        with path.open("r", encoding="utf-8") as file:
            actual = json.load(file)

        if actual != expected:
            raise ValueError(
                f"Incompatible genomic cache: {root}. "
                "Use a separate cache directory or rebuild it."
            )

        return actual

    if any(root.iterdir()):
        raise ValueError(
            "Cannot initialize a non-empty cache directory "
            "without a manifest."
        )

    # Publish the manifest only after it has been fully written.
    temporary = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=root,
            prefix=".manifest-",
            delete=False,
        ) as file:
            temporary = Path(file.name)

            json.dump(expected, file, indent=2, sort_keys=True)
            file.write("\n")

        os.replace(temporary, path)

    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    return expected


class BiologicalCache:
    """Incrementally populated disk cache of genomic representations.

    Shards are immutable after publication. Representation indices
    map to physical shard and row indices through compact arrays.

    The cache is intended for single-writer use.
    """

    def __init__(
        self,
        root,
        genomic_data,
        encoder_dtype="float16",
        encoder_backend="auto",
        shard_size=DEFAULT_SHARD_SIZE,
        max_open_shards=DEFAULT_MAX_OPEN_SHARDS,
    ):
        """Initialize or reopen a compatible genomic cache.

        Args:
            root (str or Path): Cache directory.
            genomic_data (dict): Indexed genomic data.
            encoder_dtype (str): Frozen encoder precision.
            encoder_backend (str): Encoder attention backend policy.
            shard_size (int): Maximum size of newly written shards.
            max_open_shards (int): Maximum cached memory maps.
        """
        if shard_size <= 0 or max_open_shards <= 0:
            raise ValueError(
                "Shard size and open-shard limit must be positive."
            )

        self.root = Path(root)
        self.shard_size = int(shard_size)
        self.max_open_shards = int(max_open_shards)

        expected = build_cache_manifest(
            genomic_data,
            encoder_dtype=encoder_dtype,
            encoder_backend=encoder_backend,
        )

        self.manifest = initialize_cache_manifest(
            self.root,
            expected,
        )

        self.n_representations = self.manifest[
            "n_representations"
        ]

        # Negative locations identify uncached representations.
        self._shard_by_rep = np.full(
            self.n_representations,
            -1,
            dtype=np.int32,
        )

        self._row_by_rep = np.full(
            self.n_representations,
            -1,
            dtype=np.int32,
        )

        self._shards = []
        self._open_shards = OrderedDict()
        self._n_cached = 0

        for path in sorted(self.root.glob("shard_*")):
            expected_name = (
                f"shard_{len(self._shards):08d}"
            )

            if not path.is_dir() or path.name != expected_name:
                raise ValueError(
                    f"Unexpected cache shard: {path}"
                )

            self._register_shard(path)

    def __len__(self):
        """Return the number of cached representations."""
        return self._n_cached

    def _validate_indices(self, representation_indices):
        """Normalize and validate requested representation IDs."""
        indices = np.asarray(representation_indices)

        if indices.ndim != 1:
            raise ValueError(
                "Representation indices must be one-dimensional."
            )

        if len(indices) == 0:
            return np.empty(0, dtype=np.int64)

        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError(
                "Representation indices must be integers."
            )

        if (
            np.any(indices < 0)
            or np.any(indices >= self.n_representations)
        ):
            raise IndexError(
                "Representation index outside the cache domain."
            )

        return indices.astype(np.int64, copy=False)

    def _register_shard(self, path):
        """Validate a published shard and register its locations."""
        indices = np.load(
            path / "representation_indices.npy",
            allow_pickle=False,
        )

        if indices.dtype != np.int32:
            raise ValueError("Invalid shard index dtype.")

        indices = self._validate_indices(indices)

        if len(indices) == 0:
            raise ValueError("Empty cache shard.")

        if len(np.unique(indices)) != len(indices):
            raise ValueError(
                "Duplicate representation indices within shard."
            )

        if np.any(self._shard_by_rep[indices] >= 0):
            raise ValueError(
                "Representations occur in multiple cache shards."
            )

        embeddings = np.load(
            path / "embeddings.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        masks = np.load(
            path / "block_masks.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        if (
            embeddings.shape
            != (len(indices), N_BLOCKS, BLOCK_DIM)
            or embeddings.dtype != np.float16
        ):
            raise ValueError(
                "Invalid shard embedding shape or dtype."
            )

        if (
            masks.shape != (len(indices), N_BLOCKS)
            or masks.dtype != np.bool_
        ):
            raise ValueError(
                "Invalid shard mask shape or dtype."
            )

        shard_idx = len(self._shards)

        self._shard_by_rep[indices] = shard_idx

        self._row_by_rep[indices] = np.arange(
            len(indices),
            dtype=np.int32,
        )

        self._shards.append(path)
        self._n_cached += len(indices)

    def _get_shard(self, shard_idx):
        """Return memory-mapped embeddings and masks from a shard."""
        if shard_idx in self._open_shards:
            self._open_shards.move_to_end(shard_idx)

            return self._open_shards[shard_idx]

        path = self._shards[shard_idx]

        embeddings = np.load(
            path / "embeddings.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        masks = np.load(
            path / "block_masks.npy",
            mmap_mode="r",
            allow_pickle=False,
        )

        self._open_shards[shard_idx] = (
            embeddings,
            masks,
        )

        if len(self._open_shards) > self.max_open_shards:
            self._open_shards.popitem(last=False)

        return embeddings, masks

    def missing(self, representation_indices):
        """Return sorted unique IDs absent from the cache.

        Args:
            representation_indices (array-like): Requested IDs.

        Returns:
            np.ndarray: Uncached representation IDs.
        """
        indices = self._validate_indices(
            representation_indices
        )

        return np.unique(
            indices[self._shard_by_rep[indices] < 0]
        ).astype(np.int32)

    def read(self, representation_indices):
        """Read compressed representations in the requested order.

        Duplicate requested indices are allowed. Reads are grouped
        by shard and restored to the original request order.

        Args:
            representation_indices (array-like): Requested IDs.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: FP16 embeddings and
                Boolean masks as CPU tensors.

        Raises:
            KeyError: If any requested representation is missing.
        """
        indices = self._validate_indices(
            representation_indices
        )

        shard_indices = self._shard_by_rep[indices]

        if np.any(shard_indices < 0):
            missing = indices[shard_indices < 0]

            raise KeyError(
                f"{len(missing)} requested entries are missing "
                f"from the cache. Examples: {missing[:5].tolist()}"
            )

        blocks = np.empty(
            (len(indices), N_BLOCKS, BLOCK_DIM),
            dtype=np.float16,
        )

        masks = np.empty(
            (len(indices), N_BLOCKS),
            dtype=np.bool_,
        )

        if len(indices) == 0:
            return (
                torch.from_numpy(blocks),
                torch.from_numpy(masks),
            )

        # Group requests by physical shard.
        order = np.argsort(
            shard_indices,
            kind="stable",
        )

        sorted_shards = shard_indices[order]

        group_boundaries = (
            np.flatnonzero(np.diff(sorted_shards)) + 1
        )

        for positions in np.split(order, group_boundaries):
            shard_idx = int(shard_indices[positions[0]])

            row_indices = self._row_by_rep[
                indices[positions]
            ]

            shard_blocks, shard_masks = self._get_shard(
                shard_idx
            )

            # Advanced indexing copies only the requested rows.
            blocks[positions] = shard_blocks[row_indices]
            masks[positions] = shard_masks[row_indices]

        return (
            torch.from_numpy(blocks),
            torch.from_numpy(masks),
        )

    def close(self):
        """Release retained memory-mapped shard references."""
        self._open_shards.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
    
    def _write_shard(self, indices, blocks, masks):
        """Write and publish an immutable cache shard.
        A temporary directory prevents partially written shards
        from being registered as completed cache entries.
        """
        destination = self.root / (
            f"shard_{len(self._shards):08d}"
        )

        if destination.exists():
            raise FileExistsError(destination)

        temporary = Path(
            tempfile.mkdtemp(
                prefix=".pending-",
                dir=self.root,
            )
        )

        try:
            np.save(
                temporary / "representation_indices.npy",
                indices,
                allow_pickle=False,
            )

            np.save(
                temporary / "embeddings.npy",
                blocks,
                allow_pickle=False,
            )

            np.save(
                temporary / "block_masks.npy",
                masks,
                allow_pickle=False,
            )

            # Publish the complete shard in a single rename.
            temporary.rename(destination)

        finally:
            shutil.rmtree(
                temporary,
                ignore_errors=True,
            )

        self._register_shard(destination)

    def append(self, compressed_batches):
        """Append new compressed representations to the cache.

        Incoming batches are accumulated in a bounded buffer and
        written as immutable shards. Existing representations are
        never overwritten.

        Args:
            compressed_batches (Iterable[CompressedBatch]):
                Streaming output of iter_biological_pooling.

        Returns:
            int: Number of newly cached representations.

        Raises:
            ValueError: If batches are invalid or contain duplicate
                or already cached representation indices.
        """
        index_buffer = np.empty(
            self.shard_size,
            dtype=np.int32,
        )

        block_buffer = np.empty(
            (self.shard_size, N_BLOCKS, BLOCK_DIM),
            dtype=np.float16,
        )

        mask_buffer = np.empty(
            (self.shard_size, N_BLOCKS),
            dtype=np.bool_,
        )

        buffered_ids = set()

        filled = 0
        n_written = 0

        for batch in compressed_batches:
            indices = self._validate_indices(
                batch.representation_indices
            )

            n_rows = len(indices)

            if n_rows == 0:
                continue

            blocks = batch.blocks.detach().numpy()
            masks = batch.block_masks.detach().numpy()

            if (
                blocks.shape != (n_rows, N_BLOCKS, BLOCK_DIM)
                or blocks.dtype != np.float16
            ):
                raise ValueError(
                    "Invalid compressed embedding shape or dtype."
                )

            if (
                masks.shape != (n_rows, N_BLOCKS)
                or masks.dtype != np.bool_
            ):
                raise ValueError(
                    "Invalid compressed mask shape or dtype."
                )

            if not np.isfinite(blocks).all():
                raise ValueError(
                    "Non-finite compressed embeddings."
                )

            if not masks.any(axis=1).all():
                raise ValueError(
                    "Representations must contain a valid block."
                )

            if np.any(blocks[~masks] != 0):
                raise ValueError(
                    "Invalid blocks must contain only zeros."
                )

            if len(np.unique(indices)) != n_rows:
                raise ValueError(
                    "Duplicate indices within compressed batch."
                )

            if np.any(self._shard_by_rep[indices] >= 0):
                raise ValueError(
                    "Some representations are already cached."
                )

            if any(
                int(index) in buffered_ids
                for index in indices
            ):
                raise ValueError(
                    "Duplicate indices in pending shard."
                )

            cursor = 0

            while cursor < n_rows:
                available = self.shard_size - filled

                take = min(
                    available,
                    n_rows - cursor,
                )

                source = slice(cursor, cursor + take)

                target = slice(filled, filled + take)

                index_buffer[target] = indices[source]
                block_buffer[target] = blocks[source]
                mask_buffer[target] = masks[source]

                buffered_ids.update(
                    map(int, indices[source])
                )

                filled += take
                cursor += take

                if filled == self.shard_size:
                    self._write_shard(
                        index_buffer,
                        block_buffer,
                        mask_buffer,
                    )

                    n_written += filled

                    filled = 0
                    buffered_ids.clear()

        # Publish the final partially filled shard.
        if filled:
            self._write_shard(
                index_buffer[:filled],
                block_buffer[:filled],
                mask_buffer[:filled],
            )

            n_written += filled

        return n_written
