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
