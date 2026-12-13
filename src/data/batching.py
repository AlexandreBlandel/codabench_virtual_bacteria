"""Leakage-aware batching for probabilistic gene expression training.

Training observations are grouped by experiment. Target observations
are excluded from the transcriptomic context used to predict them.

Genomic representations are deduplicated within each batch and
loaded from the biological embedding cache.

Each epoch covers every selected training observation exactly once
as a target, while transcriptomic contexts are resampled.
"""

import math
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch

from src.models.deep_sets import normalize_readcounts


DEFAULT_BATCH_SIZE = 2048
DEFAULT_MAX_TARGETS_PER_CONTEXT = 512
DEFAULT_MAX_CONTEXTS_PER_BATCH = 16
DEFAULT_MAX_FINGERPRINT_OBSERVATIONS = 512

DEFAULT_PARTIAL_OBSERVED_FRACTION = 0.7
DEFAULT_NEAR_COMPLETE_TARGET_FRACTION = 0.01
DEFAULT_NEAR_COMPLETE_PROBABILITY = 0.25
DEFAULT_MISSING_PROBABILITY = 0.15

DEFAULT_SEED = 42

INT32_MAX = np.iinfo(np.int32).max


@dataclass(frozen=True)
class BatchConfig:
    """Configuration for context-aware training batches."""

    batch_size: int = DEFAULT_BATCH_SIZE

    max_targets_per_context: int = (
        DEFAULT_MAX_TARGETS_PER_CONTEXT
    )

    max_contexts_per_batch: int = (
        DEFAULT_MAX_CONTEXTS_PER_BATCH
    )

    max_fingerprint_observations: int = (
        DEFAULT_MAX_FINGERPRINT_OBSERVATIONS
    )

    partial_observed_fraction: float = (
        DEFAULT_PARTIAL_OBSERVED_FRACTION
    )

    near_complete_target_fraction: float = (
        DEFAULT_NEAR_COMPLETE_TARGET_FRACTION
    )

    near_complete_probability: float = (
        DEFAULT_NEAR_COMPLETE_PROBABILITY
    )

    missing_probability: float = (
        DEFAULT_MISSING_PROBABILITY
    )

    seed: int = DEFAULT_SEED

    def __post_init__(self):
        positive_integer_fields = (
            "batch_size",
            "max_targets_per_context",
            "max_contexts_per_batch",
            "max_fingerprint_observations",
        )

        for name in positive_integer_fields:
            value = getattr(self, name)

            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        if self.max_targets_per_context > self.batch_size:
            raise ValueError(
                "A context cannot exceed the batch size."
            )

        if (
            self.max_fingerprint_observations
            > DEFAULT_MAX_FINGERPRINT_OBSERVATIONS
        ):
            raise ValueError(
                "A fingerprint cannot contain more "
                "than 512 observations."
            )

        for name in (
            "partial_observed_fraction",
            "near_complete_target_fraction",
        ):
            value = getattr(self, name)

            if not 0.0 < value < 1.0:
                raise ValueError(
                    f"{name} must belong to (0, 1)."
                )

        for name in (
            "near_complete_probability",
            "missing_probability",
        ):
            value = getattr(self, name)

            if not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{name} must belong to [0, 1]."
                )

        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, Integral)
            or self.seed < 0
        ):
            raise ValueError(
                "The random seed must be a "
                "non-negative integer."
            )
