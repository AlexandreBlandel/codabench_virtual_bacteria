"""Trainable Deep Sets encoder for partial transcriptomic profiles.

Observed read counts are normalized using the provided genomic
length and sequencing depth offsets.

Individual gene-expression observations are encoded using a shared
neural network and aggregated into experiment-level fingerprints.
Variable-size and empty observation sets are supported without padding.
"""

from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from src.models.genomic_pooling import DEFAULT_GENOMIC_DIM


DEFAULT_DEEP_SETS_HIDDEN_DIM = 128
DEFAULT_FINGERPRINT_DIM = 128


def normalize_readcounts(
    readcounts,
    log_length_ratio,
    log_size_factor,
):
    """Normalize observed gene expression using provided offsets.

    Computes log1p(readcount * exp(-length_offset - size_offset))
    in FP32 without explicitly exponentiating the offsets.

    Args:
        readcounts (torch.Tensor): Finite non-negative observed
            read counts of shape (n_observations,).
        log_length_ratio (torch.Tensor): Finite gene length offsets
            of the same shape as readcounts.
        log_size_factor (torch.Tensor): Finite sequencing depth
            offsets of the same shape as readcounts.

    Returns:
        torch.Tensor: Normalized FP32 expression values.

    Raises:
        ValueError: If input shapes, dtypes or devices are invalid.
    """
    if readcounts.ndim != 1:
        raise ValueError(
            "Read counts must be one-dimensional."
        )

    if (
        log_length_ratio.shape != readcounts.shape
        or log_size_factor.shape != readcounts.shape
    ):
        raise ValueError(
            "Read counts and offsets must have identical shapes."
        )

    if (
        readcounts.dtype == torch.bool
        or readcounts.is_complex()
        or not log_length_ratio.is_floating_point()
        or not log_size_factor.is_floating_point()
    ):
        raise ValueError(
            "Invalid read count or offset dtype."
        )

    if (
        readcounts.device != log_length_ratio.device
        or readcounts.device != log_size_factor.device
    ):
        raise ValueError(
            "Read counts and offsets must share the same device."
        )

    with torch.autocast(
        device_type=readcounts.device.type,
        enabled=False,
    ):
        counts = readcounts.float()

        positive = counts > 0

        # Avoid taking the logarithm of zero.
        safe_counts = torch.where(
            positive,
            counts,
            1.0,
        )

        log_expression = (
            safe_counts.log()
            - log_length_ratio.float()
            - log_size_factor.float()
        )

        normalized = F.softplus(
            log_expression
        )

        normalized = torch.where(
            positive,
            normalized,
            0.0,
        )

    return normalized
