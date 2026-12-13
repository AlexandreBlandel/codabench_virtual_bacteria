"""Negative binomial prediction head for gene expression counts.

The predicted log mean combines a learned expression signal with
fixed gene length and sequencing depth offsets.

A shared trainable concentration parameter controls the dispersion
of the negative binomial distribution.

Distribution parameters are computed in FP32 for numerical stability.
"""

import math
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from src.models.metadata_encoder import DEFAULT_D_MODEL


DEFAULT_INITIAL_MEAN = 1000.0
DEFAULT_INITIAL_DISPERSION = 1.0
DEFAULT_MIN_DISPERSION = 1e-4


def inverse_softplus(value):
    """Compute the inverse softplus of a positive scalar.

    Uses a numerically stable expression that avoids overflow
    for large input values.

    Args:
        value (float): Finite positive softplus output.

    Returns:
        float: Unconstrained value whose softplus equals value.

    Raises:
        ValueError: If the input is not finite and positive.
    """
    value = float(value)

    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(
            "Inverse softplus requires a finite positive value."
        )

    return value + math.log(
        -math.expm1(-value)
    )


def add_log_offsets(
    latent_log_expression,
    log_length_ratio,
    log_size_factor,
):
    """Combine latent expression with fixed sequencing offsets.

    Args:
        latent_log_expression (torch.Tensor): Predicted log expression
            of shape (batch_size,).
        log_length_ratio (torch.Tensor): Gene length offsets
            of shape (batch_size,).
        log_size_factor (torch.Tensor): Sequencing depth offsets
            of shape (batch_size,).

    Returns:
        torch.Tensor: Predicted FP32 log mean of shape (batch_size,).

    Raises:
        ValueError: If input shapes, dtypes or devices are invalid.
    """
    if latent_log_expression.ndim != 1:
        raise ValueError(
            "Latent log expression must be one-dimensional."
        )

    if (
        log_length_ratio.shape
        != latent_log_expression.shape
        or log_size_factor.shape
        != latent_log_expression.shape
    ):
        raise ValueError(
            "Expression predictions and offsets must "
            "have identical shapes."
        )

    if not (
        latent_log_expression.is_floating_point()
        and log_length_ratio.is_floating_point()
        and log_size_factor.is_floating_point()
    ):
        raise ValueError(
            "Expression predictions and offsets "
            "must be floating-point."
        )

    if not (
        latent_log_expression.device
        == log_length_ratio.device
        == log_size_factor.device
    ):
        raise ValueError(
            "Expression predictions and offsets "
            "must share the same device."
        )

    with torch.autocast(
        device_type=latent_log_expression.device.type,
        enabled=False,
    ):
        log_mu = (
            latent_log_expression.float()
            + log_length_ratio.float()
            + log_size_factor.float()
        )

    return log_mu
