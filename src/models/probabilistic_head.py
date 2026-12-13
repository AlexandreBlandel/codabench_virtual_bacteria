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


class NegativeBinomialHead(nn.Module):
    """Predict negative binomial parameters from fused representations.

    A trainable linear projection predicts latent log expression.
    Fixed offsets account for gene length and sequencing depth.

    The negative binomial concentration parameter is learned globally
    and shared across all observations.
    """

    def __init__(
        self,
        input_dim=DEFAULT_D_MODEL,
        initial_mean=DEFAULT_INITIAL_MEAN,
        initial_dispersion=DEFAULT_INITIAL_DISPERSION,
        min_dispersion=DEFAULT_MIN_DISPERSION,
    ):
        """Initialize the probabilistic prediction head.

        Args:
            input_dim (int): Dimension of the fused representation.
            initial_mean (float): Initial reference mean before offsets.
            initial_dispersion (float): Initial concentration parameter.
            min_dispersion (float): Strictly positive dispersion floor.

        Raises:
            ValueError: If initialization parameters are invalid.
        """
        super().__init__()

        if (
            not isinstance(input_dim, Integral)
            or isinstance(input_dim, bool)
            or input_dim <= 0
        ):
            raise ValueError(
                "Input dimension must be a positive integer."
            )

        initial_mean = float(initial_mean)
        initial_dispersion = float(initial_dispersion)
        min_dispersion = float(min_dispersion)

        if (
            not math.isfinite(initial_mean)
            or initial_mean <= 0.0
        ):
            raise ValueError(
                "Initial mean must be finite and positive."
            )

        if (
            not math.isfinite(min_dispersion)
            or min_dispersion <= 0.0
        ):
            raise ValueError(
                "Minimum dispersion must be finite and positive."
            )

        if (
            not math.isfinite(initial_dispersion)
            or initial_dispersion <= min_dispersion
        ):
            raise ValueError(
                "Initial dispersion must exceed "
                "the minimum dispersion."
            )

        self.input_dim = int(input_dim)

        self.initial_mean = initial_mean
        self.initial_dispersion = initial_dispersion
        self.min_dispersion = min_dispersion

        self.mean_projection = nn.Linear(
            self.input_dim,
            1,
        )

        self.raw_dispersion = nn.Parameter(
            torch.empty(())
        )

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize mean projection and global dispersion."""
        nn.init.normal_(
            self.mean_projection.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.constant_(
            self.mean_projection.bias,
            math.log(self.initial_mean),
        )

        nn.init.constant_(
            self.raw_dispersion,
            inverse_softplus(
                self.initial_dispersion
                - self.min_dispersion
            ),
        )

    def predict_log_expression(self, representations):
        """Predict latent log expression before applying offsets.

        Args:
            representations (torch.Tensor): Fused representations
                of shape (batch_size, input_dim).

        Returns:
            torch.Tensor: FP32 latent log expression predictions
                of shape (batch_size,).
        """
        if (
            representations.ndim != 2
            or representations.shape[1] != self.input_dim
        ):
            raise ValueError(
                "Invalid fused representation shape."
            )

        if not representations.is_floating_point():
            raise ValueError(
                "Fused representations must be floating-point."
            )

        with torch.autocast(
            device_type=representations.device.type,
            enabled=False,
        ):
            latent_log_expression = F.linear(
                representations.float(),
                self.mean_projection.weight.float(),
                self.mean_projection.bias.float(),
            ).squeeze(-1)

        return latent_log_expression

    def get_dispersion(self):
        """Return the strictly positive FP32 global concentration."""
        with torch.autocast(
            device_type=self.raw_dispersion.device.type,
            enabled=False,
        ):
            dispersion = (
                F.softplus(
                    self.raw_dispersion.float()
                )
                + self.min_dispersion
            )

        return dispersion

    def forward(
        self,
        representations,
        log_length_ratio,
        log_size_factor,
    ):
        """Predict negative binomial parameters in log-mean space.

        Args:
            representations (torch.Tensor): Fused gene-experiment
                representations of shape (batch_size, input_dim).
            log_length_ratio (torch.Tensor): Gene length offsets
                of shape (batch_size,).
            log_size_factor (torch.Tensor): Sequencing depth offsets
                of shape (batch_size,).

        Returns:
            tuple[torch.Tensor, torch.Tensor]: FP32 log means and
                positive concentration parameters, both of shape
                (batch_size,).
        """
        latent_log_expression = (
            self.predict_log_expression(
                representations
            )
        )

        log_mu = add_log_offsets(
            latent_log_expression,
            log_length_ratio,
            log_size_factor,
        )

        sigma = self.get_dispersion().expand_as(
            log_mu
        )

        return log_mu, sigma

    @torch.no_grad()
    def predict_parameters(
        self,
        representations,
        log_length_ratio,
        log_size_factor,
    ):
        """Return negative binomial parameters in prediction space.

        The caller must ensure that exponentiated means are finite
        and representable in FP32 before submitting predictions.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Predicted means and
                concentration parameters of shape (batch_size,).
        """
        log_mu, sigma = self(
            representations,
            log_length_ratio,
            log_size_factor,
        )

        mu = torch.exp(log_mu)

        return mu, sigma