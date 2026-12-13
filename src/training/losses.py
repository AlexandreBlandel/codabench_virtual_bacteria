"""Negative binomial objectives for probabilistic gene expression.

The loss operates directly on predicted log means and positive
concentration parameters.

Uncapped likelihood is used for training by default, while capped
per-observation likelihood supports competition-oriented evaluation.
"""

import math

import torch
from torch.nn import functional as F


DEFAULT_NLL_CAP = 100.0
SCORING_EPS = 1e-8

VALID_REDUCTIONS = (
    "none",
    "mean",
    "sum",
)


def negative_binomial_nll(
    log_mu,
    sigma,
    readcounts,
    gamma_dtype=torch.float64,
):
    """Compute individual negative binomial negative log-likelihoods.

    The distribution is parameterized by its mean mu and concentration
    sigma, with variance mu + mu**2 / sigma.

    Log-space computations avoid explicitly exponentiating the
    predicted mean. Gamma terms are evaluated in higher precision
    by default to reduce cancellation errors for large read counts.

    Args:
        log_mu (torch.Tensor): Finite predicted log means of shape
            (n_observations,).
        sigma (torch.Tensor): Finite strictly positive concentration
            parameters of shape (n_observations,).
        readcounts (torch.Tensor): Finite non-negative integer-valued
            observed counts of shape (n_observations,).
        gamma_dtype (torch.dtype): Precision used to evaluate
            the log-gamma terms.

    Returns:
        torch.Tensor: Individual FP32 negative log-likelihoods
            of shape (n_observations,).

    Raises:
        ValueError: If input shapes, dtypes or devices are invalid.
    """
    if log_mu.ndim != 1:
        raise ValueError(
            "Predicted log means must be one-dimensional."
        )

    if (
        sigma.shape != log_mu.shape
        or readcounts.shape != log_mu.shape
    ):
        raise ValueError(
            "Log means, dispersion parameters and read counts "
            "must have identical shapes."
        )

    if (
        not log_mu.is_floating_point()
        or not sigma.is_floating_point()
        or readcounts.dtype == torch.bool
        or readcounts.is_complex()
    ):
        raise ValueError(
            "Invalid negative binomial input dtype."
        )

    if not (
        log_mu.device
        == sigma.device
        == readcounts.device
    ):
        raise ValueError(
            "Negative binomial inputs must share "
            "the same device."
        )

    if gamma_dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise ValueError(
            "Gamma computations must use FP32 or FP64."
        )

    with torch.autocast(
        device_type=log_mu.device.type,
        enabled=False,
    ):
        log_mu_fp32 = log_mu.float()
        sigma_fp32 = sigma.float()
        counts_fp32 = readcounts.float()

        logits = (
            log_mu_fp32
            - sigma_fp32.log()
        )

        # Evaluate the combinatorial term in higher precision
        # to limit cancellation for large observed counts.
        gamma_counts = readcounts.to(
            dtype=gamma_dtype
        )

        gamma_sigma = sigma.to(
            dtype=gamma_dtype
        )

        log_coefficient = (
            (
                torch.lgamma(
                    gamma_counts + gamma_sigma
                )
                - torch.lgamma(
                    gamma_counts + 1.0
                )
            )
            - torch.lgamma(gamma_sigma)
        ).float()

        # Stable negative log-probability terms.
        concentration_term = (
            sigma_fp32 * F.softplus(logits)
        )

        count_term = (
            counts_fp32 * F.softplus(-logits)
        )

        nll = (
            concentration_term
            + count_term
            - log_coefficient
        )

    return nll
