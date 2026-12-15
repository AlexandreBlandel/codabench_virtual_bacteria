"""Train the multimodal model on variable-size batches with bounded runtime."""

import logging
import math
from dataclasses import dataclass, field
from numbers import Integral, Real
from time import perf_counter

import numpy as np
import torch
from torch import nn

from src.training.losses import (
    capped_negative_binomial_nll,
    negative_binomial_loss,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingConfig:
    """Immutable settings shared by all epochs in a run.

    Args:
        max_epochs (int): Maximum number of recorded epochs.
        max_steps (int or None): Global optimizer update limit.
        max_seconds (float or None): Soft limit in seconds, checked
            between batches. An in-flight step can exceed this budget.
        learning_rate (float): Positive AdamW learning rate.
        weight_decay (float): Nonnegative decay for projection weights.
        max_grad_norm (float): Positive global gradient norm limit.
        precision (str): 'fp32' or CUDA 'bf16' autocast.
        seed (int): PyTorch seed set at the start of the first epoch.
            Model initialization and batch planning use separate seeds.
        log_interval (int): Steps between INFO messages. Zero disables them.
        beta1 (float): AdamW first moment coefficient in [0, 1).
        beta2 (float): AdamW second moment coefficient in [0, 1).
        eps (float): Positive AdamW denominator constant.

    Raises:
        ValueError: If a setting is invalid.
    """

    max_epochs: int = 5
    max_steps: int | None = None
    max_seconds: float | None = None
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    max_grad_norm: float = 1.0
    precision: str = "fp32"
    seed: int = 42
    log_interval: int = 50

    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8

    def __post_init__(self):
        """Validate limits, optimizer settings and precision."""
        for name in ("max_epochs", "max_steps", "seed", "log_interval"):
            value = getattr(self, name)
            if name == "max_steps" and value is None:
                continue
            minimum = 0 if name in ("seed", "log_interval") else 1
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if self.seed >= 2**64:
            raise ValueError("seed must fit in an unsigned 64-bit integer.")
        for name in (
            "learning_rate",
            "weight_decay",
            "max_grad_norm",
            "max_seconds",
            "eps",
        ):
            value = getattr(self, name)
            if name == "max_seconds" and value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value < 0
                or (value == 0 and name != "weight_decay")
            ):
                raise ValueError(f"Invalid {name}: {value!r}.")
        for name in ("beta1", "beta2"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or not 0 <= value < 1
            ):
                raise ValueError(f"{name} must belong to [0, 1).")

        if not isinstance(self.precision, str) or self.precision not in (
            "fp32",
            "bf16",
        ):
            raise ValueError("precision must be fp32 or bf16.")
