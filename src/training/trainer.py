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


@dataclass(frozen=True)
class EpochMetrics:
    """Statistics from the updates completed during one epoch.

    Attributes:
        epoch (int): Zero-based index. Log messages use one-based indices.
        complete (bool): Whether the expected target count was reached.
        n_targets (int): Number of processed target observations.
        n_batches (int): Number of optimizer updates.
        n_contexts (int): Sum of batch context counts.
        n_fingerprint_observations (int): Total context observations used.
        mean_batch_size (float): Targets per update.
        genomic_reuse_factor (float): Target and context accesses divided
            by the sum of batch-local unique representation counts.
        training_nll (float): Mean uncapped loss per target before updates.
        capped_nll (float): Mean capped loss per target during training.
        dispersion (float): Target-weighted mean concentration.
        learning_rate (float): First optimizer group's rate at epoch end.
        mean_gradient_norm (float): Mean pre-clipping norm per update.
        max_gradient_norm (float): Largest pre-clipping norm.
        clipped_fraction (float): Fraction of norms above the limit.
        elapsed_seconds (float): Wall time including batch preparation.
        targets_per_second (float): Processed targets per elapsed second.
        steps_per_second (float): Optimizer updates per elapsed second.
        peak_gpu_memory_bytes (int or None): Peak PyTorch allocation on
            the device during this epoch, including existing allocations.
            CPU runs report None.
    """

    epoch: int
    complete: bool
    n_targets: int
    n_batches: int
    n_contexts: int
    n_fingerprint_observations: int
    mean_batch_size: float
    genomic_reuse_factor: float
    training_nll: float
    capped_nll: float
    dispersion: float
    learning_rate: float
    mean_gradient_norm: float
    max_gradient_norm: float
    clipped_fraction: float
    elapsed_seconds: float
    targets_per_second: float
    steps_per_second: float
    peak_gpu_memory_bytes: int | None


@dataclass
class TrainingHistory:
    """Mutable record of one run, including any partial final epoch.

    Attributes:
        epochs (list[EpochMetrics]): Finalized records in execution order.
        total_steps (int): Successful updates, including unrecorded ones.
        elapsed_seconds (float): Cumulative time spent running epochs.
        stop_reason (str or None): Active runs use None. Normal stops use
            max_epochs, max_steps or max_seconds. Abnormal stops use
            error or interrupted and prevent implicit continuation.
        error_message (str or None): Exception type and message on failure.
    """

    epochs: list[EpochMetrics] = field(default_factory=list)
    total_steps: int = 0
    elapsed_seconds: float = 0.0
    stop_reason: str | None = None
    error_message: str | None = None

    @property
    def n_epochs(self):
        """Return the number of recorded epochs, including partial ones."""
        return len(self.epochs)

    @property
    def n_complete_epochs(self):
        """Return the number of fully completed epochs."""
        return sum(epoch.complete for epoch in self.epochs)

    @property
    def recorded_steps(self):
        """Return the updates represented by finalized epoch metrics."""
        return sum(epoch.n_batches for epoch in self.epochs)

    @property
    def unrecorded_steps(self):
        """Return successful updates without finalized epoch metrics."""
        return self.total_steps - self.recorded_steps

    @property
    def terminated_abnormally(self):
        """Return whether an exception or manual interruption ended the run."""
        return self.stop_reason in ("error", "interrupted")

    @property
    def finished(self):
        """Return whether execution has terminated."""
        return self.stop_reason is not None

    def mark_failure(self, error):
        """Record an abnormal termination without retaining its traceback."""
        self.stop_reason = (
            "interrupted" if isinstance(error, KeyboardInterrupt) else "error"
        )
        self.error_message = f"{type(error).__name__}: {error}"


class Trainer:
    """Run one optimization session on variable-size batches.

    Args:
        model (GeneExpressionModel): Moved in place to the selected device
            with FP32 parameters. Use a copy to preserve a reference model.
        batch_builder (TrainingBatchBuilder): Its length counts targets.
            iter_epoch must yield each observation exactly once as a target.
        config (TrainingConfig or None): Defaults to TrainingConfig().
        device (str or torch.device): CPU or CUDA training device.

    Raises:
        TypeError: If config is not a TrainingConfig.
        ValueError: For invalid inputs or conflicting optimizer policies.
        RuntimeError: When the requested hardware support is unavailable.
    """

    def __init__(self, model, batch_builder, config=None, device="cpu"):
        """Validate the device and initialize the optimizer and history."""
        self.config = TrainingConfig() if config is None else config
        if not isinstance(self.config, TrainingConfig):
            raise TypeError("config must be a TrainingConfig.")
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Expected a CPU or CUDA device.")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")
        self.use_amp = self.config.precision == "bf16"
        if self.use_amp:
            if self.device.type != "cuda":
                raise ValueError("BF16 training requires CUDA.")
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported(including_emulation=False):
                    raise RuntimeError(
                        "Native BF16 is unavailable on this GPU."
                    )

        self.batch_builder = batch_builder
        if len(batch_builder) == 0:
            raise ValueError("Training requires at least one target.")
        self.model = model.to(device=self.device, dtype=torch.float32)
        self.optimizer = self._build_optimizer()
        self.history = TrainingHistory()

    def _build_optimizer(self):
        """Assign each trainable parameter to exactly one AdamW group.

        Shared parameters are registered once in first-encounter order.
        Reject conflicting decay policies instead of relying on module order.
        """
        decay, exempt = [], []
        assignments = {}

        for path, module in self.model.named_modules():
            for name, parameter in module.named_parameters(
                recurse=False, remove_duplicate=False
            ):
                if not parameter.requires_grad:
                    continue

                regularize = (
                    isinstance(module, (nn.Linear, nn.MultiheadAttention))
                    and parameter.ndim >= 2
                    and "weight" in name
                )
                key = id(parameter)
                full_name = f"{path}.{name}" if path else name
                if key in assignments:
                    previous_policy, previous_name = assignments[key]
                    if previous_policy != regularize:
                        raise ValueError(
                            "Conflicting weight decay policies for shared "
                            f"parameter {previous_name!r} and {full_name!r}."
                        )
                    continue

                assignments[key] = (regularize, full_name)
                (decay if regularize else exempt).append(parameter)

        expected = {id(p) for p in self.model.parameters() if p.requires_grad}
        if not expected:
            raise ValueError("Model has no trainable parameters.")

        grouped = {id(p) for group in (decay, exempt) for p in group}
        if grouped != expected or len(decay) + len(exempt) != len(expected):
            raise RuntimeError(
                "AdamW groups must cover every trainable parameter exactly once."
            )

        return torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": self.config.weight_decay},
                {"params": exempt, "weight_decay": 0.0},
            ],
            lr=self.config.learning_rate,
            betas=(float(self.config.beta1), float(self.config.beta2)),
            eps=float(self.config.eps),
        )

    def _step_context(self, batch):
        """Describe the attempted update using one-based display numbers."""
        history = self.history
        return (
            f"epoch={history.n_epochs + 1}, batch={history.unrecorded_steps + 1}, "
            f"step={history.total_steps + 1}, targets={batch.n_targets}, "
            f"precision={self.config.precision}, device={self.device}"
        )

    def _train_step(self, batch):
        """Perform one update and increment the global step on success.

        Args:
            batch (TrainingBatch): Nonempty batch transferred to the device.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Detached vector of mean loss,
                capped loss and dispersion, and the pre-clipping gradient norm.

        Raises:
            ValueError: If the batch is empty.
            FloatingPointError: For invalid predictions or loss statistics.
            RuntimeError: If gradient computation or clipping fails.
        """
        if batch.n_targets == 0 or batch.n_genomic == 0:
            raise ValueError(
                f"Empty training batch ({self._step_context(batch)})."
            )
        batch = batch.to(self.device, non_blocking=True)
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.use_amp,
        ):
            log_mu, sigma = self.model(**batch.model_inputs)

        loss = negative_binomial_loss(log_mu, sigma, batch.readcounts)
        capped = capped_negative_binomial_nll(log_mu, sigma, batch.readcounts)
        stats = torch.stack((loss.detach(), capped, sigma.detach().mean()))
        # Use a single host decision for all forward checks. Transfer
        # individual flags only on failure, never raw training observations.
        checks = {
            "non-finite log_mu": log_mu.detach().isfinite().all(),
            "non-finite sigma": sigma.detach().isfinite().all(),
            "non-positive sigma": ~(sigma.detach() <= 0).any(),
            "non-finite training NLL": stats[0].isfinite(),
            "non-finite capped NLL": stats[1].isfinite(),
            "non-finite mean dispersion": stats[2].isfinite(),
        }
        flags = torch.stack(tuple(checks.values()))
        if not flags.all():
            failures = [
                name
                for name, valid in zip(checks, flags.tolist())
                if not valid
            ]
            raise FloatingPointError(
                f"{', '.join(failures)} ({self._step_context(batch)})."
            )

        try:
            loss.backward()
            norm = nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm,
                error_if_nonfinite=True,
            )
        except RuntimeError as error:
            raise RuntimeError(
                f"Gradient computation failed ({self._step_context(batch)}): {error}"
            ) from error
        self.optimizer.step()
        self.history.total_steps += 1
        return stats, norm.detach()

    def _limit(self, elapsed):
        """Return the first active stop reason or None.

        The elapsed argument includes previous epochs and the current epoch
        in seconds. Ties are resolved in step, time, then epoch order.
        """
        cfg = self.config
        if (
            cfg.max_steps is not None
            and self.history.total_steps >= cfg.max_steps
        ):
            return "max_steps"
        if cfg.max_seconds is not None and elapsed >= cfg.max_seconds:
            return "max_seconds"
        if len(self.history.epochs) >= cfg.max_epochs:
            return "max_epochs"
        return None

    @staticmethod
    def _check_target_rows(batch, seen):
        """Validate local observation indices and mark them as visited.

        Args:
            batch (TrainingBatch): Batch with a plan of target row indices.
            seen (numpy.ndarray): Boolean mask updated in place. The mask
                uses one byte per expected observation for this epoch.

        Raises:
            ValueError: For inconsistent counts, invalid or repeated indices.
        """
        rows = np.concatenate(
            [context.target_rows for context in batch.plan.contexts]
        )
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or rows.size != batch.n_targets
            or (rows < 0).any()
            or (rows >= seen.size).any()
        ):
            raise ValueError("Invalid target rows or inconsistent batch size.")
        if np.unique(rows).size != rows.size or seen[rows].any():
            raise ValueError("Repeated target row within the current epoch.")
        seen[rows] = True
