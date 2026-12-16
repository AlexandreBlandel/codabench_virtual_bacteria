"""Save and restore local training state at complete epoch boundaries.

Call save_checkpoint after a completed train_epoch. Use load_checkpoint
to inspect last.pt on CPU and restore_checkpoint to create a new trainer.
The caller supplies the model, batch builder and experiment identity.
Datasets, preprocessing artifacts and independent generators stay external.

Use a trusted directory and one writer per experiment. Each file is
replaced atomically. Only last.pt is used for recovery. The optional
config.json can lag behind after a failed write.

Format v1 requires named optimizer counters and a live module signature.
Earlier development snapshots missing either field cannot be restored.
"""

import copy
import json
import math
import os
import random
import re
import tempfile
import warnings
from dataclasses import asdict, fields, is_dataclass, replace
from pathlib import Path

import numpy as np
import torch

from src.training.trainer import (
    EpochMetrics,
    Trainer,
    TrainingConfig,
    TrainingHistory,
)

CHECKPOINT_FORMAT_VERSION = 1
REQUIRED_CHECKPOINT_KEYS = frozenset(
    {
        "format_version",
        "metadata",
        "model_state",
        "optimizer_state",
        "training_config",
        "training_history",
        "rng_state",
    }
)
_LIMITS = {"max_epochs", "max_steps", "max_seconds"}


def _require(condition, message):
    """Raise ValueError with the supplied diagnostic if the check fails."""
    if not condition:
        raise ValueError(message)


def _check_id(experiment_id):
    """Require a single experiment directory name without path separators."""
    _require(
        isinstance(experiment_id, str)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", experiment_id),
        "Expected a single safe experiment_id, not a path.",
    )


def _plain(value):
    """Normalize configuration values to JSON-compatible primitives."""

    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(
            f"Unsupported configuration type: {type(item).__name__}"
        )

    return json.loads(json.dumps(value, default=convert, allow_nan=False))


def _exact_fields(record, cls):
    """Reject missing or extra fields before constructing a dataclass."""
    _require(
        isinstance(record, dict)
        and set(record) == {f.name for f in fields(cls)},
        f"Invalid {cls.__name__} fields.",
    )
