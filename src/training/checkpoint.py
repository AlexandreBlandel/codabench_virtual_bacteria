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


def serialize_training_history(history):
    """Convert a completed history to independent JSON-compatible values.

    Args:
        history (TrainingHistory): History at a complete epoch boundary.

    Returns:
        dict: Stored fields and an ordered list of epoch records.

    Raises:
        ValueError: If the history is empty, partial, failed or inconsistent.
    """
    record = _plain(asdict(history))
    deserialize_training_history(record)
    return record


def _finite_number(value):
    """Accept finite JSON numbers, excluding booleans and oversized integers."""
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _validate_epoch_metrics(row, index):
    """Check the counts, domains and derived quantities recorded by Trainer."""
    _exact_fields(row, EpochMetrics)
    epoch = EpochMetrics(**row)
    prefix = f"Epoch {index}: "
    _require(epoch.complete is True, prefix + "expected a complete epoch.")

    for name, value in row.items():
        if name == "complete" or (
            name == "peak_gpu_memory_bytes" and value is None
        ):
            continue
        _require(
            _finite_number(value), prefix + f"invalid numeric field {name}."
        )
        if name.startswith("n_") or name in ("epoch", "peak_gpu_memory_bytes"):
            _require(
                type(value) is int and value >= 0,
                prefix + f"{name} must be a nonnegative integer.",
            )

    _require(epoch.epoch == index, prefix + "nonconsecutive epoch index.")
    _require(
        0 < epoch.n_batches <= epoch.n_contexts <= epoch.n_targets,
        prefix + "expected 0 < n_batches <= n_contexts <= n_targets.",
    )
    for name in (
        "learning_rate",
        "dispersion",
        "elapsed_seconds",
        "mean_batch_size",
        "targets_per_second",
        "steps_per_second",
    ):
        _require(row[name] > 0, prefix + f"{name} must be positive.")

    _require(
        0 <= epoch.mean_gradient_norm <= epoch.max_gradient_norm,
        prefix + "inconsistent gradient norms.",
    )
    _require(
        0 <= epoch.clipped_fraction <= 1,
        prefix + "clipped_fraction must be between zero and one.",
    )
    clipped = epoch.clipped_fraction * epoch.n_batches
    _require(
        math.isclose(clipped, round(clipped), rel_tol=0, abs_tol=1e-8),
        prefix + "clipped_fraction implies a fractional update count.",
    )

    accesses = epoch.n_targets + epoch.n_fingerprint_observations
    _require(
        1 <= epoch.genomic_reuse_factor <= accesses / epoch.n_batches,
        prefix + "genomic_reuse_factor outside feasible bounds.",
    )

    # Trainer computes these ratios in double precision before serialization.
    expected = {
        "mean_batch_size": epoch.n_targets / epoch.n_batches,
        "targets_per_second": epoch.n_targets / epoch.elapsed_seconds,
        "steps_per_second": epoch.n_batches / epoch.elapsed_seconds,
    }
    for name, ratio in expected.items():
        _require(
            math.isclose(row[name], ratio, rel_tol=1e-9),
            prefix + f"inconsistent {name}.",
        )
    return epoch


def deserialize_training_history(record):
    """Rebuild and validate the recorded epochs and global counters.

    Args:
        record (dict): Primitive fields produced by serialize_training_history.

    Returns:
        TrainingHistory: A new history with immutable EpochMetrics entries.

    Raises:
        ValueError: If counts, rates or completion flags are inconsistent.

    Elapsed time is cumulative in seconds. An attempt that timed out before
    the first update can add time without producing an epoch record.
    """
    _exact_fields(record, TrainingHistory)
    _require(
        isinstance(record["epochs"], list) and record["epochs"],
        "A checkpoint requires at least one completed epoch.",
    )
    epochs = [
        _validate_epoch_metrics(row, index)
        for index, row in enumerate(record["epochs"])
    ]
    history = TrainingHistory(**{**record, "epochs": epochs})
    _require(
        history.error_message is None
        and history.stop_reason in (*_LIMITS, None),
        "Cannot resume an abnormal termination.",
    )
    _require(
        type(history.total_steps) is int and history.unrecorded_steps == 0,
        "History has inconsistent update counts.",
    )
    # A time limit can expire before the next epoch produces its first
    # update. Such an attempt contributes elapsed time but no epoch record.
    recorded = math.fsum(e.elapsed_seconds for e in epochs)
    _require(
        _finite_number(history.elapsed_seconds)
        and history.elapsed_seconds > 0
        and (
            history.elapsed_seconds >= recorded
            or math.isclose(history.elapsed_seconds, recorded, rel_tol=1e-9)
        ),
        "Invalid elapsed time.",
    )
    return history


def capture_rng_state():
    """Capture the process-wide random number generators.

    Returns:
        dict: Python and NumPy global states, the PyTorch CPU state and
            one state per visible CUDA device in device-index order.
            The CUDA list is empty when CUDA is unavailable.

    Independent generator objects are outside this snapshot.
    """
    kind, keys, position, cached, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (
            kind,
            keys.tolist(),
            int(position),
            int(cached),
            float(gaussian),
        ),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else [],
    }


def _numpy_state(state):
    """Validate and rebuild the NumPy MT19937 tuple from primitive values."""
    kind, keys, position, cached, gaussian = state
    _require(
        kind == "MT19937"
        and isinstance(keys, list)
        and len(keys) == 624
        and all(type(k) is int and 0 <= k < 2**32 for k in keys)
        and type(position) is int
        and 0 <= position <= 624
        and type(cached) is int
        and cached in (0, 1)
        and _finite_number(gaussian),
        "Invalid NumPy generator state.",
    )
    return kind, np.asarray(keys, dtype=np.uint32), position, cached, gaussian


def _validate_rng(state):
    """Check generator payloads without changing process-wide randomness."""
    _require(
        isinstance(state, dict)
        and set(state) == {"python", "numpy", "torch", "cuda"},
        "Invalid RNG fields.",
    )
    random.Random().setstate(state["python"])
    np.random.RandomState(0).set_state(_numpy_state(state["numpy"]))
    torch.Generator(device="cpu").set_state(state["torch"])
    _require(
        isinstance(state["cuda"], list)
        and all(
            isinstance(item, torch.Tensor)
            and item.dtype == torch.uint8
            and item.ndim == 1
            and item.device.type == "cpu"
            and item.is_contiguous()
            and item.numel() > 0
            for item in state["cuda"]
        ),
        "Invalid CUDA generator states.",
    )


def _set_rng(state):
    """Apply prevalidated states to all four global generator families."""
    random.setstate(state["python"])
    np.random.set_state(_numpy_state(state["numpy"]))
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def restore_rng_state(state):
    """Replace global generator states after checking backend compatibility.

    Args:
        state (dict): Output of capture_rng_state from a compatible host.

    Raises:
        ValueError: If the CUDA device count or saved state is incompatible.
        RuntimeError: If a generator backend rejects its state.

    CUDA states are probed on temporary generators first. If application
    fails, the function attempts to restore the previous global states.
    """
    _validate_rng(state)
    previous = capture_rng_state()
    _require(
        len(previous["cuda"]) == len(state["cuda"]),
        "CUDA device count differs. Use restore_rng=False for a non-exact restore.",
    )
    # Probe every backend before touching any process-global generator.
    # CPU-only checkpoint inspection does not require the original hardware.
    for index, saved in enumerate(state["cuda"]):
        try:
            probe = torch.Generator(device=f"cuda:{index}")
            probe.set_state(saved)
            _require(
                torch.equal(probe.get_state(), saved),
                f"CUDA RNG state does not round-trip on cuda:{index}.",
            )
        except (RuntimeError, TypeError) as exc:
            raise ValueError(
                f"Invalid CUDA RNG state for cuda:{index}."
            ) from exc
    try:
        _set_rng(state)
    except (Exception, KeyboardInterrupt):
        _set_rng(previous)
        raise


def _group_names(trainer):
    """Map optimizer groups to parameter names in serialization order."""
    names = {id(p): name for name, p in trainer.model.named_parameters()}
    return [
        [names[id(p)] for p in group["params"]]
        for group in trainer.optimizer.param_groups
    ]


def _adam_step(entry, name, total_steps):
    """Read the scalar counter for a parameter that received a gradient."""
    _require(isinstance(entry, dict), f"Invalid AdamW state for {name}.")
    counter = entry.get("step")
    _require(
        isinstance(counter, torch.Tensor)
        and counter.ndim == 0
        and counter.is_floating_point(),
        f"Expected a scalar AdamW step tensor for {name}.",
    )
    step = counter.item()
    _require(
        0 < step <= total_steps and step.is_integer(),
        f"Invalid AdamW step for {name}.",
    )
    return int(step)


def _optimizer_steps(trainer):
    """Record live state by name independently of serialized AdamW indices.

    None means AdamW has not initialized this parameter yet. Reading the
    optimizer with get() avoids creating entries for unused parameters.
    """
    steps = {}
    for name, parameter in trainer.model.named_parameters():
        if not parameter.requires_grad:
            continue
        entry = trainer.optimizer.state.get(parameter)
        steps[name] = (
            None
            if entry is None
            else _adam_step(entry, name, trainer.history.total_steps)
        )
    return steps


def _batch_config(builder):
    """Normalize the builder configuration, when present, for comparison."""
    config = getattr(builder, "config", None)
    return _plain(asdict(config) if is_dataclass(config) else config)


def _class_name(model):
    """Return the qualified class path used in compatibility checks."""
    cls = type(model)
    return f"{cls.__module__}.{cls.__qualname__}"


# Behavioral settings that are not reliably represented by tensor shapes.
# Only inspect declared attributes, never counters or the train/eval flag.
_MODULE_SETTINGS = (
    "p",
    "dropout",
    "categorical_dropout",
    "num_heads",
    "n_heads",
    "norm_first",
    "batch_first",
    "eps",
    "min_dispersion",
    "category_sizes",
    "activation_relu_or_gelu",
    "approximate",
    "negative_slope",
    "padding_idx",
    "scale_grad_by_freq",
    "max_norm",
    "norm_type",
)


def _model_signature(model):
    """Describe the live module tree independently of caller metadata.

    Custom behavior outside the listed settings must still be covered by
    model_config or the caller's fingerprint.
    """
    signature = {}
    for path, module in model.named_modules():
        settings = {}
        for name in _MODULE_SETTINGS:
            value = vars(module).get(name)
            if value is not None and not callable(value):
                settings[name] = _plain(value)
        signature[path] = {"class": _class_name(module), "settings": settings}
    return signature


def _check_signature(saved, current):
    """Identify the first changed module or behavioral setting."""
    _require(
        saved.keys() == current.keys(), "Incompatible model module paths."
    )
    for path, module in current.items():
        label = path or "<root>"
        _require(
            saved[path]["class"] == module["class"],
            f"Incompatible module class at {label}.",
        )
        before, after = saved[path]["settings"], module["settings"]
        for key in sorted(before.keys() | after.keys()):
            _require(
                key in before and key in after and before[key] == after[key],
                f"Incompatible module setting: {label}.{key}.",
            )


def _cpu_copy(value):
    """Detach the snapshot from live weights, moments and mutable containers."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: _cpu_copy(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_cpu_copy(item) for item in value)
    return value.item() if isinstance(value, np.generic) else value


def build_checkpoint(trainer, *, experiment_id, fingerprint, model_config):
    """Capture a validated CPU snapshot without writing files.

    Args:
        trainer (Trainer): Session with at least one complete epoch.
        experiment_id (str): Stable identifier for this training experiment.
        fingerprint (str): Caller-provided identity of the ordered inputs,
            preprocessing and other dependencies external to the model.
        model_config (dict): JSON-compatible constructor settings. Include
            custom behavior that the live module signature cannot describe.

    Returns:
        dict: Versioned metadata, configurations, model tensors, AdamW
            state, history and global random generator states.

    Raises:
        ValueError: If the experiment identity or saved state is invalid.
        TypeError: If configuration values cannot be serialized.
    """
    _check_id(experiment_id)
    history = serialize_training_history(trainer.history)
    _require(
        trainer._limit(trainer.history.elapsed_seconds)
        == trainer.history.stop_reason,
        "Inconsistent saved stop reason.",
    )
    metadata = {
        "experiment_id": experiment_id,
        "fingerprint": fingerprint,
        "model_class": _class_name(trainer.model),
        "model_signature": _model_signature(trainer.model),
        "model_config": _plain(model_config),
        "batch_config": _batch_config(trainer.batch_builder),
        "n_targets": len(trainer.batch_builder),
        "parameter_groups": _group_names(trainer),
        "optimizer_steps": _optimizer_steps(trainer),
        "torch_version": str(torch.__version__),
        "device": str(next(trainer.model.parameters()).device),
    }
    snapshot = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "metadata": metadata,
        "training_config": _plain(asdict(trainer.config)),
        "training_history": history,
        "model_state": _cpu_copy(trainer.model.state_dict()),
        "optimizer_state": _cpu_copy(trainer.optimizer.state_dict()),
        "rng_state": capture_rng_state(),
    }
    validate_checkpoint(snapshot)
    return snapshot


# Trainer does not expose backend overrides. Preserve automatic selection
# on the destination device instead of forcing a saved execution backend.
_ADAMW_OPTIONS = {
    "maximize": False,
    "amsgrad": False,
    "differentiable": False,
    "decoupled_weight_decay": True,
    "capturable": False,
    "foreach": None,
    "fused": None,
}


def _check_adamw_options(group, group_index):
    """Enforce the Trainer policy before AdamW can replace group settings."""
    for name, expected in _ADAMW_OPTIONS.items():
        # Missing keys differ from explicit None. Reject 0/1 as booleans.
        _require(
            name in group and group[name] is expected,
            f"AdamW group {group_index}: expected {name}={expected!r}.",
        )


def _check_optimizer(snapshot, config, history):
    """Match serialized AdamW indices and moments to ordered parameter names."""
    state = snapshot["optimizer_state"]
    weights = snapshot["model_state"]
    names = snapshot["metadata"]["parameter_groups"]
    groups = state["param_groups"]
    _require(len(groups) == len(names) == 2, "Invalid AdamW groups.")
    by_id = {}
    for group_index, (group, labels, decay) in enumerate(
        zip(groups, names, (config.weight_decay, 0.0))
    ):
        _check_adamw_options(group, group_index)
        _require(
            isinstance(group["betas"], (list, tuple))
            and len(group["betas"]) == 2
            and all(
                _finite_number(value)
                for value in (
                    group["lr"],
                    group["weight_decay"],
                    group["eps"],
                    *group["betas"],
                )
            ),
            f"Invalid numeric settings for AdamW group {group_index}.",
        )
        _require(
            len(labels) == len(group["params"])
            and group["lr"] == config.learning_rate
            and group["weight_decay"] == decay
            and tuple(group["betas"]) == (config.beta1, config.beta2)
            and group["eps"] == config.eps,
            "Inconsistent AdamW settings.",
        )
        for index, name in zip(group["params"], labels):
            _require(
                type(index) is int and index == len(by_id) and name in weights,
                "Invalid parameter mapping.",
            )
            by_id[index] = name
    _require(
        len(by_id) == len(set(by_id.values())) and by_id,
        "Duplicate or missing parameters.",
    )
    # Verify both directions: reject dropped moments and unexpected states.
    steps = snapshot["metadata"].get("optimizer_steps")
    _require(
        isinstance(steps, dict) and set(steps) == set(by_id.values()),
        "Missing or incompatible optimizer_steps metadata.",
    )
    entries = state["state"]
    _require(isinstance(entries, dict) and entries, "Missing AdamW state.")
    _require(
        all(type(i) is int and i in by_id for i in entries),
        "Unknown AdamW parameter.",
    )
    for index, name in by_id.items():
        expected = steps[name]
        if expected is None:
            _require(
                index not in entries, f"Unexpected AdamW state for {name}."
            )
            continue
        _require(index in entries, f"Missing AdamW state for {name}.")
        entry = entries[index]
        _require(
            isinstance(entry, dict) and "max_exp_avg_sq" not in entry,
            f"Unexpected AMSGrad state for {name}.",
        )
        step = _adam_step(entry, name, history.total_steps)
        _require(
            type(expected) is int and step == expected,
            f"Inconsistent AdamW step for {name}.",
        )
        weight = weights[name]
        for key in ("exp_avg", "exp_avg_sq"):
            moment = entry.get(key)
            _require(
                isinstance(moment, torch.Tensor)
                and moment.shape == weight.shape
                and moment.dtype == weight.dtype
                and torch.isfinite(moment).all(),
                f"Invalid {key} for {name}.",
            )
        _require((entry["exp_avg_sq"] >= 0).all(), "Negative second moment.")


def _check_saved_limits(config, history):
    """Check original limits before considering any continuation overrides.

    Match Trainer._limit precedence at epoch boundaries. The time budget
    is soft because an in-flight batch may finish after the deadline.
    """
    _require(
        history.n_epochs <= config.max_epochs,
        "History exceeds saved max_epochs.",
    )
    _require(
        config.max_steps is None or history.total_steps <= config.max_steps,
        "History exceeds saved max_steps.",
    )

    expected = None
    if (
        config.max_steps is not None
        and history.total_steps == config.max_steps
    ):
        expected = "max_steps"
    elif (
        config.max_seconds is not None
        and history.elapsed_seconds >= config.max_seconds
    ):
        expected = "max_seconds"
    elif history.n_epochs == config.max_epochs:
        expected = "max_epochs"

    _require(
        history.stop_reason == expected,
        f"Inconsistent saved stop reason: expected {expected!r}, "
        f"got {history.stop_reason!r}.",
    )


def validate_checkpoint(snapshot):
    """Check a snapshot without constructing a destination trainer.

    Args:
        snapshot (dict): CPU checkpoint payload to validate in place.

    Raises:
        ValueError: If the format, history, tensor contents, optimizer
            mapping or random generator payload fails validation.

    Compatibility with the caller's model, data and CUDA generators is
    checked separately during restoration.
    """
    _require(
        isinstance(snapshot, dict)
        and set(snapshot) == REQUIRED_CHECKPOINT_KEYS,
        "Unexpected checkpoint fields.",
    )
    _require(
        type(snapshot["format_version"]) is int
        and snapshot["format_version"] == CHECKPOINT_FORMAT_VERSION,
        "Unsupported checkpoint format version.",
    )
    try:
        meta = snapshot["metadata"]
        _check_id(meta["experiment_id"])
        _require(
            isinstance(meta["fingerprint"], str)
            and meta["fingerprint"].strip()
            and isinstance(meta["model_config"], dict)
            and {"model_class", "device", "torch_version", "batch_config"}
            <= meta.keys(),
            "Missing experiment metadata.",
        )
        signature = meta.get("model_signature")
        _require(
            isinstance(signature, dict)
            and "" in signature
            and all(
                isinstance(path, str)
                and isinstance(item, dict)
                and isinstance(item.get("class"), str)
                and isinstance(item.get("settings"), dict)
                for path, item in signature.items()
            )
            and signature[""]["class"] == meta["model_class"],
            "Missing or invalid model_signature. Recreate the checkpoint.",
        )
        _require(
            isinstance(meta["torch_version"], str)
            and meta["torch_version"].strip(),
            "Invalid torch_version.",
        )
        _exact_fields(snapshot["training_config"], TrainingConfig)
        config = TrainingConfig(**snapshot["training_config"])
        history = deserialize_training_history(snapshot["training_history"])
        _require(
            all(e.n_targets == meta["n_targets"] for e in history.epochs),
            "Epoch size does not match the checkpoint.",
        )
        _check_saved_limits(config, history)
        weights = snapshot["model_state"]
        _require(
            isinstance(weights, dict)
            and weights
            and all(
                isinstance(t, torch.Tensor) and torch.isfinite(t).all()
                for t in weights.values()
            ),
            "Invalid model state.",
        )
        _check_optimizer(snapshot, config, history)
        _validate_rng(snapshot["rng_state"])
    except (
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        RuntimeError,
        OverflowError,
    ) as exc:
        raise ValueError(f"Malformed checkpoint: {exc}") from exc


def atomic_save(path, write):
    """Replace a file only after flushing a temporary file beside it.

    Args:
        path (str or Path): Destination, including its file name.
        write (callable): Receives a writable binary stream and must
            finish writing before returning.

    Raises:
        OSError: If writing, synchronizing or replacing the file fails.

    Callback exceptions propagate. The temporary file is removed on
    failure. Callers must coordinate concurrent writers themselves.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _same_state(left, right):
    """Compare nested CPU snapshots without ambiguous tensor truth values."""
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same_state(left[key], right[key]) for key in left
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(
            _same_state(a, b) for a, b in zip(left, right)
        )
    return left == right


def _check_destination(path, snapshot, trainer, overwrite):
    """Check both destinations before writing either file.

    A valid last.pt is authoritative even when the JSON sidecar is stale.
    One writer per experiment is required throughout validation and save.
    """
    sidecar = path.with_name("config.json")
    for target in (path, sidecar):
        _require(
            not target.is_symlink()
            and (not target.exists() or target.is_file()),
            f"Unsafe checkpoint destination: {target}.",
        )
    if overwrite:
        return
    if not path.exists():
        if sidecar.exists():
            raise FileExistsError(f"Found {sidecar} without last.pt.")
        return

    try:
        previous = load_checkpoint(path)
    except Exception as exc:
        raise FileExistsError(
            f"Cannot validate {path}. Existing checkpoint preserved."
        ) from exc

    meta = snapshot["metadata"]
    validate_compatibility(
        previous,
        trainer,
        experiment_id=meta["experiment_id"],
        fingerprint=meta["fingerprint"],
        model_config=meta["model_config"],
    )
    for key, value in previous["training_config"].items():
        if key not in _LIMITS:
            _require(
                value == snapshot["training_config"][key],
                f"Incompatible training setting: {key}.",
            )

    old = previous["training_history"]
    new = snapshot["training_history"]
    count = len(old["epochs"])
    _require(
        len(new["epochs"]) >= count
        and new["total_steps"] >= old["total_steps"]
        and new["elapsed_seconds"] >= old["elapsed_seconds"],
        "Refusing to overwrite a more advanced checkpoint.",
    )
    _require(
        new["epochs"][:count] == old["epochs"],
        "Checkpoint history diverges from the saved experiment.",
    )
    if len(new["epochs"]) == count:
        for key in ("model_state", "optimizer_state", "rng_state"):
            _require(
                _same_state(previous[key], snapshot[key]),
                f"Different {key} at the same checkpoint position.",
            )


def save_checkpoint(
    trainer,
    *,
    experiment_id,
    fingerprint,
    model_config,
    root="checkpoints",
    overwrite=False,
):
    """Save a complete epoch under root/experiment_id/last.pt.

    Args:
        trainer (Trainer): Session accepted by build_checkpoint.
        experiment_id (str): Single directory name identifying the experiment.
        fingerprint (str): Identity of the ordered data and preprocessing.
        model_config (dict): JSON-compatible model constructor settings.
        root (str or Path): Trusted parent directory for experiments.
        overwrite (bool): Explicitly allow loss of an incompatible, newer
            or unreadable checkpoint. Path and new-state checks still apply.

    Returns:
        Path: Location of the saved last.pt file.

    Raises:
        FileExistsError: If the existing checkpoint cannot be validated
            or only config.json remains and overwrite is disabled.
        ValueError: For unsafe paths, invalid state or incompatible history.
        OSError: If last.pt cannot be written or replaced.

    By default, the old history must be a prefix of the new one. At equal
    progress, model, optimizer and RNG states must match. A failed JSON
    write emits a warning after last.pt has already been replaced.
    """
    _require(type(overwrite) is bool, "overwrite must be a boolean.")
    snapshot = build_checkpoint(
        trainer,
        experiment_id=experiment_id,
        fingerprint=fingerprint,
        model_config=model_config,
    )
    folder = Path(root) / experiment_id
    _require(
        not folder.is_symlink(), "Experiment directory cannot be a symlink."
    )
    path = folder / "last.pt"
    _check_destination(path, snapshot, trainer, overwrite)
    summary = {
        k: snapshot[k]
        for k in ("format_version", "metadata", "training_config")
    }
    encoded = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode()
    atomic_save(path, lambda stream: torch.save(snapshot, stream))
    try:
        atomic_save(
            folder / "config.json", lambda stream: stream.write(encoded)
        )
    except OSError as exc:
        warnings.warn(
            f"Checkpoint saved but config.json could not be updated: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
    return path


def load_checkpoint(path):
    """Read a trusted checkpoint on CPU using restricted deserialization.

    Args:
        path (str or Path): Path to last.pt. No sidecar is required.

    Returns:
        dict: Validated CPU snapshot suitable for restore_checkpoint.

    Raises:
        OSError: If the file cannot be opened.
        ValueError: If a decoded snapshot fails format or state checks.

    PyTorch decoding errors propagate. Loading does not restore global RNGs.
    """
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    validate_checkpoint(snapshot)
    return snapshot


def validate_compatibility(
    snapshot, trainer, *, experiment_id, fingerprint, model_config
):
    """Compare an already validated snapshot with a destination trainer.

    Args:
        snapshot (dict): Output of load_checkpoint or build_checkpoint.
        trainer (Trainer): Destination with initialized optimizer groups.
        experiment_id (str): Expected experiment identifier.
        fingerprint (str): Expected identity of external inputs.
        model_config (dict): Expected model constructor settings.

    Raises:
        ValueError: If identities, module settings, parameter groups,
            batch configuration or tensor keys, shapes or dtypes differ.
    """
    meta = snapshot["metadata"]
    expected = {
        "experiment_id": experiment_id,
        "fingerprint": fingerprint,
        "model_class": _class_name(trainer.model),
        "model_config": _plain(model_config),
        "batch_config": _batch_config(trainer.batch_builder),
        "n_targets": len(trainer.batch_builder),
        "parameter_groups": _group_names(trainer),
    }
    for key, value in expected.items():
        _require(meta[key] == value, f"Incompatible {key}.")
    _check_signature(meta["model_signature"], _model_signature(trainer.model))
    for group_index, group in enumerate(trainer.optimizer.param_groups):
        _check_adamw_options(group, group_index)
    weights = snapshot["model_state"]
    target = trainer.model.state_dict()
    _require(target.keys() == weights.keys(), "Incompatible model keys.")
    for name, tensor in target.items():
        saved = weights[name]
        _require(
            saved.shape == tensor.shape and saved.dtype == tensor.dtype,
            f"Incompatible model tensor: {name}.",
        )


def restore_checkpoint(
    snapshot,
    *,
    model,
    batch_builder,
    experiment_id,
    fingerprint,
    model_config,
    device="cpu",
    limits=None,
    restore_rng=True,
    strict_version=False,
):
    """Restore a new trainer from a validated epoch boundary.

    Args:
        snapshot (dict): CPU payload from load_checkpoint or build_checkpoint.
        model (torch.nn.Module): Compatible instance copied before loading.
        batch_builder (TrainingBatchBuilder): Reused by the returned trainer.
        experiment_id (str): Expected experiment identifier.
        fingerprint (str): Expected ordered data and preprocessing identity.
        model_config (dict): Expected constructor settings.
        device (str or torch.device): Destination. BF16 requires compatible CUDA.
        limits (dict or None): Optional global max_epochs, max_steps or
            max_seconds overrides. Every active limit must allow progress.
        restore_rng (bool): Restore global generators on the original device.
            Set False for a device change or to retain current RNG states.
        strict_version (bool): Reject a PyTorch version mismatch. Otherwise
            a mismatch emits a RuntimeWarning.

    Returns:
        Trainer: Independent model and optimizer with cumulative counters.
            Without overrides, a saved stop reason keeps the trainer stopped.

    Raises:
        ValueError: For invalid state, incompatible settings, exhausted
            continuation limits or a strict version mismatch.
        RuntimeError: If the device or backend cannot restore the state.

    The original limits are checked before any override. For example,
    max_epochs of 10 after four epochs allows six further epochs, subject
    to the other limits. Exact replay also depends on the environment.
    """
    validate_checkpoint(snapshot)
    _require(
        type(strict_version) is bool and type(restore_rng) is bool,
        "strict_version and restore_rng must be booleans.",
    )
    saved_version = snapshot["metadata"]["torch_version"]
    if saved_version != str(torch.__version__):
        message = (
            f"PyTorch version mismatch: saved {saved_version}, "
            f"current {torch.__version__}. Exact replay is not guaranteed."
        )
        _require(not strict_version, message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    config = TrainingConfig(**snapshot["training_config"])
    history = deserialize_training_history(snapshot["training_history"])
    if limits is not None:
        _require(
            isinstance(limits, dict) and limits and limits.keys() <= _LIMITS,
            "Only global stopping limits can be overridden.",
        )
        config = replace(config, **limits)

    trainer = Trainer(copy.deepcopy(model), batch_builder, config, device)
    validate_compatibility(
        snapshot,
        trainer,
        experiment_id=experiment_id,
        fingerprint=fingerprint,
        model_config=model_config,
    )
    trainer.history = history
    if limits is not None:
        reason = trainer._limit(history.elapsed_seconds)
        _require(
            reason is None,
            f"A continuation limit has already been reached: {reason}.",
        )
        history.stop_reason = None

    trainer.model.load_state_dict(snapshot["model_state"], strict=True)
    trainer.optimizer.load_state_dict(
        copy.deepcopy(snapshot["optimizer_state"])
    )
    if restore_rng:
        current_device = str(next(trainer.model.parameters()).device)
        _require(
            current_device == snapshot["metadata"]["device"],
            "Device changed. Set restore_rng=False for a non-exact restore.",
        )
        restore_rng_state(snapshot["rng_state"])
    return trainer
