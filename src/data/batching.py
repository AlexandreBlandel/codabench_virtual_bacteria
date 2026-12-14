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


@dataclass(frozen=True)
class ObservationTable:
    """Compact training observations sorted by run and gene.

    Row indices are local to this table. Gene, representation and
    run identifiers remain global identifiers.

    Run offsets delimit contiguous experiment-specific row ranges.
    """

    gene_indices: np.ndarray
    run_indices: np.ndarray
    representation_indices: np.ndarray

    readcounts: np.ndarray
    log_length_ratio: np.ndarray
    log_size_factor: np.ndarray

    run_ids: np.ndarray
    run_offsets: np.ndarray

    def __len__(self):
        return len(self.readcounts)

    @property
    def n_runs(self):
        return len(self.run_ids)

    def rows_for_run(self, run_position):
        """Return the local row interval for an experiment."""
        if not 0 <= run_position < self.n_runs:
            raise IndexError(
                "Run position is out of bounds."
            )

        start = int(
            self.run_offsets[run_position]
        )

        stop = int(
            self.run_offsets[run_position + 1]
        )

        return start, stop


def as_nonnegative_int32(values, name):
    """Validate and convert non-negative integer-valued data.

    Compact int32 storage is sufficient for the competition
    identifiers and observed read count range.

    Args:
        values (array-like): One-dimensional numeric values.
        name (str): Field name used in validation errors.

    Returns:
        np.ndarray: Validated int32 values.
    """
    values = np.asarray(values)

    if values.ndim != 1:
        raise ValueError(
            f"{name} must be one-dimensional."
        )

    if values.dtype.kind not in "iuf":
        raise ValueError(
            f"{name} must contain numeric values."
        )

    if values.dtype.kind == "f":
        if not np.isfinite(values).all():
            raise ValueError(
                f"{name} contains non-finite values."
            )

        if not np.equal(
            values,
            np.floor(values),
        ).all():
            raise ValueError(
                f"{name} must contain integer values."
            )

    if values.size and (
        float(values.min()) < 0
        or float(values.max()) > INT32_MAX
    ):
        raise ValueError(
            f"{name} is outside the non-negative "
            "int32 range."
        )

    return values.astype(
        np.int32,
        copy=False,
    )


def as_finite_float32(values, name):
    """Convert numerical offsets to finite FP32 arrays."""
    values = np.asarray(values)

    if (
        values.ndim != 1
        or values.dtype.kind not in "iuf"
    ):
        raise ValueError(
            f"{name} must be one-dimensional "
            "and numeric."
        )

    values = values.astype(
        np.float32,
        copy=False,
    )

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name} contains non-finite values."
        )

    return values


def build_gene_representation_lookup(gene_mapping):
    """Build a dense lookup from global gene to representation IDs.

    Gene identifiers originate from the globally indexed feature
    annotations. Multiple genes may share a genomic representation.

    Unmapped gene identifiers receive the sentinel value -1.
    """
    gene_indices = as_nonnegative_int32(
        gene_mapping["gene_idx"],
        "Mapping gene indices",
    )

    representation_indices = (
        as_nonnegative_int32(
            gene_mapping["representation_idx"],
            "Mapping representation indices",
        )
    )

    if len(gene_indices) == 0:
        raise ValueError(
            "Gene representation mapping cannot be empty."
        )

    if len(np.unique(gene_indices)) != len(gene_indices):
        raise ValueError(
            "Gene representation mapping contains "
            "duplicate gene identifiers."
        )

    lookup = np.full(
        int(gene_indices.max()) + 1,
        -1,
        dtype=np.int32,
    )

    lookup[gene_indices] = representation_indices

    return lookup


def build_observation_table(
    indexed_observations,
    gene_mapping,
):
    """Prepare compact training observations for repeated batching.

    Input observations must already belong to the authorized
    training partition and the selected genomic representation pool.

    Observations are sorted by run and gene, enabling contiguous
    experiment-level access without repeated DataFrame operations.

    Args:
        indexed_observations (pd.DataFrame): Training observations
            containing global gene and run indices, raw read counts
            and technical offsets.
        gene_mapping (pd.DataFrame): Mapping from global gene IDs
            to cached genomic representation IDs.

    Returns:
        ObservationTable: Compact sorted training arrays.
    """
    if len(indexed_observations) == 0:
        raise ValueError(
            "Training observations cannot be empty."
        )

    gene_indices = as_nonnegative_int32(
        indexed_observations["gene_idx"],
        "Observation gene indices",
    )

    run_indices = as_nonnegative_int32(
        indexed_observations["run_idx"],
        "Observation run indices",
    )

    readcounts = as_nonnegative_int32(
        indexed_observations["readcount"],
        "Observed read counts",
    )

    log_length_ratio = as_finite_float32(
        indexed_observations["log_length_ratio"],
        "Gene length offsets",
    )

    log_size_factor = as_finite_float32(
        indexed_observations["log_size_factor"],
        "Sequencing depth offsets",
    )

    representation_lookup = (
        build_gene_representation_lookup(
            gene_mapping
        )
    )

    if gene_indices.max() >= len(
        representation_lookup
    ):
        raise ValueError(
            "Some observation genes have no "
            "genomic representation."
        )

    representation_indices = (
        representation_lookup[gene_indices]
    )

    if (representation_indices < 0).any():
        raise ValueError(
            "Some observation genes have no "
            "genomic representation."
        )

    # Sort once rather than grouping DataFrames every epoch.
    order = np.lexsort(
        (gene_indices, run_indices)
    )

    sorted_genes = gene_indices[order]

    sorted_runs = run_indices[order]

    duplicate_pairs = (
        (sorted_runs[1:] == sorted_runs[:-1])
        & (sorted_genes[1:] == sorted_genes[:-1])
    )

    if duplicate_pairs.any():
        raise ValueError(
            "Training observations contain duplicate "
            "gene-run pairs."
        )

    run_starts = np.flatnonzero(
        sorted_runs[1:] != sorted_runs[:-1]
    ) + 1

    run_offsets = np.concatenate((
        np.array([0], dtype=np.int64),
        run_starts.astype(
            np.int64,
            copy=False,
        ),
        np.array(
            [len(sorted_runs)],
            dtype=np.int64,
        ),
    ))

    run_ids = sorted_runs[
        run_offsets[:-1]
    ]

    return ObservationTable(
        gene_indices=sorted_genes,
        run_indices=sorted_runs,
        representation_indices=(
            representation_indices[order]
        ),
        readcounts=readcounts[order],
        log_length_ratio=log_length_ratio[order],
        log_size_factor=log_size_factor[order],
        run_ids=run_ids,
        run_offsets=run_offsets,
    )


@dataclass(frozen=True)
class ContextPlan:
    """One experiment context with disjoint targets and fingerprint."""

    run_idx: int
    mode: str

    target_rows: np.ndarray
    fingerprint_rows: np.ndarray


@dataclass(frozen=True)
class BatchPlan:
    """Collection of experiment contexts for one optimizer step."""

    contexts: tuple

    @property
    def n_targets(self):
        return sum(
            len(context.target_rows)
            for context in self.contexts
        )

    @property
    def n_fingerprint_observations(self):
        return sum(
            len(context.fingerprint_rows)
            for context in self.contexts
        )


def sample_context_rows(
    shuffled_rows,
    target_start,
    target_stop,
    max_observations,
    rng,
):
    """Sample fingerprint rows outside a contiguous target interval.

    Sampling is uniform and without replacement. Complement indices
    are mapped directly to the original shuffled row array, avoiding
    explicit construction of the full candidate complement.

    Args:
        shuffled_rows (np.ndarray): Permuted rows of one experiment.
        target_start (int): Inclusive target interval start.
        target_stop (int): Exclusive target interval end.
        max_observations (int): Maximum fingerprint size.
        rng (np.random.Generator): Random number generator.

    Returns:
        np.ndarray: Selected fingerprint rows.
    """
    if shuffled_rows.ndim != 1:
        raise ValueError(
            "Shuffled rows must be one-dimensional."
        )

    if not (
        0 <= target_start
        < target_stop
        <= len(shuffled_rows)
    ):
        raise ValueError(
            "Invalid target interval."
        )

    if max_observations < 0:
        raise ValueError(
            "Fingerprint size cannot be negative."
        )

    n_targets = (
        target_stop - target_start
    )

    n_available = (
        len(shuffled_rows) - n_targets
    )

    sample_size = min(
        n_available,
        max_observations,
    )

    if sample_size == 0:
        return np.empty(
            0,
            dtype=np.int64,
        )

    if sample_size == n_available:
        positions = np.arange(
            n_available,
            dtype=np.int64,
        )
    else:
        positions = rng.choice(
            n_available,
            size=sample_size,
            replace=False,
        )

    # Skip the entire target interval when mapping sampled
    # complement positions back to experiment rows.
    positions += (
        positions >= target_start
    ) * n_targets

    return shuffled_rows[positions]


def iter_run_contexts(
    observations,
    run_position,
    config,
    rng,
):
    """Partition an experiment into disjoint target contexts.

    An optional small target group approximates a near-complete
    transcriptomic context. Remaining observations are partitioned
    into partial or missing-context target groups.

    Every experiment observation is emitted exactly once as a
    target. Fingerprints are sampled from non-target observations
    belonging to the same experiment.

    Yields:
        ContextPlan: One target group and its authorized context.
    """
    run_start, run_stop = (
        observations.rows_for_run(
            run_position
        )
    )

    run_idx = int(
        observations.run_ids[run_position]
    )

    shuffled_rows = np.arange(
        run_start,
        run_stop,
        dtype=np.int64,
    )

    rng.shuffle(shuffled_rows)

    n_observations = len(
        shuffled_rows
    )

    cursor = 0

    # Optionally create one small masked target group to
    # approximate a nearly complete transcriptomic context.
    if (
        n_observations > 1
        and rng.random()
        < config.near_complete_probability
    ):
        n_near_complete_targets = min(
            n_observations - 1,
            config.max_targets_per_context,
            max(
                1,
                math.ceil(
                    config.near_complete_target_fraction
                    * n_observations
                ),
            ),
        )

        fingerprint_rows = sample_context_rows(
            shuffled_rows,
            0,
            n_near_complete_targets,
            config.max_fingerprint_observations,
            rng,
        )

        yield ContextPlan(
            run_idx=run_idx,
            mode="near_complete",
            target_rows=(
                shuffled_rows[
                    :n_near_complete_targets
                ]
            ),
            fingerprint_rows=fingerprint_rows,
        )

        cursor = n_near_complete_targets

    # Limit regular target groups so that approximately
    # the configured observed fraction can remain available.
    partial_pool_size = math.floor(
        config.partial_observed_fraction
        * n_observations
    )

    regular_target_size = min(
        config.max_targets_per_context,
        max(
            1,
            n_observations - partial_pool_size,
        ),
    )

    while cursor < n_observations:
        target_stop = min(
            cursor + regular_target_size,
            n_observations,
        )

        target_rows = shuffled_rows[
            cursor:target_stop
        ]

        if (
            rng.random()
            < config.missing_probability
        ):
            fingerprint_rows = np.empty(
                0,
                dtype=np.int64,
            )
        else:
            fingerprint_rows = (
                sample_context_rows(
                    shuffled_rows,
                    cursor,
                    target_stop,
                    min(
                        partial_pool_size,
                        config.max_fingerprint_observations,
                    ),
                    rng,
                )
            )

        mode = (
            "partial"
            if len(fingerprint_rows) > 0
            else "missing"
        )

        yield ContextPlan(
            run_idx=run_idx,
            mode=mode,
            target_rows=target_rows,
            fingerprint_rows=fingerprint_rows,
        )

        cursor = target_stop


def iter_epoch_plans(
    observations,
    config,
    epoch=0,
):
    """Generate reproducible context-aware batch plans.

    Experiments and target partitions are shuffled each epoch.

    A bounded group of experiments is processed in rounds, with
    at most one context per experiment in each batch. This prevents
    target observations from entering another context of the same
    experiment within the same optimizer step.

    Args:
        observations (ObservationTable): Authorized observations.
        config (BatchConfig): Batch construction configuration.
        epoch (int): Non-negative epoch index.

    Yields:
        BatchPlan: Planned target and fingerprint rows.
    """
    if (
        isinstance(epoch, bool)
        or not isinstance(epoch, Integral)
        or epoch < 0
    ):
        raise ValueError(
            "Epoch index must be a "
            "non-negative integer."
        )

    rng = np.random.default_rng(
        np.random.SeedSequence([
            int(config.seed),
            int(epoch),
        ])
    )

    run_order = rng.permutation(
        observations.n_runs
    )

    group_size = (
        config.max_contexts_per_batch
    )

    # Keep only a bounded number of experiment permutations
    # active instead of materializing a complete epoch.
    for group_start in range(
        0,
        len(run_order),
        group_size,
    ):
        group_positions = run_order[
            group_start:
            group_start + group_size
        ]

        active_iterators = [
            iter_run_contexts(
                observations,
                int(run_position),
                config,
                rng,
            )
            for run_position in group_positions
        ]

        while active_iterators:
            next_iterators = []

            pending_contexts = []
            pending_targets = 0

            for context_iterator in active_iterators:
                try:
                    context = next(
                        context_iterator
                    )
                except StopIteration:
                    continue

                next_iterators.append(
                    context_iterator
                )

                n_targets = len(
                    context.target_rows
                )

                # Flush before exceeding either batch limit.
                if pending_contexts and (
                    pending_targets + n_targets
                    > config.batch_size
                    or len(pending_contexts)
                    >= config.max_contexts_per_batch
                ):
                    yield BatchPlan(
                        contexts=tuple(
                            pending_contexts
                        )
                    )

                    pending_contexts = []
                    pending_targets = 0

                pending_contexts.append(
                    context
                )

                pending_targets += n_targets

            # End the round before another context from an
            # already processed experiment can be included.
            if pending_contexts:
                yield BatchPlan(
                    contexts=tuple(
                        pending_contexts
                    )
                )

            active_iterators = next_iterators


def validate_context_plan(
    context,
    observations,
    config,
):
    """Validate context membership and target exclusion.

    Validation operates on observation row identities rather than
    genomic representation identities. Distinct genes may share
    a compressed genomic representation.
    """
    if context.mode not in (
        "partial",
        "near_complete",
        "missing",
    ):
        raise ValueError(
            "Unsupported transcriptomic context mode."
        )

    for name, rows in (
        ("target", context.target_rows),
        ("fingerprint", context.fingerprint_rows),
    ):
        rows = np.asarray(rows)

        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
        ):
            raise ValueError(
                f"{name} rows must be a "
                "one-dimensional integer array."
            )

        if (
            (rows < 0).any()
            or (rows >= len(observations)).any()
        ):
            raise ValueError(
                f"{name} rows are out of bounds."
            )

        if len(np.unique(rows)) != len(rows):
            raise ValueError(
                f"{name} rows contain duplicates."
            )

        if not np.all(
            observations.run_indices[rows]
            == context.run_idx
        ):
            raise ValueError(
                f"{name} rows do not belong "
                "to the context experiment."
            )

    if not (
        1 <= len(context.target_rows)
        <= config.max_targets_per_context
    ):
        raise ValueError(
            "Invalid number of context targets."
        )

    if (
        len(context.fingerprint_rows)
        > config.max_fingerprint_observations
    ):
        raise ValueError(
            "Fingerprint observation limit exceeded."
        )

    if (
        context.mode == "missing"
    ) != (
        len(context.fingerprint_rows) == 0
    ):
        raise ValueError(
            "Context mode and fingerprint "
            "availability are inconsistent."
        )

    overlap = np.intersect1d(
        context.target_rows,
        context.fingerprint_rows,
        assume_unique=True,
    )

    if len(overlap) > 0:
        raise ValueError(
            "Target leakage detected in the "
            "transcriptomic fingerprint."
        )


def validate_batch_plan(
    plan,
    observations,
    config,
):
    """Validate batch limits and experiment independence."""
    if not (
        1 <= len(plan.contexts)
        <= config.max_contexts_per_batch
    ):
        raise ValueError(
            "Invalid number of batch contexts."
        )

    if not (
        1 <= plan.n_targets
        <= config.batch_size
    ):
        raise ValueError(
            "Invalid number of batch targets."
        )

    run_ids = set()

    for context in plan.contexts:
        validate_context_plan(
            context,
            observations,
            config,
        )

        if context.run_idx in run_ids:
            raise ValueError(
                "A batch cannot contain multiple contexts "
                "from the same experiment."
            )

        run_ids.add(
            context.run_idx
        )


def build_metadata_lookup(
    metadata,
    observations,
):
    """Map global experiment identifiers to metadata array rows."""
    metadata_run_indices = (
        as_nonnegative_int32(
            metadata.run_indices,
            "Metadata run indices",
        )
    )

    n_runs = len(
        metadata_run_indices
    )

    if (
        metadata.numeric.shape != (n_runs, 4)
        or metadata.numeric_mask.shape != (n_runs, 4)
        or metadata.categorical.shape != (n_runs, 11)
    ):
        raise ValueError(
            "Invalid experimental metadata shapes."
        )

    lookup = {
        int(run_idx): position
        for position, run_idx in enumerate(
            metadata_run_indices
        )
    }

    if len(lookup) != n_runs:
        raise ValueError(
            "Metadata contains duplicate "
            "experiment identifiers."
        )

    missing_runs = [
        int(run_idx)
        for run_idx in observations.run_ids
        if int(run_idx) not in lookup
    ]

    if missing_runs:
        raise ValueError(
            "Some training experiments have "
            "no metadata rows."
        )

    return lookup


def build_batch_tensors(
    plan,
    observations,
    metadata,
    metadata_lookup,
    cache,
    config,
):
    """Materialize a batch plan as CPU model inputs and targets.

    Genomic representations required by both target observations
    and transcriptomic fingerprints are deduplicated before the
    biological cache is accessed.

    Args:
        plan (BatchPlan): Target and fingerprint observation rows.
        observations (ObservationTable): Authorized observations.
        metadata (MetadataArrays): Preprocessed experimental data.
        metadata_lookup (dict): Global run to metadata row mapping.
        cache (BiologicalCache): Cached genomic representations.
        config (BatchConfig): Batch construction configuration.

    Returns:
        tuple[dict, torch.Tensor, np.ndarray]:
            CPU model inputs, int64 target read counts, and the
            global genomic representation identifiers corresponding
            to the local genomic input table.
    """
    validate_batch_plan(
        plan,
        observations,
        config,
    )

    contexts = plan.contexts

    target_rows = np.concatenate([
        context.target_rows
        for context in contexts
    ])

    fingerprint_rows = np.concatenate([
        context.fingerprint_rows
        for context in contexts
    ])

    # Context indices are local to the metadata and
    # fingerprint tables of the current batch.
    local_run_indices = np.arange(
        len(contexts),
        dtype=np.int64,
    )

    target_run_indices = np.repeat(
        local_run_indices,
        [
            len(context.target_rows)
            for context in contexts
        ],
    )

    fingerprint_run_indices = np.repeat(
        local_run_indices,
        [
            len(context.fingerprint_rows)
            for context in contexts
        ],
    )

    target_representations = (
        observations.representation_indices[
            target_rows
        ]
    )

    fingerprint_representations = (
        observations.representation_indices[
            fingerprint_rows
        ]
    )

    all_representations = np.concatenate((
        target_representations,
        fingerprint_representations,
    ))

    # One cache lookup per unique representation, including
    # representations shared by both branches of the model.
    (
        unique_representations,
        inverse_indices,
    ) = np.unique(
        all_representations,
        return_inverse=True,
    )

    n_targets = len(
        target_rows
    )

    target_gene_indices = (
        inverse_indices[:n_targets]
        .astype(
            np.int64,
            copy=False,
        )
    )

    fingerprint_gene_indices = (
        inverse_indices[n_targets:]
        .astype(
            np.int64,
            copy=False,
        )
    )

    genomic_blocks, genomic_block_masks = (
        cache.read(
            unique_representations
        )
    )

    metadata_positions = np.array([
        metadata_lookup[
            context.run_idx
        ]
        for context in contexts
    ], dtype=np.int64)

    fingerprint_readcounts = (
        torch.from_numpy(
            observations.readcounts[
                fingerprint_rows
            ].astype(np.float32)
        )
    )

    fingerprint_length_offsets = (
        torch.from_numpy(
            observations.log_length_ratio[
                fingerprint_rows
            ]
        )
    )

    fingerprint_size_offsets = (
        torch.from_numpy(
            observations.log_size_factor[
                fingerprint_rows
            ]
        )
    )

    # Reuse the normalization validated in the Deep Sets
    # module. Only authorized fingerprint counts are used.
    fingerprint_expression = normalize_readcounts(
        fingerprint_readcounts,
        fingerprint_length_offsets,
        fingerprint_size_offsets,
    )

    model_inputs = {
        "genomic_blocks": genomic_blocks,
        "genomic_block_masks": genomic_block_masks,

        "numeric": torch.from_numpy(
            metadata.numeric[
                metadata_positions
            ]
        ),

        "numeric_mask": torch.from_numpy(
            metadata.numeric_mask[
                metadata_positions
            ]
        ),

        "categorical": torch.from_numpy(
            metadata.categorical[
                metadata_positions
            ]
        ),

        "fingerprint_gene_indices": torch.from_numpy(
            fingerprint_gene_indices
        ),

        "fingerprint_run_indices": torch.from_numpy(
            fingerprint_run_indices
        ),

        "fingerprint_expression": (
            fingerprint_expression
        ),

        "target_gene_indices": torch.from_numpy(
            target_gene_indices
        ),

        "target_run_indices": torch.from_numpy(
            target_run_indices
        ),

        "log_length_ratio": torch.from_numpy(
            observations.log_length_ratio[
                target_rows
            ]
        ),

        "log_size_factor": torch.from_numpy(
            observations.log_size_factor[
                target_rows
            ]
        ),
    }

    # Keep target counts exact for the FP64 gamma terms
    # of the negative binomial training objective.
    target_readcounts = torch.from_numpy(
        observations.readcounts[
            target_rows
        ].astype(np.int64)
    )

    return (
        model_inputs,
        target_readcounts,
        unique_representations,
    )


@dataclass(frozen=True)
class TrainingBatch:
    """Materialized model inputs and supervised training targets.

    Batch planning information and global representation IDs remain
    on the CPU for diagnostics and reproducibility.
    """

    model_inputs: dict
    readcounts: torch.Tensor

    representation_indices: np.ndarray

    plan: BatchPlan

    @property
    def n_targets(self):
        return self.readcounts.numel()

    @property
    def n_genomic(self):
        return len(
            self.representation_indices
        )

    @property
    def n_contexts(self):
        return len(
            self.plan.contexts
        )

    @property
    def n_fingerprint_observations(self):
        return (
            self.plan.n_fingerprint_observations
        )

    def to(
        self,
        device,
        non_blocking=False,
    ):
        """Return a batch with model tensors moved to a device.

        Planning information is retained on the CPU.
        """
        return TrainingBatch(
            model_inputs={
                name: tensor.to(
                    device=device,
                    non_blocking=non_blocking,
                )
                for name, tensor in (
                    self.model_inputs.items()
                )
            },
            readcounts=self.readcounts.to(
                device=device,
                non_blocking=non_blocking,
            ),
            representation_indices=(
                self.representation_indices
            ),
            plan=self.plan,
        )


class TrainingBatchBuilder:
    """Construct reproducible training batches from cached genomics.

    The observation table must contain only authorized training
    observations whose genomic representations are already cached.

    Batch construction remains on the CPU until an explicit
    device transfer is requested.

    Args:
        observations (ObservationTable): Authorized observations.
        metadata (MetadataArrays): Preprocessed metadata.
        cache (BiologicalCache): Biological representation cache.
        config (BatchConfig): Batch construction configuration.
    """

    def __init__(
        self,
        observations,
        metadata,
        cache,
        config=None,
    ):
        if config is None:
            config = BatchConfig()

        if not isinstance(
            config,
            BatchConfig,
        ):
            raise TypeError(
                "config must be a BatchConfig instance."
            )

        self.observations = observations
        self.metadata = metadata
        self.cache = cache
        self.config = config

        self.metadata_lookup = (
            build_metadata_lookup(
                metadata,
                observations,
            )
        )

        required_representations = np.unique(
            observations.representation_indices
        )

        missing_representations = (
            cache.missing(
                required_representations
            )
        )

        if len(missing_representations) > 0:
            raise ValueError(
                "Training observations require "
                f"{len(missing_representations)} "
                "uncached genomic representations."
            )

    def __len__(self):
        """Return the number of targets in a complete epoch."""
        return len(
            self.observations
        )

    def iter_plans(self, epoch=0):
        """Iterate over lightweight batch plans."""
        yield from iter_epoch_plans(
            self.observations,
            self.config,
            epoch=epoch,
        )

    def build_batch(self, plan):
        """Materialize one validated batch plan."""
        (
            model_inputs,
            readcounts,
            representation_indices,
        ) = build_batch_tensors(
            plan,
            self.observations,
            self.metadata,
            self.metadata_lookup,
            self.cache,
            self.config,
        )

        return TrainingBatch(
            model_inputs=model_inputs,
            readcounts=readcounts,
            representation_indices=(
                representation_indices
            ),
            plan=plan,
        )

    def iter_epoch(self, epoch=0):
        """Materialize training batches lazily for one epoch."""
        for plan in self.iter_plans(
            epoch=epoch
        ):
            yield self.build_batch(
                plan
            )