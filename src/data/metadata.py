"""Preprocessing utilities for experimental condition metadata.

Numerical statistics and categorical vocabularies are fitted using
training runs only.

Missing values, rare categories, unseen categories and non-applicable
experimental fields are explicitly distinguished.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


NUMERIC_COLUMNS = (
    "temperature_celsius",
    "ph",
    "agitation_rpm",
    "od600",
)

LOG_NUMERIC_COLUMNS = (
    "agitation_rpm",
    "od600",
)

CATEGORICAL_COLUMNS = (
    "species",
    "condition_confidence",
    "medium_category",
    "medium_name",
    "oxygen_condition",
    "growth_mode",
    "growth_phase",
    "perturbation_category",
    "perturbation_compound",
)

BINARY_COLUMNS = (
    "is_wild_type",
    "has_perturbation",
)

RARE_CATEGORY_COLUMNS = (
    "medium_name",
    "perturbation_compound",
)

PERTURBATION_COLUMNS = (
    "perturbation_category",
    "perturbation_compound",
)

ALL_CATEGORICAL_COLUMNS = (
    CATEGORICAL_COLUMNS + BINARY_COLUMNS
)

MISSING_ID = 0
UNKNOWN_ID = 1
RARE_ID = 2
NOT_APPLICABLE_ID = 3

FIRST_CATEGORY_ID = 4

BINARY_MISSING_ID = 0
BINARY_FALSE_ID = 1
BINARY_TRUE_ID = 2


@dataclass
class MetadataArrays:
    """Store preprocessed metadata aligned with run indices.

    Attributes:
        run_indices (np.ndarray): Run IDs of shape (N,).
        numeric (np.ndarray): Standardized FP32 numerical values
            of shape (N, 4).
        numeric_mask (np.ndarray): Boolean numerical availability
            mask of shape (N, 4).
        categorical (np.ndarray): Integer categorical indices
            of shape (N, 11).
    """

    run_indices: np.ndarray
    numeric: np.ndarray
    numeric_mask: np.ndarray
    categorical: np.ndarray


def build_indexed_conditions(condition_annotations, run_index):
    """Associate experimental conditions with global run indices.

    Args:
        condition_annotations (pd.DataFrame): Experimental metadata.
        run_index (pd.DataFrame): Run index produced by indexing.py.

    Returns:
        pd.DataFrame: Indexed experimental conditions sorted by run_idx.

    Raises:
        ValueError: If run identifiers cannot be matched uniquely.
    """
    keys = ["genome_id", "run_accession"]

    if "run_idx" in condition_annotations.columns:
        raise ValueError(
            "Condition annotations are already indexed."
        )

    if (
        condition_annotations[keys].isna().any().any()
        or run_index[keys].isna().any().any()
    ):
        raise ValueError("Missing run identifiers.")

    indexed = condition_annotations.merge(
        run_index[keys + ["run_idx"]],
        on=keys,
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if (
        indexed["run_idx"].isna().any()
        or indexed["run_idx"].duplicated().any()
    ):
        raise ValueError(
            "Condition annotations could not be indexed uniquely."
        )

    indexed["run_idx"] = indexed["run_idx"].astype(
        np.int32
    )

    return indexed.sort_values(
        "run_idx"
    ).reset_index(drop=True)


def normalize_categories(series):
    """Normalize categorical strings while preserving missing values.

    Whitespace is removed from category boundaries. Empty strings
    are treated as missing. Biological labels are otherwise retained
    without synonym merging or case normalization.

    Args:
        series (pd.Series): Raw categorical variable.

    Returns:
        pd.Series: Normalized categorical strings.
    """
    normalized = series.astype("string").str.strip()

    return normalized.replace("", pd.NA)


def encode_binary(series):
    """Encode binary metadata as missing, false or true.

    Args:
        series (pd.Series): Boolean or string-valued binary metadata.

    Returns:
        np.ndarray: Integer binary category IDs.

    Raises:
        ValueError: If a non-missing value is not recognized.
    """
    normalized = normalize_categories(
        series
    ).str.lower()

    mapping = {
        "false": BINARY_FALSE_ID,
        "0": BINARY_FALSE_ID,
        "0.0": BINARY_FALSE_ID,
        "no": BINARY_FALSE_ID,
        "true": BINARY_TRUE_ID,
        "1": BINARY_TRUE_ID,
        "1.0": BINARY_TRUE_ID,
        "yes": BINARY_TRUE_ID,
    }

    encoded = normalized.map(mapping)

    invalid = normalized.notna() & encoded.isna()

    if invalid.any():
        examples = normalized[invalid].unique()[:5]

        raise ValueError(
            f"Invalid binary values in {series.name}: "
            f"{examples.tolist()}"
        )

    return encoded.fillna(
        BINARY_MISSING_ID
    ).to_numpy(dtype=np.int64)


def transform_numeric_column(series, apply_log=False):
    """Convert a numerical metadata column before standardization.

    Args:
        series (pd.Series): Raw numerical values.
        apply_log (bool): Whether to apply log1p.

    Returns:
        np.ndarray: FP64 values with missing entries preserved as NaN.

    Raises:
        ValueError: If values are invalid or incompatible with log1p.
    """
    values = pd.to_numeric(
        series,
        errors="raise",
    ).to_numpy(
        dtype=np.float64,
        na_value=np.nan,
        copy=True,
    )

    if np.isinf(values).any():
        raise ValueError(
            f"Infinite numerical values in {series.name}."
        )

    observed = ~np.isnan(values)

    if apply_log:
        if np.any(values[observed] < 0):
            raise ValueError(
                f"Negative values in log-scaled column "
                f"{series.name}."
            )

        values[observed] = np.log1p(
            values[observed]
        )

    return values


class MetadataPreprocessor:
    """Fit and apply leakage-aware metadata preprocessing.

    Numerical statistics and categorical vocabularies are estimated
    using one metadata row per authorized training run.

    The fitted preprocessing parameters remain fixed during inference.
    """

    def __init__(self, min_category_count=5):
        """Initialize the metadata preprocessor.

        Args:
            min_category_count (int): Minimum training-run frequency
                for retaining categories in high-cardinality columns.
        """
        if (
            not isinstance(min_category_count, (int, np.integer))
            or min_category_count < 1
        ):
            raise ValueError(
                "Minimum category count must be a positive integer."
            )

        self.min_category_count = int(
            min_category_count
        )

        self._fitted = False

    @staticmethod
    def _validate_conditions(indexed_conditions):
        """Validate the metadata schema and unique run identifiers."""
        required_columns = (
            ("run_idx",)
            + NUMERIC_COLUMNS
            + ALL_CATEGORICAL_COLUMNS
        )

        missing_columns = [
            column
            for column in required_columns
            if column not in indexed_conditions.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing metadata columns: {missing_columns}"
            )

        run_indices = indexed_conditions["run_idx"]

        if (
            run_indices.isna().any()
            or run_indices.duplicated().any()
            or not pd.api.types.is_integer_dtype(
                run_indices.dtype
            )
            or (run_indices < 0).any()
        ):
            raise ValueError(
                "Invalid or duplicate metadata run indices."
            )

    def fit(self, indexed_conditions, fit_run_indices):
        """Learn metadata preprocessing parameters from training runs.

        Args:
            indexed_conditions (pd.DataFrame): Indexed metadata table.
            fit_run_indices (array-like): Run indices occurring in the
                observations authorized for model fitting.

        Returns:
            MetadataPreprocessor: Fitted preprocessor.

        Raises:
            ValueError: If the training run selection is invalid.
        """
        self._validate_conditions(
            indexed_conditions
        )

        fit_run_indices = np.asarray(
            fit_run_indices
        )

        if (
            fit_run_indices.ndim != 1
            or len(fit_run_indices) == 0
            or not np.issubdtype(
                fit_run_indices.dtype,
                np.integer,
            )
        ):
            raise ValueError(
                "Training run indices must be a non-empty "
                "one-dimensional integer array."
            )

        fit_run_indices = np.unique(
            fit_run_indices
        )

        training_conditions = indexed_conditions[
            indexed_conditions["run_idx"].isin(
                fit_run_indices
            )
        ]

        if len(training_conditions) != len(
            fit_run_indices
        ):
            raise ValueError(
                "Some training runs have no metadata row."
            )

        numeric_means = np.zeros(
            len(NUMERIC_COLUMNS),
            dtype=np.float64,
        )

        numeric_scales = np.ones(
            len(NUMERIC_COLUMNS),
            dtype=np.float64,
        )

        numeric_available = np.zeros(
            len(NUMERIC_COLUMNS),
            dtype=np.bool_,
        )

        for j, column in enumerate(NUMERIC_COLUMNS):
            values = transform_numeric_column(
                training_conditions[column],
                apply_log=column in LOG_NUMERIC_COLUMNS,
            )

            observed = values[~np.isnan(values)]

            # No normalization can be estimated without
            # observed training values.
            if len(observed) == 0:
                continue

            mean = observed.mean()
            scale = observed.std(ddof=0)

            numeric_means[j] = mean

            # Constant columns use unit scale.
            numeric_scales[j] = (
                scale if scale > 1e-8 else 1.0
            )

            numeric_available[j] = True

        category_vocabularies = {}

        category_sizes = []

        for column in CATEGORICAL_COLUMNS:
            categories = normalize_categories(
                training_conditions[column]
            )

            counts = categories.value_counts(
                dropna=True
            )

            min_count = (
                self.min_category_count
                if column in RARE_CATEGORY_COLUMNS
                else 1
            )

            vocabulary = {}
            next_id = FIRST_CATEGORY_ID

            # Sorted categories make the encoding deterministic.
            for category in sorted(counts.index):
                if counts[category] < min_count:
                    vocabulary[category] = RARE_ID

                else:
                    vocabulary[category] = next_id
                    next_id += 1

            category_vocabularies[column] = (
                vocabulary
            )

            category_sizes.append(next_id)

        for column in BINARY_COLUMNS:
            # Validate binary values observed during fitting.
            encode_binary(
                training_conditions[column]
            )

            category_sizes.append(3)

        self.numeric_means_ = numeric_means
        self.numeric_scales_ = numeric_scales

        self.numeric_available_ = (
            numeric_available
        )

        self.category_vocabularies_ = (
            category_vocabularies
        )

        self.category_sizes_ = tuple(
            category_sizes
        )

        self.fit_run_indices_ = (
            fit_run_indices.copy()
        )

        self._fitted = True

        return self


    def _check_fitted(self):
        """Ensure that preprocessing parameters are available."""
        if not self._fitted:
            raise RuntimeError(
                "MetadataPreprocessor must be fitted first."
            )

    def _transform_numeric(self, indexed_conditions):
        """Transform numerical metadata and availability masks."""
        n_runs = len(indexed_conditions)

        numeric = np.zeros(
            (n_runs, len(NUMERIC_COLUMNS)),
            dtype=np.float32,
        )

        numeric_mask = np.zeros(
            (n_runs, len(NUMERIC_COLUMNS)),
            dtype=np.bool_,
        )

        for j, column in enumerate(NUMERIC_COLUMNS):
            values = transform_numeric_column(
                indexed_conditions[column],
                apply_log=column in LOG_NUMERIC_COLUMNS,
            )

            if not self.numeric_available_[j]:
                continue

            observed = ~np.isnan(values)

            numeric_mask[:, j] = observed

            numeric[observed, j] = (
                values[observed]
                - self.numeric_means_[j]
            ) / self.numeric_scales_[j]

        if not np.isfinite(numeric).all():
            raise ValueError(
                "Non-finite standardized metadata."
            )

        return numeric, numeric_mask

    def _transform_categorical(self, indexed_conditions):
        """Transform categorical and binary metadata."""
        n_runs = len(indexed_conditions)

        categorical = np.empty(
            (n_runs, len(ALL_CATEGORICAL_COLUMNS)),
            dtype=np.int64,
        )

        has_perturbation = encode_binary(
            indexed_conditions["has_perturbation"]
        )

        for j, column in enumerate(CATEGORICAL_COLUMNS):
            categories = normalize_categories(
                indexed_conditions[column]
            )

            vocabulary = (
                self.category_vocabularies_[column]
            )

            encoded = categories.map(
                vocabulary
            ).fillna(
                UNKNOWN_ID
            ).to_numpy(dtype=np.int64)

            missing = categories.isna().to_numpy()

            encoded[missing] = MISSING_ID

            if column in PERTURBATION_COLUMNS:
                not_applicable = (
                    missing
                    & (
                        has_perturbation
                        == BINARY_FALSE_ID
                    )
                )

                # Preserve explicitly reported perturbation labels
                # even when the binary flag is inconsistent.
                encoded[not_applicable] = (
                    NOT_APPLICABLE_ID
                )

            categorical[:, j] = encoded

        offset = len(CATEGORICAL_COLUMNS)

        for j, column in enumerate(BINARY_COLUMNS):
            if column == "has_perturbation":
                encoded = has_perturbation

            else:
                encoded = encode_binary(
                    indexed_conditions[column]
                )

            categorical[:, offset + j] = encoded

        return categorical

    def transform(self, indexed_conditions):
        """Apply fitted preprocessing to experimental metadata.

        The original row order is preserved. No preprocessing
        statistics or vocabularies are modified.

        Args:
            indexed_conditions (pd.DataFrame): Indexed metadata
                for training or unseen experimental runs.

        Returns:
            MetadataArrays: Numerical values, numerical masks,
                categorical indices and corresponding run IDs.

        Raises:
            RuntimeError: If the preprocessor has not been fitted.
        """
        self._check_fitted()

        self._validate_conditions(
            indexed_conditions
        )

        numeric, numeric_mask = (
            self._transform_numeric(
                indexed_conditions
            )
        )

        categorical = self._transform_categorical(
            indexed_conditions
        )

        return MetadataArrays(
            run_indices=indexed_conditions[
                "run_idx"
            ].to_numpy(
                dtype=np.int32,
                copy=True,
            ),
            numeric=numeric,
            numeric_mask=numeric_mask,
            categorical=categorical,
        )