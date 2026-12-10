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
