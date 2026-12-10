"""Trainable tokenization of experimental condition metadata.

Numerical features are projected individually using their standardized
values and availability masks. Categorical features use independent
embedding tables.

The resulting feature tokens share a common embedding dimension and
can be consumed directly by a tabular transformer.
"""

from numbers import Integral

import torch
from torch import nn

from src.data.metadata import (
    NUMERIC_COLUMNS,
    CATEGORICAL_COLUMNS,
    BINARY_COLUMNS,
    ALL_CATEGORICAL_COLUMNS,
    UNKNOWN_ID,
    RARE_ID,
    FIRST_CATEGORY_ID,
)


DEFAULT_D_MODEL = 64
DEFAULT_CATEGORICAL_DROPOUT = 0.1

N_NUMERIC_FEATURES = len(NUMERIC_COLUMNS)

N_ORDINARY_CATEGORICAL_FEATURES = len(
    CATEGORICAL_COLUMNS
)

N_CATEGORICAL_FEATURES = len(
    ALL_CATEGORICAL_COLUMNS
)

N_METADATA_TOKENS = (
    N_NUMERIC_FEATURES
    + N_CATEGORICAL_FEATURES
)


class NumericMetadataEncoder(nn.Module):
    """Project numerical features into individual metadata tokens.

    Each numerical variable has independent trainable parameters
    for its standardized value, availability mask and bias.
    """

    def __init__(self, d_model=DEFAULT_D_MODEL):
        """Initialize numerical feature projections.

        Args:
            d_model (int): Output token dimension.
        """
        super().__init__()

        if (
            not isinstance(d_model, Integral)
            or isinstance(d_model, bool)
            or d_model <= 0
        ):
            raise ValueError(
                "Token dimension must be a positive integer."
            )

        self.d_model = int(d_model)

        self.value_weight = nn.Parameter(
            torch.empty(
                N_NUMERIC_FEATURES,
                self.d_model,
            )
        )

        self.mask_weight = nn.Parameter(
            torch.empty(
                N_NUMERIC_FEATURES,
                self.d_model,
            )
        )

        self.bias = nn.Parameter(
            torch.empty(
                N_NUMERIC_FEATURES,
                self.d_model,
            )
        )

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize trainable numerical projection parameters."""
        std = self.d_model ** -0.5

        nn.init.normal_(
            self.value_weight,
            mean=0.0,
            std=std,
        )

        nn.init.normal_(
            self.mask_weight,
            mean=0.0,
            std=std,
        )

        nn.init.normal_(
            self.bias,
            mean=0.0,
            std=std,
        )

    def forward(self, numeric, numeric_mask):
        """Encode standardized numerical metadata.

        Args:
            numeric (torch.Tensor): Floating-point numerical values
                of shape (batch_size, n_numeric_features).
            numeric_mask (torch.Tensor): Boolean availability mask
                with the same shape as numeric.

        Returns:
            torch.Tensor: Numerical feature tokens of shape
                (batch_size, n_numeric_features, d_model).

        Raises:
            ValueError: If input shapes or dtypes are invalid.
        """
        if (
            numeric.ndim != 2
            or numeric.shape[1] != N_NUMERIC_FEATURES
        ):
            raise ValueError(
                "Invalid numerical metadata shape."
            )

        if numeric_mask.shape != numeric.shape:
            raise ValueError(
                "Numerical values and masks must have "
                "identical shapes."
            )

        if not numeric.is_floating_point():
            raise ValueError(
                "Numerical metadata must be floating-point."
            )

        if numeric_mask.dtype != torch.bool:
            raise ValueError(
                "Numerical availability masks must be boolean."
            )

        # Masked values must not contribute to the projection.
        values = torch.where(
            numeric_mask,
            numeric,
            0.0,
        )

        dtype = self.value_weight.dtype

        values = values.to(dtype=dtype).unsqueeze(-1)

        availability = numeric_mask.to(
            dtype=dtype
        ).unsqueeze(-1)

        tokens = (
            values * self.value_weight
            + availability * self.mask_weight
            + self.bias
        )

        return tokens


class CategoricalMetadataEncoder(nn.Module):
    """Encode categorical metadata using independent embedding tables.

    During training, ordinary and rare categories may be replaced
    with the unknown category to improve robustness to unseen
    experimental conditions.
    """

    def __init__(
        self,
        category_sizes,
        d_model=DEFAULT_D_MODEL,
        categorical_dropout=DEFAULT_CATEGORICAL_DROPOUT,
    ):
        """Initialize categorical metadata embeddings.

        Args:
            category_sizes (Sequence[int]): Vocabulary cardinality
                for each categorical feature, including binary ones.
            d_model (int): Output token dimension.
            categorical_dropout (float): Probability of replacing an
                eligible category with the unknown category.
        """
        super().__init__()

        category_sizes = tuple(category_sizes)

        if len(category_sizes) != N_CATEGORICAL_FEATURES:
            raise ValueError(
                "Unexpected number of categorical features."
            )

        if (
            not isinstance(d_model, Integral)
            or isinstance(d_model, bool)
            or d_model <= 0
        ):
            raise ValueError(
                "Token dimension must be a positive integer."
            )

        if not 0.0 <= categorical_dropout <= 1.0:
            raise ValueError(
                "Categorical dropout must be between zero and one."
            )

        for j, size in enumerate(category_sizes):
            if (
                not isinstance(size, Integral)
                or isinstance(size, bool)
            ):
                raise ValueError(
                    "Vocabulary cardinalities must be integers."
                )

            if j < N_ORDINARY_CATEGORICAL_FEATURES:
                if size < FIRST_CATEGORY_ID:
                    raise ValueError(
                        "Categorical vocabulary must include "
                        "all reserved categories."
                    )

            elif size != 3:
                raise ValueError(
                    "Binary metadata must have cardinality three."
                )

        self.category_sizes = tuple(
            map(int, category_sizes)
        )

        self.d_model = int(d_model)

        self.categorical_dropout = float(
            categorical_dropout
        )

        self.embeddings = nn.ModuleList([
            nn.Embedding(
                num_embeddings=size,
                embedding_dim=self.d_model,
            )
            for size in self.category_sizes
        ])

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize categorical embedding tables."""
        std = self.d_model ** -0.5

        for embedding in self.embeddings:
            nn.init.normal_(
                embedding.weight,
                mean=0.0,
                std=std,
            )

    def apply_dropout(self, categorical):
        """Randomly replace eligible categories with UNKNOWN_ID.

        Missing, non-applicable and already unknown categories
        are preserved. Binary variables are never modified.

        Args:
            categorical (torch.Tensor): Categorical feature IDs.

        Returns:
            torch.Tensor: Original or randomly corrupted category IDs.
        """
        if (
            not self.training
            or self.categorical_dropout == 0.0
        ):
            return categorical

        ordinary = categorical[
            :, :N_ORDINARY_CATEGORICAL_FEATURES
        ]

        binary = categorical[
            :, N_ORDINARY_CATEGORICAL_FEATURES:
        ]

        eligible = (
            (ordinary >= FIRST_CATEGORY_ID)
            | (ordinary == RARE_ID)
        )

        random_values = torch.rand(
            ordinary.shape,
            device=ordinary.device,
        )

        replace = (
            eligible
            & (
                random_values
                < self.categorical_dropout
            )
        )

        corrupted = torch.where(
            replace,
            UNKNOWN_ID,
            ordinary,
        )

        return torch.cat(
            (corrupted, binary),
            dim=1,
        )

    def forward(self, categorical):
        """Encode categorical and binary feature IDs.

        Args:
            categorical (torch.Tensor): Integer category IDs of
                shape (batch_size, n_categorical_features).

        Returns:
            torch.Tensor: Categorical feature tokens of shape
                (batch_size, n_categorical_features, d_model).

        Raises:
            ValueError: If the input shape or dtype is invalid.
        """
        if (
            categorical.ndim != 2
            or categorical.shape[1]
            != N_CATEGORICAL_FEATURES
        ):
            raise ValueError(
                "Invalid categorical metadata shape."
            )

        if categorical.dtype != torch.long:
            raise ValueError(
                "Categorical metadata must use torch.long."
            )

        categorical = self.apply_dropout(
            categorical
        )

        tokens = [
            embedding(categorical[:, j])
            for j, embedding in enumerate(
                self.embeddings
            )
        ]

        return torch.stack(tokens, dim=1)


class MetadataEncoder(nn.Module):
    """Encode experimental metadata as a sequence of feature tokens.

    Numerical tokens appear first, followed by ordinary categorical
    tokens and binary tokens, following the preprocessing schema.
    """

    def __init__(
        self,
        category_sizes,
        d_model=DEFAULT_D_MODEL,
        categorical_dropout=DEFAULT_CATEGORICAL_DROPOUT,
    ):
        """Initialize the complete metadata encoder.

        Args:
            category_sizes (Sequence[int]): Vocabulary cardinalities
                produced by MetadataPreprocessor.
            d_model (int): Common feature token dimension.
            categorical_dropout (float): Training-time probability
                of replacing eligible categories with UNKNOWN_ID.
        """
        super().__init__()

        self.numeric_encoder = NumericMetadataEncoder(
            d_model=d_model,
        )

        self.categorical_encoder = (
            CategoricalMetadataEncoder(
                category_sizes=category_sizes,
                d_model=d_model,
                categorical_dropout=categorical_dropout,
            )
        )

        self.d_model = int(d_model)

        self.n_tokens = N_METADATA_TOKENS

    def forward(
        self,
        numeric,
        numeric_mask,
        categorical,
    ):
        """Encode preprocessed experimental metadata.

        Args:
            numeric (torch.Tensor): Standardized numerical values.
            numeric_mask (torch.Tensor): Numerical availability masks.
            categorical (torch.Tensor): Categorical feature IDs.

        Returns:
            torch.Tensor: Metadata tokens of shape
                (batch_size, n_metadata_tokens, d_model).

        Raises:
            ValueError: If input batch dimensions do not match.
        """
        if (
            numeric.ndim != 2
            or categorical.ndim != 2
        ):
            raise ValueError(
                "Metadata inputs must be two-dimensional."
            )

        if numeric.shape[0] != categorical.shape[0]:
            raise ValueError(
                "Numerical and categorical batch sizes "
                "must match."
            )

        numeric_tokens = self.numeric_encoder(
            numeric,
            numeric_mask,
        )

        categorical_tokens = (
            self.categorical_encoder(
                categorical
            )
        )

        return torch.cat(
            (
                numeric_tokens,
                categorical_tokens,
            ),
            dim=1,
        )