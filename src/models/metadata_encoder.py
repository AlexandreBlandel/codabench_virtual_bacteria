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
