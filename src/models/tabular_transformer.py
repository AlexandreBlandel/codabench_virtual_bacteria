"""Transformer-based fusion of genomic and experimental information.

Target gene embeddings, transcriptomic fingerprints and metadata
tokens are combined into a common feature token sequence.

A trainable CLS token aggregates interactions between the different
information sources into a gene-experiment representation.
"""

from numbers import Integral

import torch
from torch import nn

from src.models.genomic_pooling import DEFAULT_GENOMIC_DIM
from src.models.deep_sets import DEFAULT_FINGERPRINT_DIM
from src.models.metadata_encoder import (
    DEFAULT_D_MODEL,
    N_METADATA_TOKENS,
)

DEFAULT_N_HEADS = 4
DEFAULT_N_LAYERS = 2
DEFAULT_FEEDFORWARD_DIM = 128
DEFAULT_TRANSFORMER_DROPOUT = 0.1

N_FUSION_TOKENS = N_METADATA_TOKENS + 3

def validate_positive_integer(value, name):
    """Validate a positive integer architecture parameter."""
    if (
        not isinstance(value, Integral)
        or isinstance(value, bool)
        or value <= 0
    ):
        raise ValueError(
            f"{name} must be a positive integer."
        )

class FusionTokenizer(nn.Module):
    """Project and assemble heterogeneous feature tokens.

    The token sequence contains a trainable CLS token, one target
    gene token, one transcriptomic fingerprint token and individual
    experimental metadata tokens.
    """

    def __init__(
        self,
        genomic_dim=DEFAULT_GENOMIC_DIM,
        fingerprint_dim=DEFAULT_FINGERPRINT_DIM,
        d_model=DEFAULT_D_MODEL,
    ):
        """Initialize projections into the common token space.

        Args:
            genomic_dim (int): Genomic embedding dimension.
            fingerprint_dim (int): Transcriptomic fingerprint dimension.
            d_model (int): Common transformer token dimension.
        """
        super().__init__()

        dimensions = {
            "genomic_dim": genomic_dim,
            "fingerprint_dim": fingerprint_dim,
            "d_model": d_model,
        }

        for name, value in dimensions.items():
            validate_positive_integer(value, name)

        self.genomic_dim = int(genomic_dim)
        self.fingerprint_dim = int(fingerprint_dim)
        self.d_model = int(d_model)

        self.n_tokens = N_FUSION_TOKENS

        self.genomic_projection = nn.Linear(
            self.genomic_dim,
            self.d_model,
        )

        self.fingerprint_projection = nn.Linear(
            self.fingerprint_dim + 1,
            self.d_model,
        )

        self.cls_token = nn.Parameter(
            torch.empty(1, 1, self.d_model)
        )

        nn.init.normal_(
            self.cls_token,
            mean=0.0,
            std=self.d_model ** -0.5,
        )

    def encode_genomic(self, genomic_embeddings):
        """Project target gene embeddings into genomic tokens.

        Args:
            genomic_embeddings (torch.Tensor): Genomic embeddings
                of shape (n_genes, genomic_dim).

        Returns:
            torch.Tensor: Genomic tokens of shape
                (n_genes, d_model).
        """
        if (
            genomic_embeddings.ndim != 2
            or genomic_embeddings.shape[1] != self.genomic_dim
        ):
            raise ValueError(
                "Invalid genomic embedding shape."
            )

        if not genomic_embeddings.is_floating_point():
            raise ValueError(
                "Genomic embeddings must be floating-point."
            )

        return self.genomic_projection(
            genomic_embeddings.to(
                dtype=self.genomic_projection.weight.dtype
            )
        )

    def encode_fingerprint(
        self,
        fingerprints,
        fingerprint_available,
    ):
        """Project fingerprints and availability into tokens.

        Args:
            fingerprints (torch.Tensor): Transcriptomic fingerprints
                of shape (n_runs, fingerprint_dim).
            fingerprint_available (torch.Tensor): Boolean availability
                indicators of shape (n_runs,).

        Returns:
            torch.Tensor: Fingerprint tokens of shape
                (n_runs, d_model).
        """
        if (
            fingerprints.ndim != 2
            or fingerprints.shape[1] != self.fingerprint_dim
        ):
            raise ValueError(
                "Invalid transcriptomic fingerprint shape."
            )

        if fingerprint_available.shape != (
            len(fingerprints),
        ):
            raise ValueError(
                "Each fingerprint must have one "
                "availability indicator."
            )

        if fingerprint_available.dtype != torch.bool:
            raise ValueError(
                "Fingerprint availability must be boolean."
            )

        if not fingerprints.is_floating_point():
            raise ValueError(
                "Fingerprints must be floating-point."
            )

        if fingerprints.device != fingerprint_available.device:
            raise ValueError(
                "Fingerprints and availability indicators "
                "must share the same device."
            )

        inputs = torch.cat(
            (
                fingerprints,
                fingerprint_available.to(
                    dtype=fingerprints.dtype
                ).unsqueeze(-1),
            ),
            dim=-1,
        )

        return self.fingerprint_projection(
            inputs.to(
                dtype=self.fingerprint_projection.weight.dtype
            )
        )

    def assemble_tokens(
        self,
        genomic_tokens,
        fingerprint_tokens,
        metadata_tokens,
    ):
        """Assemble aligned gene-experiment feature tokens.

        Args:
            genomic_tokens (torch.Tensor): Projected genomic tokens
                of shape (batch_size, d_model).
            fingerprint_tokens (torch.Tensor): Projected fingerprint
                tokens of shape (batch_size, d_model).
            metadata_tokens (torch.Tensor): Metadata tokens of shape
                (batch_size, n_metadata_tokens, d_model).

        Returns:
            torch.Tensor: Complete feature token sequence of shape
                (batch_size, n_fusion_tokens, d_model).
        """
        if (
            genomic_tokens.ndim != 2
            or genomic_tokens.shape[1] != self.d_model
        ):
            raise ValueError(
                "Invalid projected genomic token shape."
            )

        batch_size = len(genomic_tokens)

        if fingerprint_tokens.shape != (
            batch_size,
            self.d_model,
        ):
            raise ValueError(
                "Invalid projected fingerprint token shape."
            )

        if metadata_tokens.shape != (
            batch_size,
            N_METADATA_TOKENS,
            self.d_model,
        ):
            raise ValueError(
                "Invalid metadata token shape."
            )

        if not (
            genomic_tokens.is_floating_point()
            and fingerprint_tokens.is_floating_point()
            and metadata_tokens.is_floating_point()
        ):
            raise ValueError(
                "Fusion tokens must be floating-point."
            )

        if not (
            genomic_tokens.device
            == fingerprint_tokens.device
            == metadata_tokens.device
            == self.cls_token.device
        ):
            raise ValueError(
                "All fusion tokens must share the same device."
            )

        # Use the projected genomic token dtype as the common
        # dtype to avoid promoting mixed-precision tokens to FP32.
        dtype = genomic_tokens.dtype

        cls_tokens = self.cls_token.to(
            dtype=dtype
        ).expand(
            batch_size, -1, -1
        )

        return torch.cat(
            (
                cls_tokens,
                genomic_tokens.unsqueeze(1),
                fingerprint_tokens.to(
                    dtype=dtype
                ).unsqueeze(1),
                metadata_tokens.to(
                    dtype=dtype
                ),
            ),
            dim=1,
        )

    def forward(
        self,
        genomic_embeddings,
        fingerprints,
        fingerprint_available,
        metadata_tokens,
    ):
        """Project and assemble gene-experiment information."""
        genomic_tokens = self.encode_genomic(
            genomic_embeddings
        )

        fingerprint_tokens = self.encode_fingerprint(
            fingerprints,
            fingerprint_available,
        )

        return self.assemble_tokens(
            genomic_tokens,
            fingerprint_tokens,
            metadata_tokens,
        )

class TabularTransformerEncoder(nn.Module):
    """Model interactions between heterogeneous feature tokens.

    Independent pre-normalized transformer layers process the
    complete token sequence. A final layer normalization is applied
    before extracting the CLS representation.
    """

    def __init__(
        self,
        d_model=DEFAULT_D_MODEL,
        n_heads=DEFAULT_N_HEADS,
        n_layers=DEFAULT_N_LAYERS,
        feedforward_dim=DEFAULT_FEEDFORWARD_DIM,
        dropout=DEFAULT_TRANSFORMER_DROPOUT,
    ):
        """Initialize the transformer encoder.

        Args:
            d_model (int): Common token dimension.
            n_heads (int): Number of attention heads.
            n_layers (int): Number of transformer layers.
            feedforward_dim (int): Hidden feed-forward dimension.
            dropout (float): Transformer dropout probability.
        """
        super().__init__()

        dimensions = {
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "feedforward_dim": feedforward_dim,
        }

        for name, value in dimensions.items():
            validate_positive_integer(value, name)

        if d_model % n_heads != 0:
            raise ValueError(
                "Token dimension must be divisible "
                "by the number of attention heads."
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "Transformer dropout must be in [0, 1)."
            )

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)

        # Initialize each layer independently rather than
        # cloning one identically initialized encoder layer.
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=self.n_heads,
                dim_feedforward=int(feedforward_dim),
                dropout=float(dropout),
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(self.n_layers)
        ])

        self.output_norm = nn.LayerNorm(
            self.d_model
        )

    def encode_tokens(self, tokens):
        """Contextualize all feature tokens.

        Args:
            tokens (torch.Tensor): Input feature tokens of shape
                (batch_size, n_tokens, d_model).

        Returns:
            torch.Tensor: Contextualized feature tokens with
                the same shape as the input.
        """
        if (
            tokens.ndim != 3
            or tokens.shape[1] == 0
            or tokens.shape[2] != self.d_model
        ):
            raise ValueError(
                "Invalid transformer input shape."
            )

        if not tokens.is_floating_point():
            raise ValueError(
                "Transformer tokens must be floating-point."
            )

        hidden = tokens

        for layer in self.layers:
            hidden = layer(hidden)

        return self.output_norm(hidden)

    def forward(self, tokens):
        """Return the contextualized CLS token.

        Args:
            tokens (torch.Tensor): Input feature tokens with
                the CLS token at position zero.

        Returns:
            torch.Tensor: Fused representations of shape
                (batch_size, d_model).
        """
        hidden = self.encode_tokens(
            tokens
        )

        return hidden[:, 0, :]


class TabularTransformer(nn.Module):
    """Fuse genomic, transcriptomic and experimental information.

    The model tokenizes each information source, contextualizes
    the resulting feature tokens and returns one representation
    per target gene-experiment pair.
    """

    def __init__(
        self,
        genomic_dim=DEFAULT_GENOMIC_DIM,
        fingerprint_dim=DEFAULT_FINGERPRINT_DIM,
        d_model=DEFAULT_D_MODEL,
        n_heads=DEFAULT_N_HEADS,
        n_layers=DEFAULT_N_LAYERS,
        feedforward_dim=DEFAULT_FEEDFORWARD_DIM,
        dropout=DEFAULT_TRANSFORMER_DROPOUT,
    ):
        """Initialize the complete tabular fusion module.

        Args:
            genomic_dim (int): Genomic embedding dimension.
            fingerprint_dim (int): Fingerprint dimension.
            d_model (int): Transformer token and output dimension.
            n_heads (int): Number of attention heads.
            n_layers (int): Number of transformer layers.
            feedforward_dim (int): Hidden feed-forward dimension.
            dropout (float): Transformer dropout probability.
        """
        super().__init__()

        self.tokenizer = FusionTokenizer(
            genomic_dim=genomic_dim,
            fingerprint_dim=fingerprint_dim,
            d_model=d_model,
        )

        self.encoder = TabularTransformerEncoder(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
        )

        self.output_dim = int(d_model)

        self.n_tokens = N_FUSION_TOKENS

    def forward(
        self,
        genomic_embeddings,
        fingerprints,
        fingerprint_available,
        metadata_tokens,
    ):
        """Compute fused gene-experiment representations.

        All inputs must be aligned with the same target observations.

        Args:
            genomic_embeddings (torch.Tensor): Target genomic
                embeddings of shape (batch_size, genomic_dim).
            fingerprints (torch.Tensor): Transcriptomic fingerprints
                of shape (batch_size, fingerprint_dim).
            fingerprint_available (torch.Tensor): Boolean fingerprint
                availability indicators of shape (batch_size,).
            metadata_tokens (torch.Tensor): Experimental metadata
                tokens of shape
                (batch_size, n_metadata_tokens, d_model).

        Returns:
            torch.Tensor: Fused representations of shape
                (batch_size, d_model).
        """
        tokens = self.tokenizer(
            genomic_embeddings,
            fingerprints,
            fingerprint_available,
            metadata_tokens,
        )

        return self.encoder(tokens)