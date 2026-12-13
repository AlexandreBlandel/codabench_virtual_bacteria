"""End-to-end probabilistic gene expression model.

The model combines cached genomic representations, partial
transcriptomic fingerprints and experimental metadata.

Genomic and experiment-level computations are shared across
target observations within a forward pass. The model predicts
negative binomial log means and concentration parameters.

The frozen genomic foundation model and biological compression
pipeline are external to this trainable architecture.
"""

import torch
from torch import nn

from src.models.genomic_pooling import (
    GenomicAttentionPool,
    DEFAULT_GENOMIC_DIM,
)

from src.models.deep_sets import (
    TranscriptomicDeepSets,
    DEFAULT_DEEP_SETS_HIDDEN_DIM,
    DEFAULT_FINGERPRINT_DIM,
)

from src.models.metadata_encoder import (
    MetadataEncoder,
    DEFAULT_D_MODEL,
    DEFAULT_CATEGORICAL_DROPOUT,
)

from src.models.tabular_transformer import (
    TabularTransformer,
    DEFAULT_N_HEADS,
    DEFAULT_N_LAYERS,
    DEFAULT_FEEDFORWARD_DIM,
    DEFAULT_TRANSFORMER_DROPOUT,
)

from src.models.probabilistic_head import (
    NegativeBinomialHead,
    DEFAULT_INITIAL_MEAN,
    DEFAULT_INITIAL_DISPERSION,
    DEFAULT_MIN_DISPERSION,
)


class GeneExpressionModel(nn.Module):
    """Trainable multimodal model for gene expression prediction.

    Genomic representations and experiment contexts are encoded
    independently before being gathered for target observations.

    All indices are local to the corresponding input tables.
    Transcriptomic fingerprints must be constructed exclusively
    from observations authorized by the current data split.

    Args:
        category_sizes (Sequence[int]): Metadata categorical
            vocabulary sizes.
        genomic_dim (int): Genomic embedding dimension.
        deep_sets_hidden_dim (int): Deep Sets hidden dimension.
        fingerprint_dim (int): Transcriptomic fingerprint dimension.
        d_model (int): Metadata and fusion token dimension.
        n_heads (int): Number of transformer attention heads.
        n_layers (int): Number of transformer encoder layers.
        feedforward_dim (int): Transformer feedforward dimension.
        categorical_dropout (float): Metadata category dropout.
        transformer_dropout (float): Fusion transformer dropout.
        initial_mean (float): Initial offset-free expression mean.
        initial_dispersion (float): Initial NB concentration.
        min_dispersion (float): Minimum NB concentration.
    """

    def __init__(
        self,
        category_sizes,
        genomic_dim=DEFAULT_GENOMIC_DIM,
        deep_sets_hidden_dim=DEFAULT_DEEP_SETS_HIDDEN_DIM,
        fingerprint_dim=DEFAULT_FINGERPRINT_DIM,
        d_model=DEFAULT_D_MODEL,
        n_heads=DEFAULT_N_HEADS,
        n_layers=DEFAULT_N_LAYERS,
        feedforward_dim=DEFAULT_FEEDFORWARD_DIM,
        categorical_dropout=DEFAULT_CATEGORICAL_DROPOUT,
        transformer_dropout=DEFAULT_TRANSFORMER_DROPOUT,
        initial_mean=DEFAULT_INITIAL_MEAN,
        initial_dispersion=DEFAULT_INITIAL_DISPERSION,
        min_dispersion=DEFAULT_MIN_DISPERSION,
    ):
        super().__init__()

        self.genomic_pool = GenomicAttentionPool(
            output_dim=genomic_dim,
        )

        self.deep_sets = TranscriptomicDeepSets(
            genomic_dim=genomic_dim,
            hidden_dim=deep_sets_hidden_dim,
            fingerprint_dim=fingerprint_dim,
        )

        self.metadata_encoder = MetadataEncoder(
            category_sizes=category_sizes,
            d_model=d_model,
            categorical_dropout=categorical_dropout,
        )

        self.transformer = TabularTransformer(
            genomic_dim=genomic_dim,
            fingerprint_dim=fingerprint_dim,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            feedforward_dim=feedforward_dim,
            dropout=transformer_dropout,
        )

        self.probabilistic_head = NegativeBinomialHead(
            input_dim=d_model,
            initial_mean=initial_mean,
            initial_dispersion=initial_dispersion,
            min_dispersion=min_dispersion,
        )
