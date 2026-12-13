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


    def encode_genomic(
        self,
        genomic_blocks,
        genomic_block_masks,
    ):
        """Encode unique genomic representations.

        Pooled genomic embeddings are shared by the target branch
        and the transcriptomic fingerprint encoder. Fusion tokens
        are projected once per genomic representation.

        Args:
            genomic_blocks (torch.Tensor): Cached genomic blocks
                of shape (n_genomic, 16, 1024).
            genomic_block_masks (torch.Tensor): Boolean validity
                masks of shape (n_genomic, 16).

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                Pooled genomic embeddings of shape
                (n_genomic, genomic_dim), and genomic fusion
                tokens of shape (n_genomic, d_model).
        """
        genomic_embeddings = self.genomic_pool(
            genomic_blocks,
            genomic_block_masks,
        )

        genomic_tokens = (
            self.transformer.tokenizer.encode_genomic(
                genomic_embeddings
            )
        )

        return genomic_embeddings, genomic_tokens

    def encode_runs(
        self,
        genomic_embeddings,
        numeric,
        numeric_mask,
        categorical,
        fingerprint_gene_indices,
        fingerprint_run_indices,
        fingerprint_expression,
    ):
        """Encode unique transcriptomic and experimental contexts.

        Each context corresponds to a shared set of authorized
        transcriptomic observations and its experimental metadata.

        Empty observation sets are supported through the learned
        missing fingerprint and its availability indicator.

        Args:
            genomic_embeddings (torch.Tensor): Pooled genomic
                embeddings of shape (n_genomic, genomic_dim).
            numeric (torch.Tensor): Numerical metadata of shape
                (n_runs, 4).
            numeric_mask (torch.Tensor): Boolean numerical
                metadata masks of shape (n_runs, 4).
            categorical (torch.Tensor): Categorical metadata
                indices of shape (n_runs, 11).
            fingerprint_gene_indices (torch.Tensor): Local genomic
                indices of shape (n_fingerprint_observations,).
            fingerprint_run_indices (torch.Tensor): Local context
                indices of shape (n_fingerprint_observations,).
            fingerprint_expression (torch.Tensor): Normalized
                expression values of shape
                (n_fingerprint_observations,).

        Returns:
            tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                Fingerprint fusion tokens of shape
                (n_runs, d_model), metadata tokens of shape
                (n_runs, 15, d_model), and boolean fingerprint
                availability of shape (n_runs,).
        """
        metadata_tokens = self.metadata_encoder(
            numeric,
            numeric_mask,
            categorical,
        )

        n_runs = metadata_tokens.shape[0]

        fingerprints, fingerprint_available = (
            self.deep_sets(
                genomic_embeddings,
                fingerprint_gene_indices,
                fingerprint_run_indices,
                fingerprint_expression,
                n_runs=n_runs,
            )
        )

        fingerprint_tokens = (
            self.transformer.tokenizer.encode_fingerprint(
                fingerprints,
                fingerprint_available,
            )
        )

        return (
            fingerprint_tokens,
            metadata_tokens,
            fingerprint_available,
        )

    def predict_targets(
        self,
        genomic_tokens,
        fingerprint_tokens,
        metadata_tokens,
        target_gene_indices,
        target_run_indices,
        log_length_ratio,
        log_size_factor,
    ):
        """Predict negative binomial parameters for target pairs.

        Shared genomic and experiment tokens are gathered in
        target observation order before transformer fusion.

        Args:
            genomic_tokens (torch.Tensor): Shared genomic tokens
                of shape (n_genomic, d_model).
            fingerprint_tokens (torch.Tensor): Shared fingerprint
                tokens of shape (n_runs, d_model).
            metadata_tokens (torch.Tensor): Shared metadata tokens
                of shape (n_runs, 15, d_model).
            target_gene_indices (torch.Tensor): Local genomic
                indices of shape (batch_size,).
            target_run_indices (torch.Tensor): Local context
                indices of shape (batch_size,).
            log_length_ratio (torch.Tensor): Target gene length
                offsets of shape (batch_size,).
            log_size_factor (torch.Tensor): Target sequencing
                depth offsets of shape (batch_size,).

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                Predicted FP32 log means and concentration
                parameters, both of shape (batch_size,).

        Raises:
            ValueError: If target indices have invalid shapes
                or dtypes, or if context table sizes differ.
        """
        if (
            target_gene_indices.ndim != 1
            or target_run_indices.shape
            != target_gene_indices.shape
        ):
            raise ValueError(
                "Target gene and run indices must be "
                "one-dimensional and have identical shapes."
            )

        if (
            target_gene_indices.dtype != torch.long
            or target_run_indices.dtype != torch.long
        ):
            raise ValueError(
                "Target indices must use torch.long."
            )

        if target_gene_indices.numel() == 0:
            raise ValueError(
                "Cannot predict an empty target batch."
            )

        if (
            fingerprint_tokens.shape[0]
            != metadata_tokens.shape[0]
        ):
            raise ValueError(
                "Fingerprint and metadata context tables "
                "must have identical lengths."
            )

        target_genomic_tokens = genomic_tokens.index_select(
            0,
            target_gene_indices,
        )

        target_fingerprint_tokens = (
            fingerprint_tokens.index_select(
                0,
                target_run_indices,
            )
        )

        target_metadata_tokens = metadata_tokens.index_select(
            0,
            target_run_indices,
        )

        fusion_tokens = (
            self.transformer.tokenizer.assemble_tokens(
                target_genomic_tokens,
                target_fingerprint_tokens,
                target_metadata_tokens,
            )
        )

        fused_representations = self.transformer.encoder(
            fusion_tokens
        )

        return self.probabilistic_head(
            fused_representations,
            log_length_ratio,
            log_size_factor,
        )

    def forward(
        self,
        genomic_blocks,
        genomic_block_masks,
        numeric,
        numeric_mask,
        categorical,
        fingerprint_gene_indices,
        fingerprint_run_indices,
        fingerprint_expression,
        target_gene_indices,
        target_run_indices,
        log_length_ratio,
        log_size_factor,
    ):
        """Run the complete trainable gene expression model.

        Genomic embeddings, fingerprint tokens and metadata
        tokens are computed once for their respective unique
        input rows and reused across target observations.

        Args:
            genomic_blocks (torch.Tensor): Cached genomic blocks
                of shape (n_genomic, 16, 1024).
            genomic_block_masks (torch.Tensor): Boolean genomic
                block masks of shape (n_genomic, 16).
            numeric (torch.Tensor): Numerical metadata of shape
                (n_runs, 4).
            numeric_mask (torch.Tensor): Boolean numerical
                metadata masks of shape (n_runs, 4).
            categorical (torch.Tensor): Categorical metadata
                indices of shape (n_runs, 11).
            fingerprint_gene_indices (torch.Tensor): Local genomic
                indices of authorized fingerprint observations.
            fingerprint_run_indices (torch.Tensor): Local context
                indices of authorized fingerprint observations.
            fingerprint_expression (torch.Tensor): Normalized
                expression values of fingerprint observations.
            target_gene_indices (torch.Tensor): Local genomic
                indices of target observations.
            target_run_indices (torch.Tensor): Local context
                indices of target observations.
            log_length_ratio (torch.Tensor): Target gene length
                offsets.
            log_size_factor (torch.Tensor): Target sequencing
                depth offsets.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                Predicted FP32 log means and concentration
                parameters of shape (batch_size,).
        """
        genomic_embeddings, genomic_tokens = (
            self.encode_genomic(
                genomic_blocks,
                genomic_block_masks,
            )
        )

        fingerprint_tokens, metadata_tokens, _ = (
            self.encode_runs(
                genomic_embeddings,
                numeric,
                numeric_mask,
                categorical,
                fingerprint_gene_indices,
                fingerprint_run_indices,
                fingerprint_expression,
            )
        )

        return self.predict_targets(
            genomic_tokens,
            fingerprint_tokens,
            metadata_tokens,
            target_gene_indices,
            target_run_indices,
            log_length_ratio,
            log_size_factor,
        )