"""Trainable Deep Sets encoder for partial transcriptomic profiles.

Observed read counts are normalized using the provided genomic
length and sequencing depth offsets.

Individual gene-expression observations are encoded using a shared
neural network and aggregated into experiment-level fingerprints.
Variable-size and empty observation sets are supported without padding.
"""

from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from src.models.genomic_pooling import DEFAULT_GENOMIC_DIM


DEFAULT_DEEP_SETS_HIDDEN_DIM = 128
DEFAULT_FINGERPRINT_DIM = 128


def normalize_readcounts(
    readcounts,
    log_length_ratio,
    log_size_factor,
):
    """Normalize observed gene expression using provided offsets.

    Computes log1p(readcount * exp(-length_offset - size_offset))
    in FP32 without explicitly exponentiating the offsets.

    Args:
        readcounts (torch.Tensor): Finite non-negative observed
            read counts of shape (n_observations,).
        log_length_ratio (torch.Tensor): Finite gene length offsets
            of the same shape as readcounts.
        log_size_factor (torch.Tensor): Finite sequencing depth
            offsets of the same shape as readcounts.

    Returns:
        torch.Tensor: Normalized FP32 expression values.

    Raises:
        ValueError: If input shapes, dtypes or devices are invalid.
    """
    if readcounts.ndim != 1:
        raise ValueError(
            "Read counts must be one-dimensional."
        )

    if (
        log_length_ratio.shape != readcounts.shape
        or log_size_factor.shape != readcounts.shape
    ):
        raise ValueError(
            "Read counts and offsets must have identical shapes."
        )

    if (
        readcounts.dtype == torch.bool
        or readcounts.is_complex()
        or not log_length_ratio.is_floating_point()
        or not log_size_factor.is_floating_point()
    ):
        raise ValueError(
            "Invalid read count or offset dtype."
        )

    if (
        readcounts.device != log_length_ratio.device
        or readcounts.device != log_size_factor.device
    ):
        raise ValueError(
            "Read counts and offsets must share the same device."
        )

    with torch.autocast(
        device_type=readcounts.device.type,
        enabled=False,
    ):
        counts = readcounts.float()

        positive = counts > 0

        # Avoid taking the logarithm of zero.
        safe_counts = torch.where(
            positive,
            counts,
            1.0,
        )

        log_expression = (
            safe_counts.log()
            - log_length_ratio.float()
            - log_size_factor.float()
        )

        normalized = F.softplus(
            log_expression
        )

        normalized = torch.where(
            positive,
            normalized,
            0.0,
        )

    return normalized

def mean_pool_by_run(
    features,
    run_indices,
    n_runs,
):
    """Aggregate variable-size observation sets by their run indices.

    Each feature row belongs to one run. Empty runs receive zero
    pooled features and a zero observation count.

    Args:
        features (torch.Tensor): Floating-point observation
            features of shape (n_observations, feature_dim).
        run_indices (torch.Tensor): Local run indices of shape
            (n_observations,), ranging from zero to n_runs - 1.
        n_runs (int): Total number of runs, including empty runs.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: FP32 mean-pooled features
            of shape (n_runs, feature_dim) and observation counts
            of shape (n_runs,).

    Raises:
        ValueError: If input shapes or dtypes are invalid.
    """
    if (
        not isinstance(n_runs, Integral)
        or isinstance(n_runs, bool)
        or n_runs <= 0
    ):
        raise ValueError(
            "Number of runs must be a positive integer."
        )

    n_runs = int(n_runs)

    if (
        features.ndim != 2
        or features.shape[1] == 0
    ):
        raise ValueError(
            "Invalid observation feature shape."
        )

    if run_indices.shape != (len(features),):
        raise ValueError(
            "Each observation must have one run index."
        )

    if not features.is_floating_point():
        raise ValueError(
            "Observation features must be floating-point."
        )

    if run_indices.dtype != torch.long:
        raise ValueError(
            "Run indices must use torch.long."
        )

    if features.device != run_indices.device:
        raise ValueError(
            "Features and run indices must share "
            "the same device."
        )

    with torch.autocast(
        device_type=features.device.type,
        enabled=False,
    ):
        features_fp32 = features.float()

        sums = torch.zeros(
            (n_runs, features.shape[1]),
            dtype=torch.float32,
            device=features.device,
        )

        sums.index_add_(
            0,
            run_indices,
            features_fp32,
        )

        counts = torch.zeros(
            n_runs,
            dtype=torch.float32,
            device=features.device,
        )

        counts.index_add_(
            0,
            run_indices,
            torch.ones(
                len(features),
                dtype=torch.float32,
                device=features.device,
            ),
        )

        pooled = sums / counts.clamp_min(
            1.0
        ).unsqueeze(-1)

    return pooled, counts

class TranscriptomicDeepSets(nn.Module):
    """Encode partial transcriptomic profiles into run fingerprints.

    Each observed gene is represented by its genomic embedding and
    normalized read count. A shared MLP encodes individual observations
    before permutation-invariant mean pooling and a second MLP.

    Runs without observed expression values receive a trainable
    missing fingerprint and a false availability indicator.
    """

    def __init__(
        self,
        genomic_dim=DEFAULT_GENOMIC_DIM,
        hidden_dim=DEFAULT_DEEP_SETS_HIDDEN_DIM,
        fingerprint_dim=DEFAULT_FINGERPRINT_DIM,
    ):
        """Initialize the transcriptomic fingerprint encoder.

        Args:
            genomic_dim (int): Input genomic embedding dimension.
            hidden_dim (int): Hidden dimension of the Deep Sets MLPs.
            fingerprint_dim (int): Output fingerprint dimension.
        """
        super().__init__()

        dimensions = {
            "genomic_dim": genomic_dim,
            "hidden_dim": hidden_dim,
            "fingerprint_dim": fingerprint_dim,
        }

        for name, value in dimensions.items():
            if (
                not isinstance(value, Integral)
                or isinstance(value, bool)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer."
                )

        self.genomic_dim = int(genomic_dim)
        self.hidden_dim = int(hidden_dim)
        self.fingerprint_dim = int(fingerprint_dim)

        # Shared encoder for individual gene-expression observations.
        self.phi = nn.Sequential(
            nn.Linear(
                self.genomic_dim + 1,
                self.hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(
                self.hidden_dim,
                self.hidden_dim,
            ),
        )

        # Transform aggregated observations into a run fingerprint.
        self.rho = nn.Sequential(
            nn.Linear(
                self.hidden_dim,
                self.hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(
                self.hidden_dim,
                self.fingerprint_dim,
            ),
        )

        self.missing_fingerprint = nn.Parameter(
            torch.zeros(self.fingerprint_dim)
        )

    def encode_observations(
        self,
        genomic_embeddings,
        gene_indices,
        normalized_expression,
    ):
        """Encode individual gene-expression observations.

        Args:
            genomic_embeddings (torch.Tensor): Unique genomic
                embeddings of shape (n_genes, genomic_dim).
            gene_indices (torch.Tensor): Local indices into the
                genomic embedding table, of shape (n_observations,).
            normalized_expression (torch.Tensor): Normalized
                expression values of shape (n_observations,).

        Returns:
            torch.Tensor: Encoded observations of shape
                (n_observations, hidden_dim).

        Raises:
            ValueError: If input shapes, dtypes or devices are invalid.
        """
        if (
            genomic_embeddings.ndim != 2
            or genomic_embeddings.shape[1] != self.genomic_dim
        ):
            raise ValueError(
                "Invalid genomic embedding shape."
            )

        if gene_indices.ndim != 1:
            raise ValueError(
                "Gene indices must be one-dimensional."
            )

        if normalized_expression.shape != gene_indices.shape:
            raise ValueError(
                "Each gene index must have one "
                "normalized expression value."
            )

        if gene_indices.dtype != torch.long:
            raise ValueError(
                "Gene indices must use torch.long."
            )

        if (
            not genomic_embeddings.is_floating_point()
            or not normalized_expression.is_floating_point()
        ):
            raise ValueError(
                "Genomic embeddings and normalized expression "
                "must be floating-point."
            )

        if (
            genomic_embeddings.device != gene_indices.device
            or genomic_embeddings.device
            != normalized_expression.device
        ):
            raise ValueError(
                "Transcriptomic inputs must share "
                "the same device."
            )

        selected_embeddings = genomic_embeddings.index_select(
            0,
            gene_indices,
        )

        inputs = torch.cat(
            (
                selected_embeddings,
                normalized_expression.unsqueeze(-1),
            ),
            dim=-1,
        )

        inputs = inputs.to(
            dtype=self.phi[0].weight.dtype
        )

        return self.phi(inputs)

    def aggregate_observations(
        self,
        observation_features,
        run_indices,
        n_runs,
    ):
        """Aggregate encoded observations into run fingerprints.

        Args:
            observation_features (torch.Tensor): Encoded observations
                of shape (n_observations, hidden_dim).
            run_indices (torch.Tensor): Local run indices.
            n_runs (int): Total number of runs, including empty runs.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Fingerprints of shape
                (n_runs, fingerprint_dim) and boolean availability
                indicators of shape (n_runs,).
        """
        if (
            observation_features.ndim != 2
            or observation_features.shape[1] != self.hidden_dim
        ):
            raise ValueError(
                "Invalid encoded observation shape."
            )

        pooled, counts = mean_pool_by_run(
            observation_features,
            run_indices,
            n_runs,
        )

        fingerprints = self.rho(
            pooled.to(
                dtype=self.rho[0].weight.dtype
            )
        )

        available = counts > 0

        fingerprints = torch.where(
            available.unsqueeze(-1),
            fingerprints,
            self.missing_fingerprint.to(
                dtype=fingerprints.dtype
            ),
        )

        return fingerprints, available

    def forward(
        self,
        genomic_embeddings,
        gene_indices,
        run_indices,
        normalized_expression,
        n_runs,
    ):
        """Construct fingerprints for a batch of experimental runs.

        Args:
            genomic_embeddings (torch.Tensor): Unique genomic
                embeddings shared by target and fingerprint genes.
            gene_indices (torch.Tensor): Local genomic embedding
                indices for authorized fingerprint observations.
            run_indices (torch.Tensor): Local run indices for
                the same observations.
            normalized_expression (torch.Tensor): Normalized
                expression of authorized fingerprint observations.
            n_runs (int): Total number of runs in the batch.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Transcriptomic
                fingerprints and their availability indicators.
        """
        observation_features = self.encode_observations(
            genomic_embeddings,
            gene_indices,
            normalized_expression,
        )

        return self.aggregate_observations(
            observation_features,
            run_indices,
            n_runs,
        )