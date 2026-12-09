"""Indexing utilities for the bacterial gene expression dataset.

This module maps genomic and experimental identifiers to compact integer
indices. Indices are built from annotation tables and shared across all
observation partitions to ensure consistent data access.

Genes and experimental runs are identified by composite keys to avoid
ambiguities across genomes.
"""

import numpy as np
import pandas as pd


def build_genome_index(
    feature_annotations,
    condition_annotations,
):
    """Build a deterministic index of all annotated genomes.

    Args:
        feature_annotations (pd.DataFrame): Genomic feature annotations.
        condition_annotations (pd.DataFrame): Experimental condition
            annotations.

    Returns:
        pd.DataFrame: Mapping between genome_id and genome_idx.
    """
    genome_index = pd.concat(
        [
            feature_annotations[["genome_id"]],
            condition_annotations[["genome_id"]],
        ],
        ignore_index=True,
    )

    if genome_index["genome_id"].isna().any():
        raise ValueError("Missing genome identifiers.")

    genome_index = (
        genome_index
        .drop_duplicates()
        .sort_values("genome_id")
        .reset_index(drop=True)
    )

    genome_index["genome_idx"] = np.arange(
        len(genome_index), dtype=np.int32
    )

    return genome_index


def build_gene_index(feature_annotations):
    """Build a deterministic index of all annotated genes.

    Genes are identified by the composite key (genome_id, feature_id).

    Args:
        feature_annotations (pd.DataFrame): Genomic feature annotations.

    Returns:
        pd.DataFrame: Mapping between gene keys and gene_idx.

    Raises:
        ValueError: If gene identifiers are missing or duplicated.
    """
    keys = ["genome_id", "feature_id"]
    gene_index = feature_annotations[keys].copy()

    if gene_index.isna().any().any():
        raise ValueError("Missing gene identifiers.")

    if gene_index.duplicated(subset=keys).any():
        raise ValueError("Duplicate gene keys in feature annotations.")

    gene_index = (
        gene_index
        .sort_values(keys)
        .reset_index(drop=True)
    )

    gene_index["gene_idx"] = np.arange(
        len(gene_index), dtype=np.int32
    )

    return gene_index


def build_run_index(condition_annotations):
    """Build a deterministic index of all annotated experimental runs.

    Runs are identified by the composite key (genome_id, run_accession).

    Args:
        condition_annotations (pd.DataFrame): Experimental condition
            annotations.

    Returns:
        pd.DataFrame: Mapping between run keys and run_idx.

    Raises:
        ValueError: If run identifiers are missing or duplicated.
    """
    keys = ["genome_id", "run_accession"]
    run_index = condition_annotations[keys].copy()

    if run_index.isna().any().any():
        raise ValueError("Missing run identifiers.")

    if run_index.duplicated(subset=keys).any():
        raise ValueError("Duplicate run keys in condition annotations.")

    run_index = (
        run_index
        .sort_values(keys)
        .reset_index(drop=True)
    )

    run_index["run_idx"] = np.arange(
        len(run_index), dtype=np.int32
    )

    return run_index


def build_indices(
    feature_annotations,
    condition_annotations,
):
    """Build consistent genome, gene and run indices.

    Indices are constructed from the complete annotation tables rather
    than from individual observation partitions. This ensures that
    unseen genes and runs can also be indexed during inference.

    Args:
        feature_annotations (pd.DataFrame): Genomic feature annotations.
        condition_annotations (pd.DataFrame): Experimental condition
            annotations.

    Returns:
        dict: Dictionary containing genome_index, gene_index and
            run_index mapping tables.
    """
    genome_index = build_genome_index(
        feature_annotations,
        condition_annotations,
    )

    gene_index = build_gene_index(feature_annotations)
    run_index = build_run_index(condition_annotations)

    # Associate each gene and run with its corresponding genome index.
    gene_index = gene_index.merge(
        genome_index,
        on="genome_id",
        how="left",
        sort=False,
        validate="many_to_one",
    )

    run_index = run_index.merge(
        genome_index,
        on="genome_id",
        how="left",
        sort=False,
        validate="many_to_one",
    )

    return {
        "genome_index": genome_index,
        "gene_index": gene_index,
        "run_index": run_index,
    }


def index_observations(observations, indices):
    """Associate RNA-seq observations with compact integer indices.

    Vectorized left joins preserve observation order and prevent
    unmatched observations from being silently discarded.

    Original identifiers are retained for traceability and debugging.

    Args:
        observations (pd.DataFrame): RNA-seq observations containing
            genome_id, feature_id and run_accession columns.
        indices (dict): Mapping tables returned by build_indices.

    Returns:
        pd.DataFrame: Observations augmented with genome_idx, gene_idx
            and run_idx, stored as 32-bit integers.

    Raises:
        ValueError: If observations contain unknown identifiers or
            have already been indexed.
        RuntimeError: If indexing changes the number of observations.
    """
    index_columns = ["genome_idx", "gene_idx", "run_idx"]

    if any(column in observations.columns for column in index_columns):
        raise ValueError("Observations already contain index columns.")

    n_observations = len(observations)

    indexed = observations.merge(
        indices["genome_index"],
        on="genome_id",
        how="left",
        sort=False,
        validate="many_to_one",
    )

    indexed = indexed.merge(
        indices["gene_index"][
            ["genome_id", "feature_id", "gene_idx"]
        ],
        on=["genome_id", "feature_id"],
        how="left",
        sort=False,
        validate="many_to_one",
    )

    indexed = indexed.merge(
        indices["run_index"][
            ["genome_id", "run_accession", "run_idx"]
        ],
        on=["genome_id", "run_accession"],
        how="left",
        sort=False,
        validate="many_to_one",
    )

    if len(indexed) != n_observations:
        raise RuntimeError("Indexing changed the number of observations.")

    missing = indexed[index_columns].isna().sum()

    if missing.any():
        raise ValueError(
            f"Unmatched observation identifiers: {missing.to_dict()}"
        )

    indexed[index_columns] = indexed[index_columns].astype(np.int32)
    
    # Preserve original column dtypes after merging annotation indices.
    for column in observations.columns:
        if indexed[column].dtype != observations[column].dtype:
            indexed[column] = indexed[column].astype(
                observations[column].dtype
            )
        
    return indexed