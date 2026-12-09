"""Data loading utilities for the bacterial gene expression dataset.

This module provides functions to load genomic annotations, experimental
metadata and RNA-seq observations from the prepared dataset.

Both debug and full dataset modes are supported. Observations can be
filtered by genome, gene and column directly during Parquet loading
to reduce memory usage.

Data selection strategies, preprocessing and indexing are handled
separately by their respective modules.
"""

from pathlib import Path
from collections import defaultdict

import pandas as pd


def load_feature_annotations(
    data_root,
    mode="debug",
    genome_ids=None,
):
    """Load genomic feature annotations.

    Args:
        data_root (str or Path): Root directory of the prepared dataset.
        mode (str): Dataset mode, either "debug" or "train".
        genome_ids (list, optional): Genome IDs to retain.
            If None, retain all genomes.

    Returns:
        pd.DataFrame: Genomic feature annotations, including gene
            identifiers, genomic coordinates, strands and lengths.
    """
    if mode not in ("debug", "train"):
        raise ValueError("Invalid mode.")

    path = Path(data_root) / mode / "feature_annotation.csv"

    df = pd.read_csv(path, low_memory=False)

    if genome_ids is not None:
        df = df[df["genome_id"].isin(genome_ids)]

    return df.reset_index(drop=True)


def load_condition_annotations(
    data_root,
    mode="debug",
    genome_ids=None,
):
    """Load experimental condition annotations.

    Args:
        data_root (str or Path): Root directory of the prepared dataset.
        mode (str): Dataset mode, either "debug" or "train".
        genome_ids (list, optional): Genome IDs to retain.
            If None, retain all genomes.

    Returns:
        pd.DataFrame: Experimental metadata indexed by genome
            and run identifiers, with missing values preserved.
    """
    if mode not in ("debug", "train"):
        raise ValueError("Invalid mode.")

    path = Path(data_root) / mode / "condition_annotation.csv"

    df = pd.read_csv(path, low_memory=False)

    if genome_ids is not None:
        df = df[df["genome_id"].isin(genome_ids)]

    return df.reset_index(drop=True)


def load_observations(
    data_root,
    mode="debug",
    split="train",
    genome_ids=None,
    gene_keys=None,
    columns=None,
):
    """Load RNA-seq observations from a specified dataset partition.

    Filtering and column selection are performed during Parquet loading
    to limit memory consumption. Genes are identified by composite keys
    (genome_id, feature_id), rather than by feature identifiers alone.

    Args:
        data_root (str or Path): Root directory of the prepared dataset.
        mode (str): Dataset mode, either "debug" or "train".
        split (str): Dataset partition, one of "train", "A", "B",
            "C" or "D".
        genome_ids (list, optional): Genome IDs to retain.
        gene_keys (list of tuple, optional): Gene keys to retain,
            expressed as (genome_id, feature_id) pairs.
        columns (list, optional): Columns to load.

    Returns:
        pd.DataFrame: Observations matching the specified filters.
            If no filters are provided, the entire partition is loaded.
    """
    if mode not in ("debug", "train"):
        raise ValueError("Invalid mode.")

    if split not in ("train", "A", "B", "C", "D"):
        raise ValueError("Invalid split.")

    path = Path(data_root) / mode / f"{split}.parquet"

    filters = None

    if genome_ids is not None:
        genome_ids = set(genome_ids)

    if gene_keys is not None:
        # Group selected features by genome to preserve composite keys.
        genes_by_genome = defaultdict(set)

        for genome_id, feature_id in gene_keys:
            if genome_ids is None or genome_id in genome_ids:
                genes_by_genome[genome_id].add(feature_id)

        # Combine genome-specific filters using OR conditions.
        filters = [
            [
                ("genome_id", "==", genome_id),
                ("feature_id", "in", list(feature_ids)),
            ]
            for genome_id, feature_ids in genes_by_genome.items()
        ]

        if not filters:
            raise ValueError("No genes selected.")

    elif genome_ids is not None:
        filters = [
            ("genome_id", "in", list(genome_ids))
        ]

    return pd.read_parquet(
        path,
        engine="pyarrow",
        columns=columns,
        filters=filters,
    )


def load_dataset(
    data_root,
    mode="debug",
    genome_ids=None,
    split=None,
    gene_keys=None,
    columns=None,
):
    """Load genomic annotations, experimental metadata and optional observations.

    By default, only annotation tables are loaded. This allows genomic
    window extraction and gene sampling to be performed before loading
    potentially large observation tables.

    Args:
        data_root (str or Path): Root directory of the prepared dataset.
        mode (str): Dataset mode, either "debug" or "train".
        genome_ids (list, optional): Genome IDs to retain across
            all dataset components.
        split (str, optional): Observation partition to load.
            If None, observations are not loaded.
        gene_keys (list of tuple, optional): Gene keys used to filter
            observations only.
        columns (list, optional): Observation columns to load.

    Returns:
        dict: Dictionary containing:
            - feature_annotations: Genomic feature annotations.
            - condition_annotations: Experimental metadata.
            - observations: Filtered RNA-seq observations, included
              only when a split is specified.
    """
    dataset = {
        "feature_annotations": load_feature_annotations(
            data_root, mode, genome_ids
        ),
        "condition_annotations": load_condition_annotations(
            data_root, mode, genome_ids
        ),
    }

    if split is not None:
        dataset["observations"] = load_observations(
            data_root=data_root,
            mode=mode,
            split=split,
            genome_ids=genome_ids,
            gene_keys=gene_keys,
            columns=columns,
        )

    return dataset