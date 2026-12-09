"""Sampling utilities for budget-constrained genomic encoding.

This module selects unique genomic windows while preserving genome
coverage and sequence length diversity.

Sampling is restricted to genes observed during fitting. All eligible
genes associated with a selected DNA sequence are retained, including
genes with different biological region configurations.
"""

import numpy as np
import pandas as pd


LENGTH_BINS = (600, 1200, 2400, 4800)


def build_sampling_candidates(
    indexed_features,
    genomic_data,
    eligible_gene_indices,
):
    """Build the table of eligible genomic sampling candidates.

    Only genes observed in the fitting partition are considered.
    Multiple genes may share the same sequence or representation.

    Args:
        indexed_features (pd.DataFrame): Feature annotations containing
            genome_id, feature_id and gene_idx.
        genomic_data (dict): Output of deduplicate_windows.
        eligible_gene_indices (array-like): Gene indices observed
            in the fitting partition.

    Returns:
        pd.DataFrame: Eligible genes with their sequence indices,
            representation indices and genomic window lengths.

    Raises:
        ValueError: If eligible genes are missing from the genomic
            mapping or feature annotations.
    """
    eligible = pd.Index(eligible_gene_indices).unique()

    gene_mapping = genomic_data["gene_mapping"]

    candidates = gene_mapping[
        gene_mapping["gene_idx"].isin(eligible)
    ].copy()

    if len(candidates) != len(eligible):
        raise ValueError("Missing or duplicated eligible gene mappings.")

    candidates = candidates.merge(
        indexed_features[
            ["gene_idx", "genome_id", "feature_id", "species"]
        ],
        on="gene_idx",
        how="left",
        validate="one_to_one",
    )

    if candidates[
        ["genome_id", "feature_id", "species"]
    ].isna().any().any():
        raise ValueError("Missing genomic annotations.")

    sequence_lengths = np.array(
        [len(sequence) for sequence in genomic_data["sequences"]],
        dtype=np.int32,
    )

    candidates["window_length"] = sequence_lengths[
        candidates["sequence_idx"].to_numpy()
    ]

    candidates["length_bin"] = np.searchsorted(
        LENGTH_BINS,
        candidates["window_length"].to_numpy(),
        side="left",
    )

    return candidates.sort_values("gene_idx").reset_index(drop=True)


def allocate_stratified_budget(sizes, budget, rng):
    """Allocate an integer sampling budget proportionally.

    The largest remainder method preserves the exact total budget.
    Ties are resolved using the supplied random generator.

    Args:
        sizes (array-like): Number of available sequences per stratum.
        budget (int): Number of sequences to allocate.
        rng (np.random.Generator): Random generator used for ties.

    Returns:
        np.ndarray: Integer sampling quota for each stratum.

    Raises:
        ValueError: If the budget or stratum sizes are invalid.
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    total = sizes.sum()

    if np.any(sizes < 0) or not 0 <= budget <= total:
        raise ValueError("Invalid sampling budget.")

    if budget == 0:
        return np.zeros(len(sizes), dtype=np.int64)

    numerators = sizes * budget

    quotas = numerators // total
    remainders = numerators % total

    remaining = budget - quotas.sum()

    # Randomize ties before ranking fractional remainders.
    order = rng.permutation(len(sizes))
    order = order[
        np.argsort(-remainders[order], kind="stable")
    ]

    quotas[order[:remaining]] += 1

    return quotas


def sample_genomic_windows(
    indexed_features,
    genomic_data,
    eligible_gene_indices,
    fraction=0.01,
    seed=42,
):
    """Select a stratified subset of unique genomic sequences.

    Sampling first promotes genome coverage, then distributes the
    remaining budget proportionally across genome and length strata.

    Sequences shared across genomes are counted only once. All eligible
    genes and representations associated with selected sequences are
    retained.

    Args:
        indexed_features (pd.DataFrame): Indexed feature annotations.
        genomic_data (dict): Output of deduplicate_windows.
        eligible_gene_indices (array-like): Genes observed during fitting.
        fraction (float): Fraction of eligible unique sequences to select,
            in the interval (0, 1].
        seed (int): Random seed for reproducible sampling.

    Returns:
        dict: Selected sequence indices, representation indices,
            gene indices, gene keys and selected candidate annotations.

    Raises:
        ValueError: If the fraction is invalid or no genes are eligible.
    """
    if not 0 < fraction <= 1:
        raise ValueError("Fraction must be in (0, 1].")

    rng = np.random.default_rng(seed)

    candidates = build_sampling_candidates(
        indexed_features,
        genomic_data,
        eligible_gene_indices,
    )

    n_sequences = candidates["sequence_idx"].nunique()

    if n_sequences == 0:
        raise ValueError("No eligible genomic sequences.")

    budget = max(1, int(fraction * n_sequences))

    selected = set()

    # First ensure genome coverage whenever the budget permits.
    genome_groups = list(
        candidates.groupby("genome_id", sort=True, observed=True)
    )

    for i in rng.permutation(len(genome_groups)):
        if len(selected) >= budget:
            break

        _, group = genome_groups[i]

        available = group["sequence_idx"].unique()

        # A sequence selected for another genome may already cover
        # this genome.
        if selected.intersection(available):
            continue

        selected.add(int(rng.choice(available)))

    remaining_budget = budget - len(selected)

    if remaining_budget > 0:
        remaining = candidates[
            ~candidates["sequence_idx"].isin(selected)
        ]

        # Assign one randomly chosen representative gene to each
        # remaining sequence for stratification purposes.
        representatives = (
            remaining.iloc[rng.permutation(len(remaining))]
            .drop_duplicates(subset="sequence_idx")
        )

        strata = list(
            representatives.groupby(
                ["genome_id", "length_bin"],
                sort=True,
                observed=True,
            )
        )

        sizes = np.array(
            [len(group) for _, group in strata],
            dtype=np.int64,
        )

        quotas = allocate_stratified_budget(
            sizes,
            remaining_budget,
            rng,
        )

        for (_, group), quota in zip(strata, quotas):
            if quota == 0:
                continue

            chosen = rng.choice(
                group["sequence_idx"].to_numpy(),
                size=int(quota),
                replace=False,
            )

            selected.update(map(int, chosen))

    if len(selected) != budget:
        raise RuntimeError("Sampling did not respect the sequence budget.")

    # Recover all eligible genes sharing the selected sequences.
    selected_genes = candidates[
        candidates["sequence_idx"].isin(selected)
    ].copy()

    selected_genes = selected_genes.reset_index(drop=True)

    return {
        "sequence_indices": np.array(
            sorted(selected), dtype=np.int32
        ),
        "representation_indices": np.sort(
            selected_genes["representation_idx"].unique()
        ),
        "gene_indices": np.sort(
            selected_genes["gene_idx"].unique()
        ),
        "gene_keys": list(
            selected_genes[["genome_id", "feature_id"]]
            .itertuples(index=False, name=None)
        ),
        "selected_genes": selected_genes,
    }
