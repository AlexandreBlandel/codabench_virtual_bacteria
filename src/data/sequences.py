"""Genomic sequence extraction and deduplication utilities.

This module extracts continuous, strand-oriented genomic windows from
GenBank records while preserving the boundaries of their biological
regions.

Identical DNA sequences are deduplicated independently of their region
boundaries to support efficient genomic encoding and biological pooling.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import SeqIO


@dataclass(frozen=True)
class GenomicWindow:
    """Represent a strand-oriented genomic window.

    Attributes:
        sequence (str): Complete DNA sequence.
        upstream_length (int): Actual upstream region length.
        cds_length (int): Continuous genomic span of the CDS.
        downstream_length (int): Actual downstream region length.
    """

    sequence: str
    upstream_length: int
    cds_length: int
    downstream_length: int


def index_records(path):
    """Index GenBank records by accession and unambiguous aliases.

    Args:
        path (str or Path): Path to a GenBank file.

    Returns:
        dict: Mapping between record identifiers and SeqRecord objects.
    """
    records = list(SeqIO.parse(str(path), "genbank"))

    lookup = {record.id: record for record in records}
    aliases = Counter(record.name for record in records)

    for record in records:
        if aliases[record.name] == 1:
            lookup.setdefault(record.name, record)

    return lookup


def extract_window(
    annotation,
    records,
    upstream=500,
    downstream=100,
):
    """Extract a continuous, strand-oriented genomic window.

    Compound features are represented by their continuous genomic span.
    Circular boundaries are handled by wrapping around the replicon,
    while flanking regions are clipped at linear boundaries.

    Args:
        annotation: Feature annotation containing genomic coordinates.
        records (dict): Indexed GenBank records.
        upstream (int): Requested upstream flank length in base pairs.
        downstream (int): Requested downstream flank length in base pairs.

    Returns:
        GenomicWindow: Oriented DNA sequence and actual region lengths.

    Raises:
        ValueError: If coordinates, strands or flank lengths are invalid.
        KeyError: If the corresponding GenBank record cannot be found.
    """
    if upstream < 0 or downstream < 0:
        raise ValueError("Flank lengths must be non-negative.")

    chromosomes = str(annotation.Chr).split(";")
    starts = list(map(int, str(annotation.Start).split(";")))
    ends = list(map(int, str(annotation.End).split(";")))
    strands = str(annotation.Strand).split(";")

    if not len(chromosomes) == len(starts) == len(ends) == len(strands):
        raise ValueError(
            f"Inconsistent coordinates for {annotation.feature_id}"
        )

    if len(set(chromosomes)) != 1 or len(set(strands)) != 1:
        raise ValueError(
            f"Inconsistent replicon or strand for {annotation.feature_id}"
        )

    if any(start < 1 or start > end
           for start, end in zip(starts, ends)):
        raise ValueError(
            f"Invalid coordinates for {annotation.feature_id}"
        )

    strand = strands[0]

    if strand not in ("+", "-"):
        raise ValueError(f"Invalid strand: {strand}")

    record = records[chromosomes[0]]

    # Convert one-based inclusive coordinates to zero-based half-open.
    start = min(starts) - 1
    end = max(ends)

    length = len(record.seq)
    cds_length = end - start

    circular = record.annotations.get("topology") == "circular"

    if not 0 <= start < length or not 0 < cds_length <= length:
        raise ValueError(
            f"Invalid genomic span for {annotation.feature_id}"
        )

    if not circular and end > length:
        raise ValueError(
            f"Feature crosses a linear boundary: {annotation.feature_id}"
        )

    if circular:
        # Avoid including the same genomic position more than once.
        available = length - cds_length
        upstream = min(upstream, available)
        downstream = min(downstream, available - upstream)

    else:
        # Determine actual flank lengths before strand orientation.
        if strand == "+":
            upstream = min(upstream, start)
            downstream = min(downstream, length - end)
        else:
            upstream = min(upstream, length - end)
            downstream = min(downstream, start)

    if strand == "+":
        left = start - upstream
        right = end + downstream
    else:
        left = start - downstream
        right = end + upstream

    if circular:
        window_length = right - left
        left %= length
        right = left + window_length

        sequence = record.seq[left:min(right, length)]

        if right > length:
            sequence += record.seq[:right - length]

    else:
        sequence = record.seq[left:right]

    if strand == "-":
        sequence = sequence.reverse_complement()

    sequence = str(sequence).upper()

    if len(sequence) != upstream + cds_length + downstream:
        raise RuntimeError("Inconsistent genomic window length.")

    return GenomicWindow(
        sequence=sequence,
        upstream_length=upstream,
        cds_length=cds_length,
        downstream_length=downstream,
    )




def iter_genomic_windows(
    feature_annotations,
    genomes_dir,
    upstream=500,
    downstream=100,
):
    """Iterate over genomic windows for indexed feature annotations.

    GenBank files are loaded one genome at a time to limit memory
    consumption and avoid redundant parsing.

    Args:
        feature_annotations (pd.DataFrame): Feature annotations
            containing gene_idx and genomic coordinates.
        genomes_dir (str or Path): Directory containing GenBank files.
        upstream (int): Requested upstream flank length.
        downstream (int): Requested downstream flank length.

    Yields:
        tuple: A pair containing gene_idx and its GenomicWindow.
    """
    genomes_dir = Path(genomes_dir)

    if feature_annotations["gene_idx"].duplicated().any():
        raise ValueError("Duplicate gene indices.")

    for genome_id, group in feature_annotations.groupby(
        "genome_id", sort=True
    ):
        path = genomes_dir / f"{genome_id}.gbff"
        records = index_records(path)

        group = group.sort_values("gene_idx")

        for annotation in group.itertuples(index=False):
            window = extract_window(
                annotation,
                records,
                upstream=upstream,
                downstream=downstream,
            )

            yield annotation.gene_idx, window


def deduplicate_windows(windows):
    """Deduplicate DNA sequences and biological region configurations.

    DNA sequences are identified by their SHA-256 hash. Representations
    additionally depend on the boundaries of their biological regions.

    Args:
        windows: Iterable of (gene_idx, GenomicWindow) pairs.

    Returns:
        dict: Dictionary containing:
            - sequences: List of unique DNA sequences.
            - representations: Table of unique region configurations.
            - gene_mapping: Mapping from genes to sequence and
              representation indices.
    """
    sequences = []
    sequence_lookup = {}

    representations = []
    representation_lookup = {}

    gene_mapping = []

    for gene_idx, window in windows:
        sequence_hash = sha256(
            window.sequence.encode("ascii")
        ).hexdigest()

        if sequence_hash not in sequence_lookup:
            sequence_lookup[sequence_hash] = len(sequences)
            sequences.append(window.sequence)

        sequence_idx = sequence_lookup[sequence_hash]

        # Detect a potential hash collision rather than merging
        # different DNA sequences.
        if sequences[sequence_idx] != window.sequence:
            raise RuntimeError("DNA sequence hash collision.")

        representation_key = (
            sequence_idx,
            window.upstream_length,
            window.cds_length,
            window.downstream_length,
        )

        if representation_key not in representation_lookup:
            representation_idx = len(representations)

            representation_lookup[
                representation_key
            ] = representation_idx

            representations.append({
                "representation_idx": representation_idx,
                "sequence_idx": sequence_idx,
                "upstream_length": window.upstream_length,
                "cds_length": window.cds_length,
                "downstream_length": window.downstream_length,
            })

        representation_idx = representation_lookup[
            representation_key
        ]

        gene_mapping.append({
            "gene_idx": gene_idx,
            "sequence_idx": sequence_idx,
            "representation_idx": representation_idx,
        })

    representations = pd.DataFrame(
        representations,
        columns=[
            "representation_idx",
            "sequence_idx",
            "upstream_length",
            "cds_length",
            "downstream_length",
        ],
        dtype=np.int32,
    )

    gene_mapping = pd.DataFrame(
        gene_mapping,
        columns=[
            "gene_idx",
            "sequence_idx",
            "representation_idx",
        ],
        dtype=np.int32,
    )

    return {
        "sequences": sequences,
        "representations": representations,
        "gene_mapping": gene_mapping,
    }