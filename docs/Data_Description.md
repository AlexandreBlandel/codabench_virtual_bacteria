# Data description

## Dataset layout

The official Benchopt dataset preparation commands create the following local structure. The `debug/` directory is generated separately from the full public `train/` dataset.

```text
benchmark/data/
├── bacteria_raw/
│   ├── read_count_train.parquet
│   ├── feature_annotation.csv
│   ├── condition_annotation.csv
│   └── genomes.zip
└── bacteria/
    ├── genomes/
    │   └── <genome_id>.gbff
    ├── debug/                     # After preparing mode=debug
    │   ├── train.parquet
    │   ├── A.parquet ... D.parquet
    │   ├── feature_annotation.csv
    │   └── condition_annotation.csv
    └── train/                     # After preparing mode=train
        ├── train.parquet
        ├── A.parquet ... D.parquet
        ├── feature_annotation.csv
        └── condition_annotation.csv
```

The debug dataset is a small subset based on an *E. coli* genome, intended for end-to-end testing. The full public dataset covers 243 genomes. In the current local setup, preparing the full public dataset required approximately 4.4 GB of disk space, including raw files and extracted genomes.

## File formats and identifiers

| File | Contents |
| --- | --- |
| `train.parquet` | Observed gene–run read counts for training |
| `A.parquet`–`D.parquet` | Held-out gene–run observations for local evaluation |
| `feature_annotation.csv` | Gene annotations, including genomic coordinates and strand |
| `condition_annotation.csv` | Available experimental metadata |
| `<genome_id>.gbff` | GenBank file containing DNA sequences and genomic annotations |

Parquet stores tabular data in a binary columnar format. Each count row identifies a gene and an RNA-seq run, and includes the observed `readcount`.

The relevant identifiers are:

- `genome_id`: identifies the corresponding GenBank file.
- `(genome_id, feature_id)`: links a count to its gene annotation. The `Chr`, `Start`, `End` and `Strand` fields locate the genomic feature. Coordinate conventions and strand orientation must be respected when extracting DNA windows.
- `(genome_id, run_accession)`: links a count to the experimental metadata for its run.

The same gene may appear in multiple runs with different observed counts. The same run may contain observations for multiple genes.

## Evaluation splits

For each prepared dataset, the official split files define four generalization settings relative to its own `train.parquet`:

| Split | Gene | Run | Prediction task |
| --- | --- | --- | --- |
| A | Seen | Seen | Predict an unseen gene–run combination |
| B | Seen | Unseen | Generalize to a new experimental run |
| C | Unseen | Seen | Generalize to a new gene |
| D | Unseen | Unseen | Generalize to both a new gene and a new run |

A gene absent from the training observations can still have an available DNA sequence and annotations. Similarly, an unseen run can still have available experimental metadata.

## Use in the model

During training, selected counts are masked and predicted from the target DNA sequence, experimental metadata and permitted observations of other genes. The fingerprint is built from observations received in `fit()`, with Train for local evaluation and Train plus eval on Codabench. Hidden target counts are excluded from the fingerprint and from normalization learned by the model.

The debug dataset is used first to validate the pipeline. The full public dataset is then used for training and split-specific evaluation. Small evaluation partitions, particularly in debug mode, should be interpreted with caution.

For the proposed model architecture, see the [ML formulation](Fiche_ML_expression_genique_v6.pdf) and [architecture notes](Fiche_architecture_ML_expression_genique_v13.pdf). For official instructions, see the [challenge README](../README_challenge.md).
