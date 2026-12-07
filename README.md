# Bacterial Gene Expression Prediction with Genomic Foundation Models

Probabilistic prediction of bacterial gene expression from DNA sequences, experimental conditions and partially observed transcriptomic profiles.

This research project is developed as part of the DataCamp of the MSc in Data Science at Institut Polytechnique de Paris, using the [Virtual Bacteria challenge](https://www.codabench.org/competitions/18481/#/pages-tab).

**Project status:** research design completed; implementation in progress. The official benchmark and local dataset are set up. Model performance has not yet been evaluated.

## Scientific motivation

Bacteria adapt to their environment by regulating gene expression. Their DNA encodes both genes and regulatory information, but a genome alone does not determine which genes are expressed under a particular condition. Temperature, nutrient availability, stress and the internal physiological state of the cell all contribute to this response.

RNA sequencing (RNA-seq) provides an indirect measure of gene expression through read counts. Our objective is to predict the distribution of these counts for a target gene in a given experiment, including genes or experimental runs not observed during training.

Genomic foundation models learn statistical patterns in DNA through self-supervised pretraining. This project investigates how their representations can be used to learn the relationship between genomic sequence, cellular context and gene expression.

## Dataset and prediction task

The challenge comprises 88 bacterial species, 243 reference genomes and approximately 19,500 RNA-seq samples, with around 78 million gene–experiment observations across the dataset.

Each prediction uses three potential sources of information:

- **Genomic sequence:** the target coding sequence (CDS) and surrounding DNA, including potential regulatory regions.
- **Experimental metadata:** available information about the experimental conditions.
- **Partial transcriptome:** observed read counts of other genes in the same experiment, when available. These provide indirect information about the latent physiological state of the cell.

The benchmark evaluates generalization across four held-out partitions:

| Split | Gene | Experimental run |
| --- | --- | --- |
| A | Seen | Seen |
| B | Seen | Unseen |
| C | Unseen | Seen |
| D | Unseen | Unseen |

“Unseen” means absent from the training observations, not necessarily absent from the genome or metadata files. Split C is of particular scientific interest because it evaluates generalization to previously unseen genes.

See the [data description](docs/Data_Description.md) for the file structure, identifiers and evaluation protocol.

## Proposed model

The model predicts a negative binomial distribution for each target read count, rather than a single point estimate. Its mean and dispersion capture count variability, while fixed offsets account for gene length and sequencing-depth effects.

The initial architecture consists of four components:

1. **Genomic encoder:** frozen Nucleotide Transformer v2 (100M parameters) produces contextualized token embeddings from strand-oriented DNA windows. A shared, trainable attention pooling layer aggregates the token embeddings.
2. **Transcriptomic encoder:** a Deep Sets network combines genomic embeddings and observed read counts of other genes, using mean pooling to obtain a fixed-dimensional transcriptomic fingerprint.
3. **Context fusion:** the genomic embedding, transcriptomic fingerprint and experimental metadata are combined through a trainable tabular transformer.
4. **Probabilistic prediction:** a negative binomial head is trained using a likelihood-based objective. Target counts are masked from the fingerprint and used only as supervision. Missing fingerprints are explicitly handled.

Two genomic window sizes will be investigated: the CDS with upstream and downstream flanking regions, and an extended genomic context. A second architecture will replace static pooling for the target gene with cross-attention conditioned on the experimental metadata and transcriptomic fingerprint.

### Computational strategy

The frozen genomic encoder allows token embeddings to be reused across experiments. Planned optimizations include DNA window deduplication, FP16 caching, grouped computation and efficient batching. The implementation will be benchmarked against the competition's one-hour training and evaluation budget, with 16 GB of GPU memory. The feasibility of external caches for submission remains to be verified.

## Documentation

Detailed research notes (in French) complement this overview:

| Document | Scope |
| --- | --- |
| [Biological background](docs/Fiche_genetique_ADN_ARN_expression_v4.pdf) | DNA, RNA, genes and gene regulation |
| [Machine learning formulation](docs/Fiche_ML_expression_genique_v5.pdf) | Prediction task, latent cell state and genomic context |
| [Model architecture](docs/Fiche_architecture_ML_expression_genique_v11.pdf) | Mathematical formulation, attention pooling, Deep Sets and probabilistic prediction |
| [Computational optimization](docs/Fiche_optimisation_computationnelle.pdf) | Memory, caching, batching and runtime constraints |

## Repository structure

The original benchmark infrastructure is retained to ensure compatibility with the challenge. The custom implementation is being organized as follows:

```text
benchmark/          Official datasets, baselines and evaluation objective
docs/               Research notes and data documentation
src/
  data/             Data loading, sequence extraction and preprocessing
  models/           Genomic and transcriptomic encoders, prediction model
  training/         Masking, losses and training pipeline
  evaluation/       Evaluation utilities
configs/            Experiment configurations
scripts/            Training and utility scripts
tests/              Tests
solution/           Official submission entry point (to be adapted)
tools/              Official competition utilities
```

Datasets, exploratory notebooks, cached embeddings and model checkpoints are kept locally and excluded from version control. Some planned source directories are still empty.

## Getting started

From the repository root, create a Python environment and install the official benchmark dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Prepare the small debugging dataset and/or the full public training dataset:

```bash
benchopt prepare benchmark -d "BacterialExpression[mode=debug]"
benchopt prepare benchmark -d "BacterialExpression[mode=train]"
```

See [the original challenge README](README_challenge.md) for the official benchmark and submission instructions. Additional model dependencies and training commands will be documented as the implementation progresses.

## Evaluation and results

Development will begin on the debug dataset, followed by evaluation on the full public benchmark and comparison with the official baselines. Negative binomial negative log-likelihood and the official split-specific metrics will be reported. Results are not yet available.

## Acknowledgments and resources

This repository builds on the work of the Virtual Bacteria challenge organizers and the DataCamp teaching team. The original benchmark, baselines and competition infrastructure are their contributions.

- [Official challenge repository](https://github.com/x-datascience-datacamp/codabench_virtual_bacteria)
- [Codabench competition](https://www.codabench.org/competitions/18481/#/pages-tab)
- [DataCamp course repository](https://github.com/x-datascience-datacamp/datacamp-master)
- [Official competition Docker image](https://github.com/x-datascience-datacamp/codabench_virtual_bacteria/pkgs/container/bacteria-compet)
