# Bacterial Gene Expression Prediction with Genomic Foundation Models

Probabilistic prediction of bacterial gene expression from DNA sequences, experimental conditions and partially observed transcriptomic profiles.

This research project is developed as part of the DataCamp of the MSc in Data Science at Institut Polytechnique de Paris, using the [Virtual Bacteria challenge](https://www.codabench.org/competitions/18481/#/pages-tab).

The research design and encoder benchmark are complete. Expression-model implementation and score evaluation are the next stages.

## Scientific motivation

Bacteria adapt to their environment by regulating gene expression. Their DNA encodes both genes and regulatory information, but a genome alone does not determine which genes are expressed under a particular condition. Temperature, nutrient availability, stress and the internal physiological state of the cell all contribute to this response.

RNA sequencing (RNA-seq) provides an indirect measure of gene expression through read counts. Our objective is to predict the distribution of these counts for a target gene in a given experiment, including genes or experimental runs not observed during training.

Genomic foundation models learn statistical patterns in DNA through self-supervised pretraining. This project investigates how their representations can be used to learn the relationship between genomic sequence, cellular context and gene expression.

## Dataset and prediction task

The prepared public data contain 87 species, 243 reference genomes and 19,315 annotated RNA-seq runs. There are 72,858,920 prepared observations across Train and the four local evaluation regions.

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

“Unseen” means absent from the observations supplied for fitting. The genome and metadata can still be available. C is the scientific priority because it evaluates transfer to unseen genes. The competition score gives equal weight to A, B and C.

See the [data description](docs/Data_Description.md) for the file structure, identifiers and evaluation protocol.

## Proposed model

The model predicts a negative binomial distribution for each target read count, rather than a single point estimate. Its mean and dispersion capture count variability, while fixed offsets account for gene length and sequencing-depth effects.

The initial architecture consists of four components:

1. **Genomic encoder:** frozen Nucleotide Transformer v2 (100M parameters) produces contextualized token embeddings from strand-oriented DNA windows. Fixed compression summarizes 16 blocks by their componentwise mean and maximum. Shared trainable attention and projection turn the valid blocks into a 512-dimensional vector.
2. **Transcriptomic encoder:** a Deep Sets network combines genomic embeddings with up to 512 authorized counts from other encoded genes. The fingerprint uses observations received during fitting and excludes the masked targets.
3. **Context fusion:** the genomic embedding, transcriptomic fingerprint and experimental metadata are combined through a trainable tabular transformer.
4. **Probabilistic prediction:** a negative binomial head is trained using a likelihood-based objective. Target counts are masked from the fingerprint and used only as supervision. Missing fingerprints are explicitly handled.

The initial genomic window uses the CDS, 500 bp upstream and 100 bp downstream. The extended window uses 1,500 bp upstream and 500 bp downstream. A later fusion approach will test cross-attention over the target gene's compressed blocks conditioned on the experimental metadata and transcriptomic fingerprint.

### Computational strategy

The local encoder benchmark measured end-to-end throughput of about 103 windows/s on the initial window and 57 windows/s on the extended window with length bucketing. The first implementation will test a stratified training subset, store fixed FP16 blocks and encode missing target windows at inference. The total must fit the competition's one-hour training and evaluation budget. Throughput on the T4 and permission to ship precomputed caches remain open. [Encoder benchmark results](docs/Progress.md)

## Documentation

Detailed research notes (in French) complement this overview:

| Document | Scope |
| --- | --- |
| [Biological background](docs/Fiche_genetique_ADN_ARN_expression_v4.pdf) | DNA, RNA, genes and gene regulation |
| [Machine learning formulation](docs/Fiche_ML_expression_genique_v6.pdf) | Prediction task, latent cell state and genomic context |
| [Model architecture](docs/Fiche_architecture_ML_expression_genique_v13.pdf) | Fixed compression, attention pooling, Deep Sets and probabilistic prediction |
| [Computational optimization](docs/Fiche_optimisation_computationnelle_v2.pdf) | Encoder measurements, caching, batching and runtime constraints |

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
solution/           Official submission entry point (to be adapted)
tools/              Official competition utilities
```

New model code is versioned in `src/` as it is developed. Experiment scripts, configurations, tests, notebooks, datasets and generated artifacts are kept locally.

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
