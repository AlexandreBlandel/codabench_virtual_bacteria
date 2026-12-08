# Encoder benchmark and project progress

## 2026-12-08 — Encoder benchmark started

- **Objective** — Measure precision, attention kernels, batching and end-to-end costs for a frozen encoder using continuous strand-oriented genomic windows.
- **Environment** — Ubuntu 22.04 on WSL, Python 3.10.12, PyTorch 2.14.1+cu130 and Transformers 4.44.2. The benchmark loaded the pinned Nucleotide Transformer v2 100M multispecies snapshot (revision `f34324c6fde36a4f635f0f1f06cac5d25acd6798`) offline on an RTX 4060 Laptop GPU with 8 GiB VRAM.
- **Initial measurement** — An exploratory pass on 16 synthetic sequences of 512 tokens confirmed that corrected native FP16 runs. Forced Flash SDPA ran without padding and rejected a non-null padding mask. Forced memory-efficient SDPA ran with and without padding.
- **Method** — Compare FP32, AMP FP16, corrected native FP16 and forced SDPA backends on valid tokens. The benchmark preserved each DNA token in the long-window test and recorded chunk boundaries.
- **Open constraints** — Runtime package availability, the policy for carrying a precomputed embedding cache, archive size, writable disk and worker network access are still open. [Competition rules](https://raw.githubusercontent.com/x-datascience-datacamp/codabench_virtual_bacteria/main/pages/participate.md)

## 2026-12-08 — Fresh-kernel precision grid

- **Validation** — A fresh IPython kernel ran the benchmark. The extraction check matched 170 windows against the earlier validated implementation across 66 genomes.
- **Results at B=16, T=512** — All successful outputs were finite. Times are medians after three warmups. Memory is the peak allocated and peak reserved by the PyTorch CUDA allocator.

| Mode | Forward (ms) | Sequences/s | Allocated (MiB) | Reserved (MiB) | Output |
|---|---:|---:|---:|---:|---|
| FP32 | 857.93 | 18.65 | 1,031.38 | 1,066 | FP32 |
| AMP FP16 | 460.07 | 34.78 | 1,119.38 | 1,170 | FP32 |
| Corrected native FP16 | 464.69 | 34.43 | 905.18 | 974 | FP16 |

- **Failure and repeatability** — Unpatched native FP16 reproduced the Float/Half mismatch. A later repeat of corrected native FP16 took 463.95 ms at the same B and T. AMP and native FP16 had comparable latency at this shape. Native FP16 used less allocated and reserved VRAM. Their relative speed varied across the length grid.

## 2026-12-08 — Real windows and attention kernel selection

- **Sample** — Extracted both window sizes for 4,096 randomly sampled features (all 243 genomes represented) plus 120 features sampled for long and compound cases. The annotation read and extraction took 124.60 s and the tokenizer processed the two samples in 3.56 s and 5.77 s. The uniform samples had median/P95/P99 lengths of 240/467/655 tokens for Model 1 and 475/702/891 for Model 2. Two and three uniform examples exceeded 2,048 tokens. In the targeted sample, 29 and 36 examples exceeded 2,048, respectively. All benchmark DNA tokens were retained with benchmark-only segmentation. Each segment has up to 2,047 DNA tokens and a CLS token.
- **Measured attention probe** — B=16, T=512, with 15.0% padding in the masked probe. The values below come from the same probe that measured the eager baseline. Forced backend profiler events confirmed the actual execution path.

| Backend, native FP16 | No padding (ms) | With padding (ms) | Peak allocated (MiB) |
|---|---:|---:|---:|
| Corrected eager | 501.07 | 467.34 | 905.18 |
| SDPA Flash | 197.86 | unsupported | 353.18 |
| SDPA memory-efficient | 221.21 | 232.22 | 353.18 |
| SDPA cuDNN | 225.32 | 235.74 | 353.18 |
| SDPA math | 684.94 | 761.41 | 913.32 |

- **Numerical validation** — The selected Flash/memory-efficient policy passed the three synthetic and eight real-window comparisons with IEEE FP32. Across the eight real cases, worst relative L2 was 0.382%, worst MAE was 0.001702, worst absolute error was 0.029071 and minimum per-token cosine was 0.999913. Across all eleven comparisons the maximum relative L2 was 0.537% and minimum cosine was 0.999297. The two comparisons of the same sequence alone and inside a mixed padded batch also passed. FP32 SDPA math matched the FP32 eager reference on these cases. No downstream count model was run.
- **Decision** — Keep native FP16 with Flash on unpadded batches and memory-efficient SDPA when the key mask is needed on the RTX 4060. Keep corrected eager FP16 as the portable baseline. The forced-Flash-to-math fallback passed numerically, and math was slower than corrected eager. Packed Q/K/V incurred roughly 34 MiB more allocated memory and raised the retest latency from 197.71 to 230.45 ms without padding and from 221.83 to 240.46 ms with padding. This rules it out for the measured path.
- **T4 limitation** — The published worker uses Turing (SM 7.5). In reviewed PyTorch 2.14 source, Flash and cuDNN SDPA require at least SM 8.0 and the memory-efficient hardware and FP16 dtype gates allow SM 7.5. Verify the actual installed build and tensor layouts on the worker before relying on that path. No wall time on T4 has been measured. [PyTorch SDPA checks](https://raw.githubusercontent.com/pytorch/pytorch/v2.14.0/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp) · [NVIDIA compute capabilities](https://developer.nvidia.com/cuda/gpus)

## 2026-12-08 — Batch sweep on real token lengths

The selected SDPA mode completed all 35 configurations from B=4 to 64 over seven token bands. The corrected eager mode completed 18, and the memory preflight skipped three long configurations. There were no observed OOMs in this sweep. The table shows the smallest batch within 95% of the best observed throughput in each band, with reserved VRAM at most 80% of device capacity.

| Token interval | Selected batch | Chunks/s | Peak allocated (MiB) | Peak reserved (MiB) |
|---|---:|---:|---:|---:|
| ≤128 | 8 | 321.29 | 211 | 234 |
| 129–256 | 8 | 140.75 | 232 | 250 |
| 257–512 | 8 | 70.08 | 273 | 300 |
| 513–768 | 4 | 47.51 | 254 | 274 |
| 769–1,024 | 4 | 33.49 | 276 | 304 |
| 1,025–1,536 | 4 | 19.10 | 319 | 394 |
| 1,537–2,048 | 4 | 17.25 | 361 | 470 |

The upper bands use targeted real inputs and can contain repeat samples when the available pool is smaller than the measured batch. The maximum measured peak across the full SDPA sweep was 2,763 MiB allocated and 4,190 MiB reserved. Use the end-to-end runs to choose between the fixed and adaptive layout since this sweep only times the GPU forward pass.

## 2026-12-08 — End-to-end results and competition budget

### Run validation

The benchmark completed all seven code cells in order in a fresh IPython kernel. The run took 656.9 s and peaked at 2,471 MiB kernel RSS. The same pinned weights were used throughout.

The run verified packed byte sizes and unique window/chunk IDs. Chunk reconstruction, right-padding masks and preservation of IDs across the three batching plans were also checked at six token lengths. The reported results cover encoder inference on bounded samples.

### Measurements on the RTX 4060

Each uniform test used the same 384 distinct windows within each model and layout. The selected SDPA path ran twice per layout, alternating the order. Rates are sample size divided by the median elapsed time. The interval shown is the range of the two measured rates. The test includes tokenization, collation, H2D, GPU forward, cast and D2H, packed serialization, file/index synchronization and sequential read. Reads followed the writes and could hit the Linux page cache.

| Model | Layout | Padding | End-to-end rate (windows/s) | Repeat range (windows/s) | Peak allocated / reserved (MiB) |
|---|---|---:|---:|---:|---:|
| 1 | Random order, B=16 | 49.71% | 56.82 | 52.88–61.39 | 475 / 684 |
| 1 | Sorted length buckets, B=16 | 2.98% | 102.66 | 95.89–110.46 | 333 / 684 |
| 1 | Sorted length buckets, adaptive B | 1.51% | 98.57 | 97.53–99.63 | 272 / 684 |
| 2 | Random order, B=16 | 34.11% | 35.94 | 33.71–38.47 | 549 / 828 |
| 2 | Sorted length buckets, B=16 | 1.56% | 56.94 | 55.57–58.38 | 419 / 828 |
| 2 | Sorted length buckets, adaptive B | 0.58% | 56.39 | 54.09–58.90 | 273 / 828 |

Fixed B=16 after length sorting delivered the highest median rate for each model, at 1.81× and 1.58× the rate of unsorted B=16. The adaptive plan is a lower-allocation option with rate differences within the observed variation. The local sampled batches were predominantly padded and ran on memory-efficient SDPA. The corrected eager fallback with its own adaptive plan reached 64.54 and 26.89 windows/s in one pass each. The targeted 32-window tails used 47 and 40 chunks and achieved 12.81 and 15.54 windows/s with SDPA. The two targeted samples have different mixes of long lengths.

| Stage, fixed sorted B=16 | Model 1, seconds/384 | Model 2, seconds/384 |
|---|---:|---:|
| Tokenization | 0.267 | 0.504 |
| Batch planning and collation | 0.008 | 0.012 |
| H2D | 0.016 | 0.017 |
| GPU forward | 3.191 | 5.773 |
| FP16 cast and D2H | 0.047 | 0.073 |
| Pack and write | 0.090 | 0.244 |
| File/index synchronization | 0.104 | 0.094 |
| Sequential read and index check | 0.015 | 0.026 |
| Total elapsed | 3.740 | 6.744 |

The GPU forward accounted for about 85% of end-to-end time for each model. These two samples used 101.88 MB and 194.37 MB of packed embeddings. At GPU utilization of 80% or higher during the pipeline, the RTX 4060 was at 51–55 °C, with median power of 28.3 W and median SM clock of 1,065 MHz. Variation in clock, first-use overhead and file sync time limits comparisons of small layout differences.

### Full-volume estimates and decision

Scale the measured sorted B=16 rates to the EDA counts of unique windows. Storage extrapolates token lengths from the uniform annotation sample as a proxy for the unique sequence distribution. The interval is a bootstrap interval on that sample. It excludes systematic error from using this proxy and excludes padding, index overhead and filesystem overhead. Timing intervals report repeat variation and do not capture worker hardware, cache or sample-composition differences.

| Model | Unique windows | Forward only (min) | End to end (min) | Two-repeat range (min) | Plus historical extraction and model load (min) | Packed FP16 token cache (GB) |
|---|---:|---:|---:|---:|---:|---:|
| 1, 500 bp upstream + 100 bp downstream | 624,589 | 86.51 | 101.40 | 94.24–108.56 | 104.09 | 168.24 [165.67–170.97] |
| 2, 1,500 bp upstream + 500 bp downstream | 660,327 | 165.45 | 193.27 | 188.50–198.05 | 195.97 | 336.49 [333.90–339.20] |

The preparation scenario adds the earlier EDA's measured 160.96 s of extraction and hashing, plus the measured local model load. It excludes expression training and evaluation. Both forward-only estimates exceed the competition's shared 60-minute budget on the measured laptop. A 20-minute encoding allocation would require at least 520.5 and 550.3 windows/s for the full input sets, approximately 5.1× and 9.7× the observed end-to-end rates. At the observed rates, that allocation covers roughly 123,000 and 68,000 similar windows. A single 25-minute pass over roughly 72.9 million public Train-plus-eval rows would separately require about 48,600 observations/s before allowing time for evaluation. This is a throughput requirement rather than a training measurement.

Keep Model 1 / Approach 1 as the research priority with a bounded encoding budget for development. Base the first competitive submission on a budget that fits without a full on-worker Nucleotide Transformer pass. For the worker, first benchmark native FP16 memory-efficient SDPA and corrected eager as the fallback using the exact image and a short representative run. The T4 was not timed. AWS advertises 225 GB of instance NVMe for the instance type. Available writable space on the competition worker remains unknown. [AWS instance specifications](https://aws.amazon.com/ec2/instance-types/g4/) · [Competition runtime and packaging rules](https://raw.githubusercontent.com/x-datascience-datacamp/codabench_virtual_bacteria/main/pages/participate.md)

### Design selected after the benchmark

The initial design stores 16 fixed blocks per window, with six upstream blocks, eight CDS blocks and two downstream blocks. The concatenated mean and maximum produce 1,024 FP16 values per block. This corresponds to 32 KiB per distinct sequence and region geometry, or an estimated 4.09 decimal GB for 20% of the Model 1 unique-sequence count, before masks and index overhead. The benchmark above measured storage of token embeddings. The compressed pipeline and its runtime still need measurement.

The initial development target is a stratified 1% test followed by an assessment of scaling toward 20%. The cache is built during fit and extended for missing target windows during prediction. The Deep Sets fingerprint samples up to 512 encoded, authorized genes from observations received in fit. The shared attention pooling and projection remain trainable. Keep C as the scientific priority and track the equally weighted A/B/C competition score. Dependency approval, offline cache policy, archive size, writable storage and network access remain open. [Architecture notes](Fiche_architecture_ML_expression_genique_v13.pdf) · [Computational optimization notes](Fiche_optimisation_computationnelle_v2.pdf)
