# Beyond Better Models: Barriers and a Path Forward in Generalisable TCR--Antigen Specificity Prediction

This repository contains analysis code, datasets, evaluation scripts, precomputed evaluation results and figure-generation scripts accompanying the manuscript *Beyond Better Models: Barriers and a Path Forward in Generalisable TCR--Antigen Specificity Prediction*.

## Requirements

- Python 3.11.12
- Rust 1.88 or newer and Cargo (only for FASTQ processing)
- Bash and a Linux environment (recommended for FASTQ processing and TCR distance evaluations)
- Internet access for retrieving VDJdb publication years from PubMed

### Python environment

The main analysis and figure-generation scripts were run using Python 3.11.12.

Create a virtual environment using [uv](https://docs.astral.sh/uv/):

```bash
uv python install 3.11.12
uv venv --python 3.11.12
source .venv/bin/activate
```

Install the version-pinned Python dependencies:

```bash
uv pip install \
    certifi==2026.11.20 \
    charset-normalizer==3.5.3 \
    contourpy==1.3.3 \
    cycler==0.12.1 \
    fonttools==4.63.0 \
    idna==3.20 \
    joblib==1.5.3 \
    kiwisolver==1.5.0 \
    matplotlib==3.11.1 \
    narwhals==2.24.0 \
    numpy==2.4.6 \
    packaging==26.2 \
    pandas==3.0.3 \
    pillow==12.3.0 \
    pyarrow==26.0.1 \
    pyparsing==3.3.2 \
    python-dateutil==2.9.0.post0 \
    requests==2.34.2 \
    scikit-learn==1.9.0 \
    scipy==1.17.1 \
    seaborn==0.13.2 \
    six==1.17.0 \
    threadpoolctl==3.6.0 \
    urllib3==2.8.0
```

These package versions correspond to the original analysis and
figure-generation environment, as recorded using `uv pip freeze`.

The installed Python version and package versions can be checked using:

```bash
python --version
uv pip freeze
```

### Additional Python dependencies

The FASTQ post-processing script additionally requires `tqdm`:

```bash
uv pip install tqdm
```

Recomputing the NY-ESO-1 evaluation results requires additional
method-specific dependencies:

| Evaluation method | Additional Python packages |
|---|---|
| SCEPTR | `sceptr`, `tidytcells`, `torch`, `tqdm` |
| TCRdist3 | `tcrdist3`, `torch`, `tqdm` |
| CDR3 edit distance | `editdistance`, `torch`, `tqdm` |

These packages are not included in the version-pinned environment
above. Their exact versions have not been recorded here.

Separate virtual environments are recommended for the individual
evaluation methods to avoid potential dependency conflicts.

Refer to the respective software documentation for installation
instructions and hardware-specific requirements:

- [SCEPTR](https://github.com/andim/SEPTR)
- [TCRdist3](https://github.com/kmayerb/tcrdist3)
- [PyTorch](https://pytorch.org/)
- [tidytcells](https://github.com/yutanagano/tidytcells)
- [editdistance](https://pypi.org/project/editdistance/)

The method-specific dependencies are not required to regenerate
the figures from the included precomputed evaluation results.

The commands below assume that the appropriate Python environment
is activated and the working directory is the repository root,
unless otherwise specified.

## Repository structure

```text
.
├── data-stats/
│   ├── datasets/
│   ├── process_data.py
│   ├── process_data_y21.py
│   ├── process_data_vdjdb.py
│   ├── generate_charts.py
│   ├── generate_charts_y21.py
│   └── generate_charts_vdjdb.py
├── ny_eso_methods/
│   ├── eval-sceptr.py
│   ├── eval-tcrdist3.py
│   └── eval-edit_distance0.py
├── ny_eso_results/
├── process_phage_display_fastq_files/
│   ├── Cargo.toml
│   ├── Cargo.lock
│   ├── README.md
│   ├── run_script.bash
│   ├── extract_cdr3_clones_with_qc.py
│   └── src/
│       └── main.rs
├── eval_metrics.py
├── generate_auc_barsplots.py
├── q_score.py
├── q_score_demo_data.csv.xz
├── README.md
└── LICENSE
```

- `data-stats/`: IEDB and VDJdb dataset statistics and
  corresponding figure-generation scripts.
- `ny_eso_methods/`: scripts for evaluating TCR similarity
  methods using NY-ESO-1-specific TCRs.
- `ny_eso_results/`: precomputed NY-ESO-1 evaluation results.
- `process_phage_display_fastq_files/`: FASTQ processing,
  CDR3 clone extraction and quality control.
- `eval_metrics.py`: illustrative ranking scenarios comparing
  evaluation metrics.
- `generate_auc_barsplots.py`: NY-ESO-1 evaluation figure.
- `q_score.py`: Q-score implementation and demonstration.

## Dataset statistics

The compressed IEDB receptor and reference exports and VDJdb
snapshot are provided in `data-stats/datasets/`.
No manual decompression is required.

### Full IEDB dataset

```bash
cd data-stats
python process_data.py
python generate_charts.py
cd ..
```

The generated statistics and figures are saved in:

```text
data-stats/main/
```

### IEDB records from 2021 onwards

```bash
cd data-stats
python process_data_y21.py
python generate_charts_y21.py
cd ..
```

The generated statistics and figures are saved in:

```text
data-stats/y21/
```

### VDJdb human TCR records

```bash
cd data-stats
python process_data_vdjdb.py
python generate_charts_vdjdb.py
cd ..
```

The generated statistics and figures are saved in:

```text
data-stats/vdjdb/
```

Each processing script generates the CSV files required by its
corresponding plotting script.

Each plotting script exports:

```text
iedb_data_skewness.pdf
iedb_data_skewness.png
```

VDJdb publication years are retrieved using the public NCBI
PubMed E-utilities API. This step requires an internet connection
and may be affected by subsequent updates to PubMed metadata.

## Evaluation metrics

The `eval_metrics.py` script generates illustrative ranked
binary-label scenarios comparing:

- Area under the receiver operating characteristic curve
  (ROC AUC).
- McClish-standardised partial AUC at a maximum false-positive
  rate of 0.10 (pAUC@0.10).
- Enrichment factor at rank 100 (EF@100).

Run:

```bash
python eval_metrics.py
```

The generated figures are:

```text
auc_ef.jpg
auc_ef.pdf
pauc010_ef.jpg
pauc010_ef.pdf
```

The AUC scenarios contain 100 positive and 100 negative
observations.

The partial AUC scenarios contain 100 positive and 500 negative
observations. The first 200 ranked observations are visualised,
while the evaluation metrics are calculated using the complete
ranking.

Fixed random seeds are used to reproduce the illustrative
ranking scenarios.

## NY-ESO-1 evaluation

The NY-ESO-1 analysis compares three TCR similarity methods:

- SCEPTR
- TCRdist3
- CDR3 edit distance

The evaluation considers three groups:

1. All known NY-ESO-1 binders and VDJdb TCRs with no known
   NY-ESO-1 binding.
2. MutScan binders and MutScan non-binders.
3. MutScan binders compared with independently reported
   NY-ESO-1 binders and MutScan non-binders.

### Regenerating the figure from precomputed results

The precomputed evaluation results are provided in
`ny_eso_results/`:

```text
ny_eso_results/
├── sceptr_group1.csv.xz
├── sceptr_group2.csv.xz
├── sceptr_group3.csv.xz
├── tcrdist_group1.csv.xz
├── tcrdist_group2.csv.xz
├── tcrdist_group3.csv.xz
├── ed0_group1.csv.xz
├── ed0_group2.csv.xz
└── ed0_group3.csv.xz
```

Generate the figure using:

```bash
python generate_auc_barsplots.py
```

The script calculates the mean AUC for each evaluation method
and group and exports:

```text
auc_eval_groups.pdf
auc_eval_groups.png
```

The original model inference and distance-calculation software
is not required to regenerate this figure from the precomputed
results.

### Recomputing the evaluation results

The original evaluation scripts are provided in
`ny_eso_methods/`:

```text
eval-sceptr.py
eval-tcrdist3.py
eval-edit_distance0.py
```

The scripts require the following processed input datasets,
located in the repository root:

```text
vdjdb_full_df.csv
binder_clones.csv
non_binder_clones.csv
```

These processed datasets must contain the TCR sequence,
gene annotation and metadata columns required by the
corresponding evaluation scripts.

The VDJdb input additionally requires the `reference.id`
and `cluster` columns used to construct the evaluation groups.

The processed evaluation inputs are distinct from the raw
database exports provided in `data-stats/datasets/`.

Install the method-specific dependencies described in the
Requirements section before running the evaluations.

#### SCEPTR

Activate the Python environment containing SCEPTR and its
dependencies, then run:

```bash
cd ny_eso_methods
mkdir -p results
python eval-sceptr.py
cd ..
```

#### TCRdist3

Activate the Python environment containing TCRdist3 and its
dependencies, then run:

```bash
cd ny_eso_methods
mkdir -p results
python eval-tcrdist3.py
cd ..
```

TCRdist3 uses the `alphabeta_gammadelta_db.tsv` reference
database distributed with the corresponding software.

#### CDR3 edit distance

Activate the Python environment containing `editdistance`
and its dependencies, then run:

```bash
cd ny_eso_methods
mkdir -p results
python eval-edit_distance0.py
cd ..
```

TCRs are deduplicated using all six CDR sequences. The
edit-distance evaluation uses the sum of the Levenshtein
distances between the alpha- and beta-chain CDR3 sequences.

### Evaluation configuration

Each evaluation script performs 100 trials with a maximum
subsample size of 10,000 TCRs.

The default random seed is 139. An alternative seed can be
specified through the `SEED` environment variable:

```bash
SEED=139 python eval-sceptr.py
SEED=139 python eval-tcrdist3.py
SEED=139 python eval-edit_distance0.py
```

Run these commands from `ny_eso_methods/` using the appropriate
method-specific Python environment.

The evaluations involve large pairwise distance matrices and
may require substantial computational resources, memory and
execution time.

The TCRdist3 and edit-distance implementations use
multiprocessing. The SCEPTR implementation may benefit from
GPU acceleration, depending on the installed software and
hardware configuration.

### Evaluation outputs

The recomputed results are saved in:

```text
ny_eso_methods/results/
├── sceptr_group1.csv
├── sceptr_group2.csv
├── sceptr_group3.csv
├── tcrdist_group1.csv
├── tcrdist_group2.csv
├── tcrdist_group3.csv
├── ed0_group1.csv
├── ed0_group2.csv
└── ed0_group3.csv
```

Each CSV file contains the AUC values from the individual
evaluation trials.

The figure-generation script expects compressed `.csv.xz`
files in `ny_eso_results/`.

To generate the figure using recomputed results without
overwriting the included precomputed results, run the
following commands from the repository root:

```bash
mkdir -p ny_eso_results_recomputed

for file in ny_eso_methods/results/*.csv; do
    xz -c "$file" > "ny_eso_results_recomputed/$(basename "$file").xz"
done
```

Activate the main analysis environment and generate the figure:

```bash
python -c "from generate_auc_barsplots import plot_auc100_single_bar_chart; plot_auc100_single_bar_chart(results_dir='ny_eso_results_recomputed', output_filename='auc_eval_groups_recomputed')"
```

This exports:

```text
auc_eval_groups_recomputed.pdf
auc_eval_groups_recomputed.png
```

## Q-score

The Q-score implementation is provided in `q_score.py`.

The function accepts a pairwise distance matrix and a
corresponding array of group labels.

The default parameters are:

- `k=10`: nearest-neighbour rank used to quantify
  within-group cohesion.
- `h=0.05`: quantile of between-group pairwise distances
  used to quantify separation.

Groups containing fewer than `k + 1` observations are
excluded from the overall mean score. Groups without
observations from other groups are also excluded.

If the between-group distance quantile is zero, the
corresponding group score is defined as zero.

### Demonstration

Run the included demonstration using Euclidean distances
between the supplied two-dimensional coordinates:

```bash
python q_score.py
```

The demonstration dataset is provided in:

```text
q_score_demo_data.csv.xz
```

The script prints the overall Q-score and the individual
epitope-group scores.

### Using Q-score with other datasets

```python
from q_score import q_score

mean_score, group_scores = q_score(
    distance_matrix,
    labels,
    k=10,
    h=0.05,
)
```

The distance matrix should be a square matrix containing
pairwise distances between observations, with a zero diagonal.
The labels must correspond to the rows and columns of the
distance matrix in the same order.

## Phage-display FASTQ processing

The Rust program processes paired-end FASTQ files.
The accompanying Python script extracts CDR3 clones and
applies quality-control filters.

See the [FASTQ processing README](process_phage_display_fastq_files/README.md)
for input data accessions and expected filenames.

Raw FASTQ files are not included in this repository.

### Compilation

Rust 1.88 or newer and Cargo are required.

Compile the Rust program using:

```bash
cd process_phage_display_fastq_files
cargo build --release --locked
```

The Rust dependency versions are recorded in `Cargo.lock`.

The compiled executable is generated in:

```text
target/release/read_fastq
```

### FASTQ processing and clone extraction

After preparing the input files as described in the FASTQ
processing README, run:

```bash
bash run_script.bash
python extract_cdr3_clones_with_qc.py
cd ..
```

The Python post-processing script requires `pandas`,
`pyarrow` and `tqdm`.

The generated CSV files are stored in:

```text
process_phage_display_fastq_files/csvs/
```

These include:

```text
input_clones.csv
output_clones.csv
non_binder_clones.csv
```

The `output_clones.csv` file contains the extracted binder
clones.

Additional sequence annotation and dataset preparation may
be required to produce the processed input tables expected
by the NY-ESO-1 evaluation scripts.

## Data sources

- [Immune Epitope Database (IEDB)](https://www.iedb.org/)
- [VDJdb](https://vdjdb.cdr3.net/), snapshot dated 2026-06-03
- [NCBI PubMed](https://pubmed.ncbi.nlm.nih.gov/) for VDJdb
  reference publication years
- European Nucleotide Archive phage-display sequencing data:
  - [PRJEB76298](https://www.ebi.ac.uk/ena/browser/view/PRJEB76298)

Third-party datasets remain subject to their respective
source terms and attribution requirements.

## Reproducibility

The included database snapshots and precomputed evaluation
results allow the corresponding analyses and figures to
be regenerated.

The main analysis and figure-generation environment uses
Python 3.11.12 with the exact package versions listed in
the Requirements section.

Additional dependencies required for the individual
NY-ESO-1 evaluation methods and FASTQ post-processing are
documented separately.

The evaluation scripts use a default random seed of 139,
and the illustrative ranking scenarios use fixed random
seeds.

Rust dependency versions are recorded in `Cargo.lock`.

Recomputed evaluation results may vary with dependency
versions, hardware, numerical precision and the processed
input datasets.

Figure rendering may vary with installed fonts, operating
systems and software versions. PDF files may also contain
creation timestamps, meaning that visually identical
figures can have different file checksums.

The VDJdb publication-year analysis retrieves metadata
from PubMed. Consequently, its results may be affected by
subsequent changes to the external database.

## Licence

The repository code is distributed under the terms in
[LICENSE](LICENSE).

Copyright 2026, University of Oxford.
