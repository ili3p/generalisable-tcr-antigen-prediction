# FASTQ processing and TCR clone extraction

This pipeline processes paired-end FASTQ sequencing files, extracts TCR CDR3 sequences, applies quality-control filters and generates clone-level CSV files.

## Requirements

- Rust 1.88 or newer and Cargo
- Python 3
- pandas, PyArrow and tqdm
- Bash

## Installation

Compile the Rust executable:

```bash
cargo build --release --locked
```

Create the Python environment and install the dependencies:

```bash
uv venv
uv pip install pandas pyarrow tqdm
```

## Input data

Download all FASTQ files from [PRJEB76298](https://www.ebi.ac.uk/ena/browser/view/PRJEB76298).

Place the uncompressed FASTQ files in the `fastq_files/` directory. The expected filenames and forward/reverse read orientations are specified in `run_script.bash`.

## Running the pipeline

Run the FASTQ processing step:

```bash
bash run_script.bash
```

Extract clones and apply quality-control filters:

```bash
uv run python extract_cdr3_clones_with_qc.py
```

## Outputs

The generated CSV files are saved in `csvs/`, including:

- Individual sequencing-library processing results
- Individual library clone counts
- `input_clones.csv`
- `output_clones.csv` (this file contains the binder clones)
- `non_binder_clones.csv`
