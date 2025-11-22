# CESNET-TimeSeries24 Incident Detection Pipeline

This repository contains a modular machine-learning toolkit for detecting, validating, and explaining network incidents in the CESNET-TimeSeries24 (CTTS24) dataset. The system combines graph-based unsupervised community detection with a supervised validation layer, baseline detectors, reproducible experimentation utilities, and reporting assets.

## Project Structure

- `datasets/cesnet/` – CTTS24 dataset download (`download.py`) and preparation (`prepare.py`) scripts.
- `datasets/ioda/` – IODA outage API client (`api.py`) and downloader (`download.py`).
- `cesnet/` – core Python package:
  - `io.py`, `preprocess.py`, `features.py` for data ingestion and feature engineering.
  - `graphs.py`, `unsupervised.py` for dynamic graph building and community-based detection.
  - `supervised.py`, `baselines.py`, `eval.py`, `viz.py` for validation, baselines, evaluation, and visualization.
- `experiments/` – configuration YAMLs and `run.py` orchestrator for end-to-end runs.
- `tests/` – unit and smoke tests.
- `reports/` – paper notes, figure/table stubs, and publication-ready `REPORT.md`.
- `notebooks/` – Jupyter notebook for exploratory analysis (`cesnet_eda.ipynb`).
- `repro.sh` – one-command pipeline driver (download → prepare → run experiment).

## Requirements

- Python 3.10 or newer (project ships a `pyproject.toml`).
- For full functionality: internet access to download CTTS24 from Zenodo and optional extras (XGBoost, Prophet, SHAP, PyOD, etc.).
- Recommended to create a virtual environment (`python3.10 -m venv .env`).

## Installation

```bash
# Clone the repository
git clone <your-fork-or-repo-url>
cd cesnet-time-series24

# Create and activate a virtual environment (optional but recommended)
python3.10 -m venv .env
source .env/bin/activate

# Install project (with extras for optional models)
pip install --upgrade pip
pip install '.[extras]'

# Install testing tools
pip install pytest
```

## Dataset Download & Preparation

The CTTS24 dataset is hosted on Zenodo. Use the provided scripts to download and prepare the data.

### Single-step Repro Run

```bash
# Environment variable CTTS24_DOI is optional; defaults to the latest DOI.
CTTS24_DOI=10.5281/zenodo.13382427 ./repro.sh
```

`repro.sh` will:
1. Download the dataset with checksum verification (if `CTTS24_DOI` is set).
2. Prepare processed Parquet files (feature engineering, gap handling).
3. Execute the full experiment pipeline and write outputs under `reports/`.

### Manual Control

```bash
# Download raw data (under data/cesnet/raw/ctts24/)
python datasets/cesnet/download.py --doi 10.5281/zenodo.13382427

# Prepare dataset (creates data/cesnet/processed/*)
python datasets/cesnet/prepare.py --aggregation 10min --entity-level ip

```

## IODA Outage Data

Use the IODA integration to fetch labelled outage events and associated signals via the public API.

```bash
# List available datasources (prints JSON to stdout)
python datasets/ioda/download.py datasources

# Fetch raw signals for multiple datasources over a time window
python datasets/ioda/download.py signals-raw country US 2024-01-01 2024-01-02 \
  --output-dir data/ioda/raw

# Fetch event-aligned signals (optional event IDs can be supplied with --event-id)
python datasets/ioda/download.py signals-events country US 2024-01-01 2024-01-02 \
  --output-dir data/ioda/raw

# Download outage event metadata for the same window
python datasets/ioda/download.py events 2024-01-01 2024-01-02 \
  --entity-type country --entity-code US --output-dir data/ioda/raw/outages

# Summarise outages for an ASN
python datasets/ioda/download.py summary 2024-01-01 2024-01-02 \
  --entity-type asn --entity-code 3356 --output-dir data/ioda/raw/outages

# Build per-ASN modelling tables (signals + event labels)
python datasets/ioda/prepare.py 2024-01-01 2024-01-07 --output-root data/ioda/processed
```

Signals are written beneath `data/ioda/raw/signals/` (separated into `raw/` and `events/` directories) while outage metadata is collected under `data/ioda/raw/outages/`.


```bash
# Run experiment with default config
python experiments/run.py --config experiments/configs/default.yaml
```

## Running Tests

```bash
source .env/bin/activate
pytest
```

Tests cover feature generation, graph construction, community detection, supervised validation, evaluation utilities, and a smoke end-to-end run using synthetic data.

## Experiment Outputs

Running `experiments/run.py` or `repro.sh` produces:

- Processed metrics/features in `data/cesnet/processed/`.
- Incident manifests (`reports/tables/incidents.csv` or JSON).
- Figures (PR curves, latency histograms, SHAP summaries) in `reports/figures/`.
- Run manifest summarizing metrics and artifacts (`data/cesnet/processed/run_manifest.json`).

## Configuration & Customization

- Modify parameters in `experiments/configs/*.yaml` to adjust dataset selection, feature sets, graph construction parameters, weights, baseline choices, etc.
- The `PipelineConfig` dataclass (in `cesnet/config.py`) documents available options.
- For reproducibility, seeds are controlled via configuration (default `seed: 1337`).

## Reporting

- `REPORT.md` outlines the scientific report structure (abstract, methodology, results, etc.).
- `reports/notes_paper.md` summarizes the CTTS24 dataset paper and usage notes.
- Generated figures/tables can be linked directly in the report when experiments are complete.

## Development Tips

- Use `notebooks/cesnet_eda.ipynb` to explore processed data (requires Jupyter).
- Apply `pytest -k <pattern>` for targeted tests during development.
- For large downloads, ensure sufficient disk space; archives can be tens of GB.
- The downloader auto-extracts archives and retries on transient HTTP errors; see `datasets/cesnet/download.py` for options.

## License & Citation

- Cite the CTTS24 dataset paper when publishing results: *CESNET-TimeSeries24: Time Series Dataset for Network Traffic Anomaly Detection and Forecasting* (Nature Scientific Data, 2025).
- Adapt license and citation details as appropriate for your project.

Happy experimenting!
