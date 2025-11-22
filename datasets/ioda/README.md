# IODA Data Utilities

The scripts in this directory wrap the IODA v2 API so we can download raw signals, event-aligned signals, and labelled outage metadata for downstream modelling.

## Prerequisites

* Python 3.10+
* Project dependencies installed (from the repository root):

  ```bash
  pip install -e .    # or pip install -r requirements.txt if you maintain one
  ```

## Running the unit tests

The API client has a lightweight test suite that stubs HTTP requests. From the repository root run:

```bash
pytest tests/test_ioda.py
```

## Collecting data

All commands below are executed from the repository root and default to storing artefacts beneath `data/ioda/raw/`.

1. **Inspect available datasources**

   ```bash
   python datasets/ioda/download.py datasources
   ```

   This prints metadata for each datasource exposed by IODA.

2. **Download raw signals for an entity**

   ```bash
  python datasets/ioda/download.py signals-raw country US 2024-01-01 2024-01-02 \
    --output-dir data/ioda/raw
   ```

   Outputs land in `data/ioda/raw/signals/raw/<entityType>/<entityCode>/`.

3. **Download event-aligned signals (and optionally restrict to specific event IDs)**

   ```bash
python datasets/ioda/download.py signals-events country US 2024-01-01 2024-01-02 \
     --output-dir data/ioda/raw
   ```

   Event signal payloads are stored under `data/ioda/raw/signals/events/<entityType>/<entityCode>/`.

4. **Fetch outage events for a time window**

   ```bash
 python datasets/ioda/download.py events 2024-01-01 2024-01-02 \
      --entity-type country --entity-code US --output-dir data/ioda/raw/outages
   ```

   The resulting JSON file contains the labelled events that can be correlated with the signals collected above.

5. **Fetch outage summary for the same window**

   ```bash
  python datasets/ioda/download.py summary 2024-01-01 2024-01-02 \
      --entity-type asn --entity-code 3356 --output-dir data/ioda/raw/outages
   ```

   Summary payloads merge overlapping datasource detections into an entity-level view with combined scores.

You can combine these commands to materialise both the full set of signals (labelled and unlabelled) and the subset tied explicitly to outages over the same time interval.

> **Tip:** If you omit `--datasource`, the downloader enumerates **all** available datasources automatically. Dates may be supplied as plain `YYYY-MM-DD` strings; the CLI interprets them as midnight UTC for convenience.

## Building per-ASN datasets

Use `datasets/ioda/prepare.py` to assemble modelling-ready tables:

```bash
python datasets/ioda/prepare.py 2024-01-01 2024-01-07 --output-root data/ioda/processed
```

This command creates (for each ASN with an outage in the window) a directory `data/ioda/processed/<from>_<until>/asn_<code>/` containing:

- `signals.parquet` – continuous multivariate time series (one column per datasource).
- `signals_with_labels.parquet` – the same series plus:
  - `alert_ids` / `alert_sources`: datasource-level alerts returned by `outages/events`.
  - `event_ids` / `event_sources`: merged outage identifiers built from overlapping alerts (macro events).
- `signals_events.parquet` – rows where a macro event is active.
- `events.json` – metadata summarising individual datasource alerts.
- `macro_events.json` – aggregated outage events with start/end times and contributing datasources.

Pass `--asn <code>` to restrict processing to specific ASNs, `--timebin` to resample signals at a different cadence, and `--country` if you need to target a country other than the default `US`.

To quickly inspect the output for a given ASN without Jupyter, run the helper script:

```bash
python notebooks/ioda_sample.py 2024-01-01T00-00-00Z__2024-01-07T00-00-00Z asn_12374
```

This plots a few signal columns and prints the associated event labels.
