# CESNET-TimeSeries24 (CTTS24) – Working Notes

These notes summarize the key takeaways from the CESNET-TimeSeries24 dataset paper (*Nature Scientific Data*, 2025) to ground implementation decisions across this project.

## Dataset Overview
- Multivariate time series derived from network flow telemetry captured at CESNET border routers.
- Entities correspond to granular network identifiers: individual IPs, /24 subnets, and institutional aggregations. Each entity has multiple synchronized metrics.
- Primary temporal resolution is 10 minutes; the dataset also provides hourly and daily aggregations derived from the 10-minute base series.
- Coverage spans multiple months and intentionally includes periods with diverse anomaly phenomena (point, contextual, collective, seasonal, and trend/drift anomalies).

## Metrics (Tables 1–2 in paper)
- Volumetric: flows, packets, bytes per aggregation interval with direction split (ingress/egress) and totals.
- Diversity: unique destination IP counts, ASNs, destination port counts.
- Protocol mix: TCP/UDP ratios, direction ratios, fraction of IPv6, ICMP share.
- Session attributes: average flow duration, retransmission proxies, average TTL, payload size statistics.
- Contextual flags: weekend indicator, Czech public holidays, manually curated high-traffic events.

## File Layout (per Zenodo record)
- `metrics/<entity_level>/` – CSV shards partitioned by entity id and time chunk; includes the 10-minute base aggregation.
- `metrics_hourly/` and `metrics_daily/` – materialized rollups aligned to the base 10-minute timestamps.
- `times/` – helper tables with canonical timestamp grids for each aggregation level and daylight saving annotations; use as the authoritative time index.
- `entities/` – lookup tables mapping numeric IDs to IPs, subnets, and institutional metadata.
- `weekends_and_holidays.csv` – country-specific weekend and holiday flags; referenced across all aggregations.
- `checksums.txt` – SHA256 digests for every archive member (verify post-download).

## Usage Notes (from paper checklist)
- Always align measurements to the canonical `times/` tables to avoid DST related drift.
- Expect gaps: outages and sensor hiccups produce missing 10-minute slices; retain NaNs for models that can reason about missingness or impute with documented strategies.
- Training protocol: begin training no earlier than the recommended start date in the paper to avoid burn-in with incomplete instrumentation.
- Respect chronology for validation/test splits; no shuffling across time.
- Record deployment assumptions: incident detection horizon, decision latency, and retraining cadence.
- Document any filtering, smoothing, or anomaly labeling heuristics applied downstream for reproducibility.

## Recommended Evaluation Practice
- Report F1 as the primary incident-level metric, supplemented by precision, recall, detection delay distribution, and coverage over monitored entities.
- Perform ablations on feature families (raw, deltas, seasonal residuals), graph construction (similarity metric, KNN degree), and community detection algorithm (Leiden vs. Louvain).
- Provide interpretable artifacts: per-incident dominant metrics, entity membership evolution, SHAP attributions for supervised validator.

## Download Checklist
1. Resolve the DOI from the paper to the active Zenodo record and log the resolved URL.
2. Fetch metadata via the Zenodo API to list all files and expected checksums.
3. Download into `data/cesnet/raw/ctts24/<version>/` maintaining directory hierarchy.
4. Verify SHA256 for every file using the provided checksum manifest.
5. Store a JSON manifest capturing download timestamp, byte counts, and hash verification status.

## Preprocessing Checklist
- Join metric shards with the canonical timestamp table and the weekend/holiday annotations.
- Standardize timestamps to UTC and enforce a continuous 10-minute grid; annotate missing slices explicitly.
- Preserve entity metadata for downstream interpretability (institution, location, role).
- Materialize curated subsets (e.g., 5k IPs) to `data/cesnet/processed/` for rapid experimentation while keeping config files that reproduce the selection.
