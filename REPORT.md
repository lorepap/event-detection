# Graph-Enhanced Incident Detection on CESNET-TimeSeries24

## Abstract
*(To be completed after final experiments. Summarize objectives, approach, and headline results including F1 gains over baselines and latency achievements.)*

## 1. Introduction & Dataset Description
- Motivation for graph-based unsupervised incident detection in high-volume network telemetry.
- Overview of CESNET-TimeSeries24 (CTTS24): entity granularity, temporal resolution, metric families, and anomaly diversity.
- Summary of dataset preparation workflow, adherence to usage notes (chronological splits, gap handling, weekend/holiday context).

## 2. Methodology
- Formal definition of the feature extraction pipeline: raw metrics, deltas, rolling statistics, STL seasonal residuals, robust normalization.
- Dynamic graph construction \( G_t = (V, E_t) \): cosine similarity over window \( W \), K-nearest neighbor sparsification, multiplex layers per metric family.
- Community anomaly scoring: modularity optimization via Leiden/Louvain, score formulations (mean z-score, edge density shift, spectral change).
- Temporal stitching of communities into incidents with persistence tracking and duration constraints.
- Complexity considerations to maintain ≤10 s latency for ~5k entities.

## 3. Supervised Incident Validation
- Feature vector \( \psi(C_t) \) capturing community descriptors (size, duration, dominant metrics, cohesion, temporal gradients).
- Classifier architecture (XGBoost with calibrated probabilities; logistic fallback) and training protocol with weak+human labels.
- Interpretability strategy: SHAP-based attribution of features, mapping back to entities and metrics.

## 4. Baselines
- Unsupervised detectors: Isolation Forest, One-Class SVM, LOF, COPOD, deep sequence models (LSTM-VAE, OmniAnomaly).
- Supervised comparators: Random Forest, Temporal CNN.
- Forecasting residual baseline: SARIMA / Prophet per metric with thresholded residuals.
- Configuration summary and computational cost for each baseline.

## 5. Experiments
- Chronological train/validation/test splits, evaluation horizon, and seed control.
- Hardware/software environment; latency benchmarking methodology (sliding 1-hour window, 5k entities).
- Ablation studies: graph similarity choices, community detection algorithm, feature groups, contextual flags.
- Data preprocessing variants (imputation strategies, gap tolerance).

## 6. Results
- Primary metrics table (F1, precision, recall, detection delay, coverage) comparing graph-based detector vs. baselines.
- Incident case studies with timelines, community heatmaps, and root-cause narratives.
- SHAP summaries for validator, latency distribution plots, sensitivity analyses.
- Discussion of limitations, failure modes, and planned mitigation.

## 7. Discussion & Future Work
- Operational considerations for deployment (resource usage, retraining schedule, integration with SOC workflows).
- Opportunities for online/incremental graph updates, streaming inference, and automated feedback loops.
- Extension ideas: REST API, dashboard, cross-domain transfer, unsupervised pre-training.

## References
- CESNET-TimeSeries24 dataset paper (*Nature Scientific Data*, 2025) and additional related work (to be enumerated).

