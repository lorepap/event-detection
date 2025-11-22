### 2. Notebooks
Jupyter notebooks for exploratory analysis and visualization.

### 3. Reports
A technical report in Markdown (`REPORT.md`), following a scientific paper structure:
- Abstract, Introduction, Dataset, Methodology, Results, Discussion.

---

## ⚙️ Constraints & Design Principles
- Target near real-time inference (≤ 10 s latency per detection batch).
- Ensure interpretability (root-cause via graph structure & SHAP).
- Modular, extensible, and readable code.
- Handle missing data gracefully.
- Deterministic seeds for reproducibility.

---

## 🧠 High-Level Architecture

### A. Dataset Access & Preparation
- **Downloader:** Fetch CTTS24 from Zenodo (use DOI in paper). Verify checksums.
- **Preprocessor:** Load metrics, join with `times/` and `weekends_and_holidays.csv`.
- Standardize timestamps (UTC), fix gaps, mark NaNs.

### B. Feature Engineering
- Compute rolling windows, deltas, percent change, z-scores.
- Extract seasonal residuals (STL decomposition).
- Add contextual flags (weekends, holidays).

### C. Graph Construction
- Nodes: entities (IPs, subnets, or institutions).
- Edges: similarity or correlation between feature vectors.
- Edge weights: cosine similarity, Pearson correlation, or Granger causality.
- Optionally, multiplex graphs (one layer per metric type).

### D. Unsupervised Community-based Detection
1. Build temporal graphs \( G_t = (V, E_t) \).
2. Detect communities using **Leiden** or **Louvain** algorithm.
3. Score each community using:
   \[
   S(C_t) = \frac{1}{|C_t|}\sum_{v \in C_t} z_v(t)
   \]
   where \( z_v(t) \) is the standardized deviation.
4. Aggregate community scores over time → incident candidates.

### E. Supervised Incident Validation
- Train a classifier (e.g., **XGBoost**) to validate incident candidates.
- Features: community-level metrics, duration, entity count, dominant feature deltas.
- Labels: weak or human-curated anomalies.

### F. Baselines
Implement and compare:
- **Unsupervised:** IsolationForest, One-Class SVM, LOF, COPOD, LSTM-VAE, OmniAnomaly.
- **Supervised:** RandomForest, Temporal CNN.
- **Forecasting residual:** SARIMA, Prophet.

### G. Evaluation
- Primary metric: **F1 score**.
- Additional: Precision, Recall, Detection Delay, Coverage.
- Ablations: with/without graphs, per-community algorithm, feature groups.
- Visualization: PR curves, heatmaps, SHAP plots, latency charts.

### H. Testing & CI
- Unit tests for all components.
- End-to-end smoke test (runs under 60 s).
- PEP8 compliance.

---

## 🧮 Mathematical Summary
- Graph similarity function:
  \[
  s_{ij}(t) = \cos(\phi_i(t), \phi_j(t))
  \]
- Modularity objective:
  \[
  Q = \frac{1}{2m} \sum_{ij} \left[ A_{ij} - \frac{k_i k_j}{2m} \right] \delta(c_i, c_j)
  \]
- Incident scoring:
  \[
  \text{AnomalyScore}(C_t) = \Delta_\text{density}(C_t, t) + \lambda \cdot \Delta_\text{mean}(z_C)
  \]
- Validator loss:
  \[
  L = -\sum_i y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i)
  \]

---

## 🧪 Experiments & Evaluation Flow
1. **Train/validation/test** split by time.
2. Run graph-based unsupervised detector.
3. Apply supervised validator.
4. Compare against baselines.
5. Report F1 scores, PR curves, confusion matrices.

---

## 🧰 Implementation Plan (Step-by-Step)

| Step | Description |
|------|--------------|
| 1 | Summarize CESNET paper into `reports/notes_paper.md`. |
| 2 | Write `datasets/cesnet/download.py` to fetch and verify dataset. |
| 3 | Write `data/prepare_cesnet.py` for preprocessing and feature extraction. |
| 4 | Build `graphs.py` to create dynamic/multiplex graphs. |
| 5 | Implement unsupervised detector (`unsupervised.py`). |
| 6 | Implement supervised validator (`supervised.py`). |
| 7 | Add baselines (`baselines.py`). |
| 8 | Write `eval.py` for metrics and PR/F1. |
| 9 | Add `viz.py` for plots (PR, SHAP, timelines). |
| 10 | Write `REPORT.md` summarizing methodology & results. |

---

## 🧾 Report Guidelines (REPORT.md)
**Sections:**
1. **Abstract**
2. **Introduction & Dataset Description**
3. **Methodology**
4. **Graph Construction & Algorithms**
5. **Experiments**
6. **Results**
7. **Discussion & Future Work**

Include:
- Equations for each model.
- Comparisons with baselines.
- Figures (time series, community structures, PR curves).
- Latency and interpretability discussion.

---

## ✅ Acceptance Criteria
- End-to-end run produces incident detections and evaluation plots.
- F1 > baseline models on validation.
- Incident explanations are interpretable.
- Reproducible experiments (config + seed).
- Code passes all tests.

---

## 🚀 Nice-to-Haves
- Online/incremental mode for streaming data.
- REST API for real-time inference.
- Lightweight dashboard (Plotly / Streamlit).
- CSV/Parquet export of detected incidents with provenance.

---

**Reference:**  
CESNET-TimeSeries24 (CTTS24) — _A dataset of time series from network flow data for traffic modeling and anomaly detection_, Nature Scientific Data, 2025.  [oai_citation:1‡s41597-025-04603-x.pdf](sediment://file_00000000d46861f78afec310b25fb92d)
