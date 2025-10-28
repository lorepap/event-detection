"""Baseline anomaly detectors for comparison."""

from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM


LOGGER = logging.getLogger(__name__)


def _flatten_features(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns into single-level for model consumption."""
    flat = feature_df.copy()
    if isinstance(flat.columns, pd.MultiIndex):
        flat.columns = ["__".join(map(str, col)) for col in flat.columns]
    return flat.fillna(0.0)


def run_unsupervised_baselines(
    feature_df: pd.DataFrame,
    baselines: Sequence[str],
    contamination: float = 0.01,
) -> Dict[str, np.ndarray]:
    """Run unsupervised baselines and return anomaly score arrays."""
    results: dict[str, np.ndarray] = {}
    X = _flatten_features(feature_df).to_numpy()

    for name in baselines:
        if name == "isolation_forest":
            model = IsolationForest(contamination=contamination, random_state=1337)
            scores = -model.fit_predict(X)
        elif name == "one_class_svm":
            model = OneClassSVM(nu=contamination, kernel="rbf", gamma="scale")
            scores = -model.fit_predict(X)
        elif name == "lof":
            model = LocalOutlierFactor(n_neighbors=35, contamination=contamination, novelty=True)
            model.fit(X)
            scores = -model.decision_function(X)
        elif name == "copod":
            try:
                from pyod.models.copod import COPOD  # type: ignore

                model = COPOD()
                model.fit(X)
                scores = model.decision_scores_
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning("COPOD unavailable: %s", exc)
                continue
        elif name in {"lstm_vae", "omni_anomaly"}:
            LOGGER.warning("%s baseline is heavyweight; provide specialized implementation separately.", name)
            continue
        else:
            LOGGER.warning("Unknown unsupervised baseline: %s", name)
            continue
        results[name] = np.asarray(scores)
    return results


def run_supervised_baseline(
    feature_df: pd.DataFrame,
    labels: np.ndarray,
    model_name: str = "random_forest",
) -> Optional[RandomForestClassifier]:
    """Train a simple supervised baseline and return the fitted model."""
    X = _flatten_features(feature_df)
    if model_name == "random_forest":
        model = RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            class_weight="balanced",
            random_state=1337,
        )
    else:
        raise ValueError(f"Unsupported supervised baseline: {model_name}")

    model.fit(X, labels)
    preds = model.predict(X)
    score = f1_score(labels, preds)
    LOGGER.info("Supervised baseline %s training F1=%.3f", model_name, score)
    return model


def run_forecasting_baseline(series: pd.Series, model_type: str = "sarima") -> pd.Series:
    """Fit simple forecasting model and return residual-based anomaly score."""
    if model_type == "sarima":
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX  # type: ignore

            model = SARIMAX(series, order=(1, 0, 1), seasonal_order=(1, 1, 1, 144))
            fitted = model.fit(disp=False)
            resid = fitted.resid
            scores = np.abs(resid) / (resid.std() + 1e-6)
            return pd.Series(scores, index=series.index)
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.warning("SARIMA baseline failed: %s", exc)
            return pd.Series(np.zeros(len(series)), index=series.index)
    if model_type == "prophet":
        try:
            from prophet import Prophet  # type: ignore

            df = series.reset_index()
            df.columns = ["ds", "y"]
            model = Prophet(daily_seasonality=True, weekly_seasonality=True)
            model.fit(df)
            forecast = model.predict(df)
            resid = df["y"] - forecast["yhat"]
            scores = np.abs(resid) / (resid.std() + 1e-6)
            return pd.Series(scores.to_numpy(), index=series.index)
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.warning("Prophet baseline failed: %s", exc)
            return pd.Series(np.zeros(len(series)), index=series.index)
    raise ValueError(f"Unsupported forecasting baseline: {model_type}")

