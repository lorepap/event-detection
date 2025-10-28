"""Supervised validator for incident candidates."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .unsupervised import Incident


LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class ValidatorResult:
    incident_id: str
    probability: float
    label: Optional[int] = None


class IncidentValidator:
    """Trainable classifier that validates incident candidates."""

    def __init__(
        self,
        model: str = "xgboost",
        max_depth: int = 6,
        learning_rate: float = 0.1,
        n_estimators: int = 300,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        class_weight: Optional[str] = "balanced",
        calibration: bool = True,
        shap_background_samples: int = 256,
        random_state: int = 1337,
    ) -> None:
        self.model_name = model
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.class_weight = class_weight
        self.calibration = calibration
        self.shap_background_samples = shap_background_samples
        self.random_state = random_state
        self.model = self._initialize_model()
        self.calibrated_model: Optional[CalibratedClassifierCV] = None

    def _initialize_model(self):
        """Instantiate the requested model, falling back gracefully."""
        if self.model_name == "xgboost":
            try:
                from xgboost import XGBClassifier  # type: ignore

                return XGBClassifier(
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    n_estimators=self.n_estimators,
                    subsample=self.subsample,
                    colsample_bytree=self.colsample_bytree,
                    objective="binary:logistic",
                    eval_metric="logloss",
                    random_state=self.random_state,
                )
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning("XGBoost unavailable (%s); falling back to GradientBoostingClassifier.", exc)
                return GradientBoostingClassifier(random_state=self.random_state)
        if self.model_name == "xgbrf":
            try:
                from xgboost import XGBRFClassifier  # type: ignore

                return XGBRFClassifier(
                    max_depth=self.max_depth,
                    learning_rate=self.learning_rate,
                    n_estimators=self.n_estimators,
                    subsample=self.subsample,
                    colsample_bytree=self.colsample_bytree,
                    random_state=self.random_state,
                )
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.warning("XGBRF unavailable (%s); using RandomForest.", exc)
                return RandomForestClassifier(
                    n_estimators=500,
                    max_depth=self.max_depth,
                    class_weight=self.class_weight,
                    random_state=self.random_state,
                )
        if self.model_name == "logistic":
            return LogisticRegression(
                max_iter=1000,
                class_weight=self.class_weight,
                solver="lbfgs",
                random_state=self.random_state,
            )
        if self.model_name == "random_forest":
            return RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                class_weight=self.class_weight,
                random_state=self.random_state,
            )
        raise ValueError(f"Unsupported validator model: {self.model_name}")

    def prepare_features(self, incidents: Sequence[Incident]) -> pd.DataFrame:
        """Convert incidents into a tabular feature set."""
        records = []
        for incident in incidents:
            scores = [s.score for s in incident.scores]
            zscores = [s.zscore_component for s in incident.scores]
            densities = [s.density_component for s in incident.scores]
            spectral = [s.spectral_component for s in incident.scores]
            dominant_metrics = list({metric for s in incident.scores for metric in s.dominant_metrics})
            record = {
                "incident_id": incident.incident_id,
                "duration": incident.duration,
                "member_count": len(incident.members),
                "score_mean": float(np.mean(scores) if scores else 0.0),
                "score_max": float(np.max(scores) if scores else 0.0),
                "score_std": float(np.std(scores) if scores else 0.0),
                "zscore_mean": float(np.mean(zscores) if zscores else 0.0),
                "density_mean": float(np.mean(densities) if densities else 0.0),
                "spectral_mean": float(np.mean(spectral) if spectral else 0.0),
                "metric_count": len(dominant_metrics),
                "top_metric_1": dominant_metrics[0] if dominant_metrics else "none",
                "top_metric_2": dominant_metrics[1] if len(dominant_metrics) > 1 else "none",
            }
            records.append(record)
        df = pd.DataFrame(records).set_index("incident_id")
        # One-hot encode top metrics to retain interpretability
        metric_cols = [col for col in ["top_metric_1", "top_metric_2"] if col in df.columns]
        df = pd.get_dummies(df, columns=metric_cols, dummy_na=False, prefix=metric_cols)
        return df

    def fit(self, incidents: Sequence[Incident], labels: Sequence[int]) -> None:
        """Fit the validator model."""
        features = self.prepare_features(incidents)
        X = features.values
        y = np.asarray(labels)
        unique_labels, counts = np.unique(y, return_counts=True)
        if len(unique_labels) < 2:
            LOGGER.warning("Validator received single-class labels; skipping training.")
            return
        min_count = counts.min()
        sufficient_for_split = len(y) >= 6 and min_count >= 2

        if isinstance(self.model, (GradientBoostingClassifier, RandomForestClassifier, LogisticRegression)) and sufficient_for_split:
            X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=self.random_state, stratify=y)
            self.model.fit(X_train, y_train)
            if len(np.unique(y_val)) > 1:
                try:
                    auc = roc_auc_score(y_val, self.model.predict_proba(X_val)[:, 1])
                    LOGGER.info("Validator validation ROC-AUC: %.3f", auc)
                except Exception:  # pylint: disable=broad-except
                    pass
        else:
            self.model.fit(X, y)

        if self.calibration and sufficient_for_split:
            self.calibrated_model = CalibratedClassifierCV(self.model, cv=3)
            self.calibrated_model.fit(X, y)

        self.feature_columns_ = features.columns  # type: ignore[attr-defined]

    def predict_proba(self, incidents: Sequence[Incident]) -> list[ValidatorResult]:
        """Predict acceptance probabilities for incident candidates."""
        features = self.prepare_features(incidents)
        features = features.reindex(columns=getattr(self, "feature_columns_", features.columns), fill_value=0.0)
        X = features.values
        if self.calibrated_model is not None:
            probs = self.calibrated_model.predict_proba(X)[:, 1]
        elif hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)[:, 1]
        else:
            scores = self.model.decision_function(X)  # type: ignore[no-member]
            probs = 1 / (1 + np.exp(-scores))
        results = [
            ValidatorResult(incident_id=incident.incident_id, probability=float(prob))
            for incident, prob in zip(incidents, probs)
        ]
        return results

    def explain(self, incidents: Sequence[Incident]) -> dict:
        """Return SHAP explanations where available."""
        features = self.prepare_features(incidents)
        features = features.reindex(columns=getattr(self, "feature_columns_", features.columns), fill_value=0.0)
        try:
            import shap  # type: ignore

            explainer = shap.Explainer(self.model, features.sample(min(len(features), self.shap_background_samples)))
            shap_values = explainer(features)
            return {
                "feature_names": list(features.columns),
                "values": shap_values.values.tolist(),
                "base_values": shap_values.base_values.tolist(),
            }
        except Exception as exc:  # pylint: disable=broad-except
            LOGGER.warning("SHAP explanations unavailable: %s", exc)
            return {}
