"""Isolation Forest model for anomaly detection."""

import pickle
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import structlog
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from tracix_ml.models.base import AnomalyDetector, AnomalyResult, ModelType

logger = structlog.get_logger()


class IsolationForestModel(AnomalyDetector):
    """
    Isolation Forest anomaly detection model.

    Isolation Forest isolates observations by randomly selecting a feature
    and then randomly selecting a split value between the max and min values.
    Anomalies are isolated closer to the root of the tree.
    """

    model_type = ModelType.ISOLATION_FOREST
    name = "Isolation Forest"

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: str | int = "auto",
        contamination: float = 0.1,
        max_features: float = 1.0,
        random_state: int = 42,
        feature_columns: list[str] | None = None,
    ):
        """
        Initialize Isolation Forest model.

        Args:
            n_estimators: Number of base estimators (trees)
            max_samples: Number of samples to draw for training each tree
            contamination: Expected proportion of outliers in the dataset
            max_features: Number of features to draw for each tree
            random_state: Random seed for reproducibility
            feature_columns: Columns to use as features (auto-detected if None)
        """
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.max_features = max_features
        self.random_state = random_state
        self.feature_columns = feature_columns

        self._model: IsolationForest | None = None
        self._scaler: StandardScaler | None = None
        self._fitted = False

    def fit(self, data: pd.DataFrame) -> None:
        """Train the Isolation Forest model."""
        features = self._prepare_features(data)

        # Scale features
        self._scaler = StandardScaler()
        scaled_features = self._scaler.fit_transform(features)

        # Train model
        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self._model.fit(scaled_features)
        self._fitted = True

        logger.info(
            "Isolation Forest model trained",
            n_samples=len(data),
            n_features=features.shape[1],
        )

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Predict anomalies in the data.

        Returns DataFrame with 'anomaly_score' and 'is_anomaly' columns.
        """
        if not self._fitted or self._model is None or self._scaler is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        features = self._prepare_features(data)
        scaled_features = self._scaler.transform(features)

        # Get predictions (-1 for anomaly, 1 for normal)
        predictions = self._model.predict(scaled_features)
        scores = self._model.decision_function(scaled_features)

        result = data.copy()
        result["anomaly_score"] = -scores  # Negate so higher = more anomalous
        result["is_anomaly"] = predictions == -1

        return result

    def detect_anomalies(
        self,
        data: pd.DataFrame,
        threshold: float | None = None,
    ) -> list[AnomalyResult]:
        """Detect anomalies and return structured results."""
        predictions = self.predict(data)
        anomalies = []

        for idx, row in predictions.iterrows():
            if threshold is not None:
                is_anomaly = row["anomaly_score"] > threshold
            else:
                is_anomaly = row["is_anomaly"]

            if not is_anomaly:
                continue

            # Determine severity based on score
            score = row["anomaly_score"]
            if score > 0.8:
                severity = "critical"
            elif score > 0.6:
                severity = "high"
            elif score > 0.4:
                severity = "medium"
            else:
                severity = "low"

            # Extract timestamp
            timestamp = row.get("timestamp")
            if timestamp is None:
                timestamp = row.get("@timestamp", datetime.now())
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

            anomaly = AnomalyResult(
                timestamp=timestamp,
                entity_id=str(row.get("entity_id", row.get("host", "unknown"))),
                entity_type=str(row.get("entity_type", "metric")),
                metric_name=str(row.get("metric_name", row.get("name"))),
                value=float(row.get("value", 0)),
                anomaly_score=float(score),
                is_anomaly=True,
                severity=severity,
                context={
                    col: row[col]
                    for col in predictions.columns
                    if col not in ["anomaly_score", "is_anomaly"]
                },
            )
            anomalies.append(anomaly)

        logger.info(
            "Anomaly detection complete",
            total_samples=len(data),
            anomalies_found=len(anomalies),
        )

        return anomalies

    def get_anomaly_scores(self, data: pd.DataFrame) -> pd.Series:
        """Get anomaly scores for each data point."""
        if not self._fitted or self._model is None or self._scaler is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        features = self._prepare_features(data)
        scaled_features = self._scaler.transform(features)
        scores = self._model.decision_function(scaled_features)

        return pd.Series(-scores, index=data.index, name="anomaly_score")

    def save(self, path: str) -> None:
        """Save model to disk."""
        model_data = {
            "model": self._model,
            "scaler": self._scaler,
            "params": self.get_params(),
            "feature_columns": self.feature_columns,
            "fitted": self._fitted,
        }
        with open(path, "wb") as f:
            pickle.dump(model_data, f)
        logger.info("Model saved", path=path)

    def load(self, path: str) -> None:
        """Load model from disk."""
        with open(path, "rb") as f:
            model_data = pickle.load(f)

        self._model = model_data["model"]
        self._scaler = model_data["scaler"]
        self.feature_columns = model_data["feature_columns"]
        self._fitted = model_data["fitted"]
        self.set_params(**model_data["params"])

        logger.info("Model loaded", path=path)

    def get_params(self) -> dict[str, Any]:
        """Get model parameters."""
        return {
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "contamination": self.contamination,
            "max_features": self.max_features,
            "random_state": self.random_state,
        }

    def set_params(self, **params: Any) -> None:
        """Set model parameters."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)

    def _prepare_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Prepare feature matrix from input data."""
        if self.feature_columns:
            features = data[self.feature_columns]
        else:
            # Auto-detect numeric columns
            numeric_cols = data.select_dtypes(include=[np.number]).columns
            # Exclude obvious non-feature columns
            exclude_cols = {"anomaly_score", "is_anomaly", "timestamp", "@timestamp"}
            feature_cols = [c for c in numeric_cols if c not in exclude_cols]
            features = data[feature_cols]

            if not self._fitted:
                self.feature_columns = list(feature_cols)

        return features.fillna(0)
