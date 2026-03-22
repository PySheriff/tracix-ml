"""Prophet time series forecasting for anomaly detection."""

import json
import pickle
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import structlog
from prophet import Prophet

from tracix_ml.models.base import AnomalyDetector, AnomalyResult, ModelType

logger = structlog.get_logger()


class ProphetForecaster(AnomalyDetector):
    """
    Prophet-based time series forecasting for anomaly detection.

    Prophet is designed for forecasting time series data with strong
    seasonal effects and several seasons of historical data. Anomalies
    are detected as points outside the forecast confidence interval.
    """

    model_type = ModelType.PROPHET
    name = "Prophet Forecaster"

    def __init__(
        self,
        interval_width: float = 0.95,
        changepoint_prior_scale: float = 0.05,
        seasonality_prior_scale: float = 10.0,
        yearly_seasonality: bool | str = "auto",
        weekly_seasonality: bool | str = "auto",
        daily_seasonality: bool | str = "auto",
        growth: str = "linear",
    ):
        """
        Initialize Prophet forecaster.

        Args:
            interval_width: Width of the uncertainty interval (0-1)
            changepoint_prior_scale: Flexibility of automatic changepoint detection
            seasonality_prior_scale: Strength of seasonality model
            yearly_seasonality: Whether to include yearly seasonality
            weekly_seasonality: Whether to include weekly seasonality
            daily_seasonality: Whether to include daily seasonality
            growth: Type of trend ('linear' or 'logistic')
        """
        self.interval_width = interval_width
        self.changepoint_prior_scale = changepoint_prior_scale
        self.seasonality_prior_scale = seasonality_prior_scale
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.growth = growth

        self._model: Prophet | None = None
        self._fitted = False
        self._metric_models: dict[str, Prophet] = {}

    def _create_prophet(self) -> Prophet:
        """Create a new Prophet model with current parameters."""
        return Prophet(
            interval_width=self.interval_width,
            changepoint_prior_scale=self.changepoint_prior_scale,
            seasonality_prior_scale=self.seasonality_prior_scale,
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            growth=self.growth,
        )

    def _prepare_data(
        self,
        data: pd.DataFrame,
        timestamp_col: str = "timestamp",
        value_col: str = "value",
    ) -> pd.DataFrame:
        """Prepare data for Prophet (requires 'ds' and 'y' columns)."""
        df = data.copy()

        # Handle timestamp column
        if timestamp_col in df.columns:
            df["ds"] = pd.to_datetime(df[timestamp_col])
        elif "@timestamp" in df.columns:
            df["ds"] = pd.to_datetime(df["@timestamp"])
        else:
            raise ValueError(f"Timestamp column '{timestamp_col}' not found")

        # Handle value column
        if value_col in df.columns:
            df["y"] = df[value_col].astype(float)
        else:
            raise ValueError(f"Value column '{value_col}' not found")

        return df[["ds", "y"]].dropna()

    def fit(
        self,
        data: pd.DataFrame,
        timestamp_col: str = "timestamp",
        value_col: str = "value",
    ) -> None:
        """Train Prophet model on time series data."""
        df = self._prepare_data(data, timestamp_col, value_col)

        self._model = self._create_prophet()
        self._model.fit(df)
        self._fitted = True

        logger.info(
            "Prophet model trained",
            n_samples=len(df),
            date_range=f"{df['ds'].min()} to {df['ds'].max()}",
        )

    def fit_multiple(
        self,
        data: pd.DataFrame,
        metric_col: str = "metric_name",
        timestamp_col: str = "timestamp",
        value_col: str = "value",
    ) -> None:
        """Train separate Prophet models for each metric."""
        self._metric_models = {}

        for metric_name in data[metric_col].unique():
            metric_data = data[data[metric_col] == metric_name]
            df = self._prepare_data(metric_data, timestamp_col, value_col)

            if len(df) < 10:
                logger.warning(
                    "Insufficient data for metric",
                    metric=metric_name,
                    samples=len(df),
                )
                continue

            model = self._create_prophet()
            model.fit(df)
            self._metric_models[metric_name] = model

            logger.info(
                "Prophet model trained for metric",
                metric=metric_name,
                samples=len(df),
            )

        self._fitted = len(self._metric_models) > 0

    def predict(
        self,
        data: pd.DataFrame,
        timestamp_col: str = "timestamp",
        value_col: str = "value",
    ) -> pd.DataFrame:
        """
        Make predictions and identify anomalies.

        Returns DataFrame with forecast, bounds, and anomaly indicators.
        """
        if not self._fitted or self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        df = self._prepare_data(data, timestamp_col, value_col)

        forecast = self._model.predict(df[["ds"]])

        result = data.copy()
        result["yhat"] = forecast["yhat"].values
        result["yhat_lower"] = forecast["yhat_lower"].values
        result["yhat_upper"] = forecast["yhat_upper"].values

        # Calculate anomaly score
        actual = df["y"].values
        predicted = forecast["yhat"].values
        lower = forecast["yhat_lower"].values
        upper = forecast["yhat_upper"].values

        # Normalized distance from expected range
        scores = np.zeros(len(actual))
        below_mask = actual < lower
        above_mask = actual > upper

        range_size = upper - lower
        range_size[range_size == 0] = 1  # Avoid division by zero

        scores[below_mask] = (lower[below_mask] - actual[below_mask]) / range_size[below_mask]
        scores[above_mask] = (actual[above_mask] - upper[above_mask]) / range_size[above_mask]

        result["anomaly_score"] = scores
        result["is_anomaly"] = (actual < lower) | (actual > upper)

        return result

    def detect_anomalies(
        self,
        data: pd.DataFrame,
        threshold: float | None = None,
        timestamp_col: str = "timestamp",
        value_col: str = "value",
    ) -> list[AnomalyResult]:
        """Detect anomalies based on forecast bounds."""
        predictions = self.predict(data, timestamp_col, value_col)
        anomalies = []

        for idx, row in predictions.iterrows():
            score = row["anomaly_score"]

            if threshold is not None:
                is_anomaly = score > threshold
            else:
                is_anomaly = row["is_anomaly"]

            if not is_anomaly:
                continue

            # Determine severity
            if score > 2.0:
                severity = "critical"
            elif score > 1.0:
                severity = "high"
            elif score > 0.5:
                severity = "medium"
            else:
                severity = "low"

            timestamp = row.get("timestamp", row.get("@timestamp", row.get("ds")))
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

            anomaly = AnomalyResult(
                timestamp=timestamp,
                entity_id=str(row.get("entity_id", row.get("host", "unknown"))),
                entity_type=str(row.get("entity_type", "timeseries")),
                metric_name=str(row.get("metric_name", row.get("name", "value"))),
                value=float(row[value_col]) if value_col in predictions.columns else float(row.get("y", 0)),
                anomaly_score=float(score),
                is_anomaly=True,
                severity=severity,
                context={
                    "expected": float(row["yhat"]),
                    "lower_bound": float(row["yhat_lower"]),
                    "upper_bound": float(row["yhat_upper"]),
                },
            )
            anomalies.append(anomaly)

        logger.info(
            "Time series anomaly detection complete",
            total_samples=len(data),
            anomalies_found=len(anomalies),
        )

        return anomalies

    def get_anomaly_scores(self, data: pd.DataFrame) -> pd.Series:
        """Get anomaly scores for each data point."""
        predictions = self.predict(data)
        return predictions["anomaly_score"]

    def forecast(
        self,
        periods: int,
        freq: str = "H",
    ) -> pd.DataFrame:
        """Generate future forecasts."""
        if not self._fitted or self._model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        future = self._model.make_future_dataframe(periods=periods, freq=freq)
        forecast = self._model.predict(future)

        return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods)

    def save(self, path: str) -> None:
        """Save model to disk."""
        state = {
            "model": self._model,
            "metric_models": self._metric_models,
            "params": self.get_params(),
            "fitted": self._fitted,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info("Model saved", path=path)

    def load(self, path: str) -> None:
        """Load model from disk."""
        with open(path, "rb") as f:
            state = pickle.load(f)

        self._model = state["model"]
        self._metric_models = state["metric_models"]
        self._fitted = state["fitted"]
        self.set_params(**state["params"])

        logger.info("Model loaded", path=path)

    def get_params(self) -> dict[str, Any]:
        """Get model parameters."""
        return {
            "interval_width": self.interval_width,
            "changepoint_prior_scale": self.changepoint_prior_scale,
            "seasonality_prior_scale": self.seasonality_prior_scale,
            "yearly_seasonality": self.yearly_seasonality,
            "weekly_seasonality": self.weekly_seasonality,
            "daily_seasonality": self.daily_seasonality,
            "growth": self.growth,
        }

    def set_params(self, **params: Any) -> None:
        """Set model parameters."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
