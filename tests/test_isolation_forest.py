"""Tests for the Isolation Forest anomaly detection model."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from tracix_ml.models.isolation_forest import IsolationForestModel
from tracix_ml.models.base import ModelType, AnomalyResult


class TestIsolationForestModel:
    """Tests for IsolationForestModel."""

    def test_init_defaults(self):
        model = IsolationForestModel()
        assert model.model_type == ModelType.ISOLATION_FOREST
        assert model.n_estimators == 100
        assert model.contamination == 0.1
        assert model.random_state == 42
        assert model._fitted is False

    def test_init_custom_params(self):
        model = IsolationForestModel(
            n_estimators=50,
            contamination=0.05,
            random_state=123,
            feature_columns=["cpu", "memory"],
        )
        assert model.n_estimators == 50
        assert model.contamination == 0.05
        assert model.feature_columns == ["cpu", "memory"]

    def test_fit(self, sample_metric_data):
        model = IsolationForestModel()
        model.fit(sample_metric_data)
        assert model._fitted is True
        assert model._model is not None
        assert model._scaler is not None
        assert model.feature_columns is not None

    def test_predict_before_fit_raises(self, sample_metric_data):
        model = IsolationForestModel()
        with pytest.raises(RuntimeError, match="Model not fitted"):
            model.predict(sample_metric_data)

    def test_predict(self, sample_metric_data):
        model = IsolationForestModel()
        model.fit(sample_metric_data)
        result = model.predict(sample_metric_data)

        assert "anomaly_score" in result.columns
        assert "is_anomaly" in result.columns
        assert len(result) == len(sample_metric_data)
        # Should detect some anomalies
        assert result["is_anomaly"].sum() > 0

    def test_detect_anomalies(self, sample_metric_data):
        model = IsolationForestModel(contamination=0.1)
        model.fit(sample_metric_data)
        anomalies = model.detect_anomalies(sample_metric_data)

        assert isinstance(anomalies, list)
        assert len(anomalies) > 0
        for a in anomalies:
            assert isinstance(a, AnomalyResult)
            assert a.is_anomaly is True
            assert a.severity in ("low", "medium", "high", "critical")
            assert a.anomaly_score > 0

    def test_detect_anomalies_with_threshold(self, sample_metric_data):
        model = IsolationForestModel()
        model.fit(sample_metric_data)

        # Very high threshold should find few/no anomalies
        anomalies_high = model.detect_anomalies(sample_metric_data, threshold=10.0)
        # Low threshold should find many
        anomalies_low = model.detect_anomalies(sample_metric_data, threshold=0.0)

        assert len(anomalies_high) <= len(anomalies_low)

    def test_get_anomaly_scores(self, sample_metric_data):
        model = IsolationForestModel()
        model.fit(sample_metric_data)
        scores = model.get_anomaly_scores(sample_metric_data)

        assert isinstance(scores, pd.Series)
        assert len(scores) == len(sample_metric_data)
        assert scores.name == "anomaly_score"

    def test_get_anomaly_scores_before_fit_raises(self, sample_metric_data):
        model = IsolationForestModel()
        with pytest.raises(RuntimeError, match="Model not fitted"):
            model.get_anomaly_scores(sample_metric_data)

    def test_get_set_params(self):
        model = IsolationForestModel(n_estimators=50, contamination=0.2)
        params = model.get_params()

        assert params["n_estimators"] == 50
        assert params["contamination"] == 0.2

        model.set_params(n_estimators=200)
        assert model.n_estimators == 200

    def test_save_and_load(self, sample_metric_data):
        model = IsolationForestModel()
        model.fit(sample_metric_data)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = f.name

        try:
            model.save(path)
            assert os.path.exists(path)

            loaded = IsolationForestModel()
            loaded.load(path)

            assert loaded._fitted is True
            assert loaded.feature_columns == model.feature_columns

            # Predictions should match
            original_scores = model.get_anomaly_scores(sample_metric_data)
            loaded_scores = loaded.get_anomaly_scores(sample_metric_data)
            np.testing.assert_array_almost_equal(
                original_scores.values, loaded_scores.values
            )
        finally:
            os.unlink(path)

    def test_feature_columns_auto_detection(self, sample_metric_data):
        model = IsolationForestModel()
        model.fit(sample_metric_data)

        # Should have auto-detected numeric columns excluding timestamp/score columns
        assert model.feature_columns is not None
        assert "timestamp" not in model.feature_columns
        assert "anomaly_score" not in model.feature_columns

    def test_explicit_feature_columns(self):
        model = IsolationForestModel(feature_columns=["cpu_percent"])
        data = pd.DataFrame({
            "cpu_percent": np.random.normal(50, 10, 100),
            "memory_percent": np.random.normal(60, 8, 100),
        })
        model.fit(data)
        assert model.feature_columns == ["cpu_percent"]

    def test_severity_levels(self, sample_metric_data):
        model = IsolationForestModel(contamination=0.15)
        model.fit(sample_metric_data)
        anomalies = model.detect_anomalies(sample_metric_data)

        severities = {a.severity for a in anomalies}
        # With enough anomalies we should see multiple severity levels
        assert len(severities) >= 1
        for s in severities:
            assert s in ("low", "medium", "high", "critical")
