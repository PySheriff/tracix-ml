"""Tests for the HDBSCAN log clustering model."""

import os
import tempfile

import pandas as pd
import pytest

from tracix_ml.models.hdbscan_clusterer import HDBSCANClusterer
from tracix_ml.models.base import ModelType, PatternResult


class TestHDBSCANClusterer:
    """Tests for HDBSCANClusterer."""

    def test_init_defaults(self):
        clusterer = HDBSCANClusterer()
        assert clusterer.model_type == ModelType.HDBSCAN
        assert clusterer.min_cluster_size == 10
        assert clusterer.min_samples == 5
        assert clusterer._fitted is False

    def test_init_custom_params(self):
        clusterer = HDBSCANClusterer(
            min_cluster_size=20,
            min_samples=10,
            max_features=3000,
        )
        assert clusterer.min_cluster_size == 20
        assert clusterer.min_samples == 10
        assert clusterer.max_features == 3000

    def test_fit(self, sample_log_data):
        clusterer = HDBSCANClusterer(min_cluster_size=5, min_samples=3)
        clusterer.fit(sample_log_data)
        assert clusterer._fitted is True
        assert clusterer._vectorizer is not None
        assert clusterer._clusterer is not None

    def test_predict_before_fit_raises(self, sample_log_data):
        clusterer = HDBSCANClusterer()
        with pytest.raises(RuntimeError, match="not fitted"):
            clusterer.predict(sample_log_data)

    def test_predict(self, sample_log_data):
        clusterer = HDBSCANClusterer(min_cluster_size=5, min_samples=3)
        clusterer.fit(sample_log_data)
        result = clusterer.predict(sample_log_data)

        assert "cluster_id" in result.columns
        assert "cluster_probability" in result.columns
        assert "cluster_representative" in result.columns
        assert len(result) == len(sample_log_data)

    def test_analyze_logs(self, sample_log_data):
        clusterer = HDBSCANClusterer(min_cluster_size=5, min_samples=3)
        patterns = clusterer.analyze_logs(sample_log_data)

        assert isinstance(patterns, list)
        # With our structured test data, should find clusters
        for p in patterns:
            assert isinstance(p, PatternResult)
            assert p.count > 0
            assert p.cluster_id is not None
            assert p.cluster_id != -1  # No noise in results

    def test_analyze_logs_sorted_by_count(self, sample_log_data):
        clusterer = HDBSCANClusterer(min_cluster_size=5, min_samples=3)
        patterns = clusterer.analyze_logs(sample_log_data)

        if len(patterns) > 1:
            counts = [p.count for p in patterns]
            assert counts == sorted(counts, reverse=True)

    def test_get_outliers(self, sample_log_data):
        clusterer = HDBSCANClusterer(min_cluster_size=5, min_samples=3)
        clusterer.fit(sample_log_data)
        outliers = clusterer.get_outliers(sample_log_data)

        assert isinstance(outliers, pd.DataFrame)
        # All returned rows should be noise (cluster_id == -1)
        if len(outliers) > 0:
            assert (outliers["cluster_id"] == -1).all()

    def test_get_set_params(self):
        clusterer = HDBSCANClusterer(min_cluster_size=15, max_features=2000)
        params = clusterer.get_params()

        assert params["min_cluster_size"] == 15
        assert params["max_features"] == 2000

        clusterer.set_params(min_cluster_size=25)
        assert clusterer.min_cluster_size == 25

    def test_save_and_load(self, sample_log_data):
        clusterer = HDBSCANClusterer(min_cluster_size=5, min_samples=3)
        clusterer.fit(sample_log_data)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = f.name

        try:
            clusterer.save(path)
            assert os.path.exists(path)

            loaded = HDBSCANClusterer()
            loaded.load(path)
            assert loaded._fitted is True

            result = loaded.predict(sample_log_data)
            assert "cluster_id" in result.columns
        finally:
            os.unlink(path)
