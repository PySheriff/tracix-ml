"""Tests for the Drain log parser model."""

import os
import tempfile

import pandas as pd
import pytest

from tracix_ml.models.drain_parser import DrainLogParser
from tracix_ml.models.base import ModelType, PatternResult


class TestDrainLogParser:
    """Tests for DrainLogParser."""

    def test_init_defaults(self):
        parser = DrainLogParser()
        assert parser.model_type == ModelType.DRAIN_PARSER
        assert parser.depth == 4
        assert parser.sim_th == 0.4
        assert parser.max_children == 100
        assert parser._fitted is False

    def test_init_custom_params(self):
        parser = DrainLogParser(depth=6, sim_th=0.6, max_children=50)
        assert parser.depth == 6
        assert parser.sim_th == 0.6
        assert parser.max_children == 50

    def test_fit(self, sample_log_data):
        parser = DrainLogParser()
        parser.fit(sample_log_data)
        assert parser._fitted is True
        assert parser._miner is not None

    def test_predict_before_fit_raises(self, sample_log_data):
        parser = DrainLogParser()
        with pytest.raises(RuntimeError, match="not fitted"):
            parser.predict(sample_log_data)

    def test_predict(self, sample_log_data):
        parser = DrainLogParser()
        parser.fit(sample_log_data)
        result = parser.predict(sample_log_data)

        assert "pattern_id" in result.columns
        assert "pattern_template" in result.columns
        assert len(result) == len(sample_log_data)

    def test_analyze_logs(self, sample_log_data):
        parser = DrainLogParser()
        patterns = parser.analyze_logs(sample_log_data)

        assert isinstance(patterns, list)
        assert len(patterns) > 0

        for p in patterns:
            assert isinstance(p, PatternResult)
            assert p.pattern_id is not None
            assert p.pattern_template is not None
            assert p.count > 0
            assert p.first_seen is not None
            assert p.last_seen is not None

    def test_analyze_logs_sorted_by_count(self, sample_log_data):
        parser = DrainLogParser()
        patterns = parser.analyze_logs(sample_log_data)

        counts = [p.count for p in patterns]
        assert counts == sorted(counts, reverse=True)

    def test_analyze_logs_pattern_samples(self, sample_log_data):
        parser = DrainLogParser()
        patterns = parser.analyze_logs(sample_log_data)

        for p in patterns:
            assert len(p.sample_logs) <= 5

    def test_get_new_patterns(self, sample_log_data):
        # Train on first half
        half = len(sample_log_data) // 2
        train_data = sample_log_data.iloc[:half]
        test_data = sample_log_data.iloc[half:]

        parser = DrainLogParser()
        parser.fit(train_data)

        new_patterns = parser.get_new_patterns(test_data)
        assert isinstance(new_patterns, list)
        # May or may not find new patterns depending on data split

    def test_get_new_patterns_before_fit_raises(self, sample_log_data):
        parser = DrainLogParser()
        with pytest.raises(RuntimeError, match="not fitted"):
            parser.get_new_patterns(sample_log_data)

    def test_get_set_params(self):
        parser = DrainLogParser(depth=5, sim_th=0.5)
        params = parser.get_params()

        assert params["depth"] == 5
        assert params["sim_th"] == 0.5

        parser.set_params(depth=8)
        assert parser.depth == 8

    def test_save_and_load(self, sample_log_data):
        parser = DrainLogParser()
        parser.fit(sample_log_data)
        original_patterns = parser.analyze_logs(sample_log_data)

        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = f.name

        try:
            parser.save(path)
            assert os.path.exists(path)

            loaded = DrainLogParser()
            loaded.load(path)
            assert loaded._fitted is True

            # Predict with loaded model should work
            result = loaded.predict(sample_log_data)
            assert "pattern_id" in result.columns
        finally:
            os.unlink(path)

    def test_masking_instructions(self):
        parser = DrainLogParser()
        instructions = parser._get_masking_instructions()
        assert isinstance(instructions, list)
        assert len(instructions) > 0
        # Should have IP, UUID, etc.
        mask_names = [i.mask_with for i in instructions]
        assert "IP" in mask_names
        assert "UUID" in mask_names

    def test_custom_message_column(self):
        parser = DrainLogParser()
        data = pd.DataFrame({
            "log_text": [
                "Connection from 10.0.0.1",
                "Connection from 10.0.0.2",
                "Error: timeout",
            ],
            "timestamp": pd.date_range("2024-01-01", periods=3, freq="s"),
        })
        patterns = parser.analyze_logs(data, message_column="log_text")
        assert len(patterns) > 0
