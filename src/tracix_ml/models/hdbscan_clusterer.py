"""HDBSCAN clustering for log categorization."""

import pickle
from datetime import datetime
from typing import Any

import hdbscan
import numpy as np
import pandas as pd
import structlog
from sklearn.feature_extraction.text import TfidfVectorizer

from tracix_ml.models.base import LogAnalyzer, ModelType, PatternResult

logger = structlog.get_logger()


class HDBSCANClusterer(LogAnalyzer):
    """
    HDBSCAN-based log clustering for categorization.

    HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications
    with Noise) is a clustering algorithm that finds clusters of varying
    densities. It's particularly good for discovering categories in log data.
    """

    model_type = ModelType.HDBSCAN
    name = "HDBSCAN Log Clusterer"

    def __init__(
        self,
        min_cluster_size: int = 10,
        min_samples: int = 5,
        metric: str = "euclidean",
        cluster_selection_epsilon: float = 0.0,
        cluster_selection_method: str = "eom",
        max_features: int = 5000,
        ngram_range: tuple[int, int] = (1, 2),
    ):
        """
        Initialize HDBSCAN clusterer.

        Args:
            min_cluster_size: Minimum number of samples in a cluster
            min_samples: Minimum samples in neighborhood for core points
            metric: Distance metric to use
            cluster_selection_epsilon: Distance threshold for cluster merging
            cluster_selection_method: Method to select flat clustering ('eom' or 'leaf')
            max_features: Maximum features for TF-IDF vectorization
            ngram_range: N-gram range for text vectorization
        """
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.metric = metric
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.cluster_selection_method = cluster_selection_method
        self.max_features = max_features
        self.ngram_range = ngram_range

        self._vectorizer: TfidfVectorizer | None = None
        self._clusterer: hdbscan.HDBSCAN | None = None
        self._fitted = False
        self._cluster_representatives: dict[int, str] = {}

    def fit(self, data: pd.DataFrame, message_column: str = "message") -> None:
        """Train the HDBSCAN clusterer on log data."""
        messages = data[message_column].astype(str).tolist()

        # Vectorize text
        self._vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            stop_words="english",
            lowercase=True,
            strip_accents="unicode",
        )
        vectors = self._vectorizer.fit_transform(messages)

        # Cluster
        self._clusterer = hdbscan.HDBSCAN(
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric=self.metric,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
            cluster_selection_method=self.cluster_selection_method,
            prediction_data=True,
        )
        labels = self._clusterer.fit_predict(vectors.toarray())

        # Find representative sample for each cluster
        self._cluster_representatives = {}
        for cluster_id in set(labels):
            if cluster_id == -1:
                continue

            cluster_mask = labels == cluster_id
            cluster_indices = np.where(cluster_mask)[0]

            # Use the sample closest to cluster centroid
            cluster_vectors = vectors[cluster_mask].toarray()
            centroid = cluster_vectors.mean(axis=0)
            distances = np.linalg.norm(cluster_vectors - centroid, axis=1)
            representative_idx = cluster_indices[distances.argmin()]

            self._cluster_representatives[cluster_id] = messages[representative_idx]

        self._fitted = True

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = (labels == -1).sum()

        logger.info(
            "HDBSCAN clustering complete",
            n_samples=len(messages),
            n_clusters=n_clusters,
            n_noise=n_noise,
        )

    def predict(self, data: pd.DataFrame, message_column: str = "message") -> pd.DataFrame:
        """
        Assign logs to clusters.

        Returns DataFrame with 'cluster_id' and 'cluster_probability' columns.
        """
        if not self._fitted or self._vectorizer is None or self._clusterer is None:
            raise RuntimeError("Clusterer not fitted. Call fit() first.")

        messages = data[message_column].astype(str).tolist()
        vectors = self._vectorizer.transform(messages)

        # Approximate predict using soft clustering
        labels, strengths = hdbscan.approximate_predict(
            self._clusterer, vectors.toarray()
        )

        result = data.copy()
        result["cluster_id"] = labels
        result["cluster_probability"] = strengths

        # Add cluster representative
        result["cluster_representative"] = result["cluster_id"].map(
            lambda x: self._cluster_representatives.get(x, "NOISE")
        )

        return result

    def analyze_logs(
        self,
        logs: pd.DataFrame,
        message_column: str = "message",
    ) -> list[PatternResult]:
        """Analyze logs and extract cluster-based categories."""
        # Fit if not already fitted
        if not self._fitted:
            self.fit(logs, message_column)

        predictions = self.predict(logs, message_column)
        patterns = []

        for cluster_id in set(predictions["cluster_id"]):
            if cluster_id == -1:
                continue  # Skip noise

            cluster_mask = predictions["cluster_id"] == cluster_id
            cluster_logs = predictions[cluster_mask]

            # Get samples
            sample_logs = cluster_logs[message_column].head(5).tolist()

            # Get timestamps
            if "timestamp" in cluster_logs.columns:
                timestamps = pd.to_datetime(cluster_logs["timestamp"])
            elif "@timestamp" in cluster_logs.columns:
                timestamps = pd.to_datetime(cluster_logs["@timestamp"])
            else:
                timestamps = pd.Series([datetime.now()] * len(cluster_logs))

            pattern = PatternResult(
                pattern_id=f"cluster_{cluster_id}",
                pattern_template=self._cluster_representatives.get(cluster_id, "UNKNOWN"),
                sample_logs=sample_logs,
                count=len(cluster_logs),
                first_seen=timestamps.min(),
                last_seen=timestamps.max(),
                parameters=[],  # HDBSCAN doesn't extract parameters
                cluster_id=cluster_id,
            )
            patterns.append(pattern)

        logger.info(
            "Log categorization complete",
            total_logs=len(logs),
            categories_found=len(patterns),
            noise_count=(predictions["cluster_id"] == -1).sum(),
        )

        return sorted(patterns, key=lambda p: p.count, reverse=True)

    def get_outliers(self, data: pd.DataFrame, message_column: str = "message") -> pd.DataFrame:
        """Get logs classified as noise (potential anomalies)."""
        predictions = self.predict(data, message_column)
        return predictions[predictions["cluster_id"] == -1]

    def save(self, path: str) -> None:
        """Save clusterer state to disk."""
        state = {
            "vectorizer": self._vectorizer,
            "clusterer": self._clusterer,
            "cluster_representatives": self._cluster_representatives,
            "params": self.get_params(),
            "fitted": self._fitted,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info("Clusterer saved", path=path)

    def load(self, path: str) -> None:
        """Load clusterer state from disk."""
        with open(path, "rb") as f:
            state = pickle.load(f)

        self._vectorizer = state["vectorizer"]
        self._clusterer = state["clusterer"]
        self._cluster_representatives = state["cluster_representatives"]
        self._fitted = state["fitted"]
        self.set_params(**state["params"])

        logger.info("Clusterer loaded", path=path)

    def get_params(self) -> dict[str, Any]:
        """Get clusterer parameters."""
        return {
            "min_cluster_size": self.min_cluster_size,
            "min_samples": self.min_samples,
            "metric": self.metric,
            "cluster_selection_epsilon": self.cluster_selection_epsilon,
            "cluster_selection_method": self.cluster_selection_method,
            "max_features": self.max_features,
            "ngram_range": self.ngram_range,
        }

    def set_params(self, **params: Any) -> None:
        """Set clusterer parameters."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
