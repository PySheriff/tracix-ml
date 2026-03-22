"""Drain3 log parser for pattern extraction."""

import hashlib
import json
import pickle
from datetime import datetime
from typing import Any

import pandas as pd
import structlog
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

from tracix_ml.models.base import LogAnalyzer, ModelType, PatternResult

logger = structlog.get_logger()


class DrainLogParser(LogAnalyzer):
    """
    Drain3-based log parser for extracting log patterns.

    Drain is a streaming log template mining algorithm that parses logs
    in a streaming manner with fixed depth tree structure. It's efficient
    and can handle large volumes of logs.
    """

    model_type = ModelType.DRAIN_PARSER
    name = "Drain Log Parser"

    def __init__(
        self,
        depth: int = 4,
        sim_th: float = 0.4,
        max_children: int = 100,
        max_clusters: int | None = None,
        extra_delimiters: list[str] | None = None,
        param_str: str = "<*>",
    ):
        """
        Initialize Drain log parser.

        Args:
            depth: Depth of the prefix tree (higher = more specific patterns)
            sim_th: Similarity threshold for clustering (0-1)
            max_children: Maximum children per tree node
            max_clusters: Maximum number of clusters (None = unlimited)
            extra_delimiters: Additional delimiters for tokenization
            param_str: String to represent extracted parameters
        """
        self.depth = depth
        self.sim_th = sim_th
        self.max_children = max_children
        self.max_clusters = max_clusters
        self.extra_delimiters = extra_delimiters or []
        self.param_str = param_str

        self._config = TemplateMinerConfig()
        self._config.drain_depth = depth
        self._config.drain_sim_th = sim_th
        self._config.drain_max_children = max_children
        if max_clusters:
            self._config.drain_max_clusters = max_clusters
        self._config.drain_extra_delimiters = self.extra_delimiters
        self._config.masking_instructions = self._get_masking_instructions()

        self._miner: TemplateMiner | None = None
        self._pattern_stats: dict[int, dict[str, Any]] = {}
        self._fitted = False

    def _get_masking_instructions(self) -> list[dict[str, str]]:
        """Get default masking instructions for common patterns."""
        return [
            # IP addresses
            {"regex_pattern": r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "mask_with": "IP"},
            # Numbers
            {"regex_pattern": r"\b\d+\b", "mask_with": "NUM"},
            # UUIDs
            {"regex_pattern": r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b", "mask_with": "UUID"},
            # Hex strings (8+ chars)
            {"regex_pattern": r"\b[0-9a-fA-F]{8,}\b", "mask_with": "HEX"},
            # Paths
            {"regex_pattern": r"/[^\s]+", "mask_with": "PATH"},
            # URLs
            {"regex_pattern": r"https?://[^\s]+", "mask_with": "URL"},
            # Email addresses
            {"regex_pattern": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "mask_with": "EMAIL"},
        ]

    def fit(self, data: pd.DataFrame, message_column: str = "message") -> None:
        """Train the log parser on historical logs."""
        self._miner = TemplateMiner(config=self._config)
        self._pattern_stats = {}

        for idx, row in data.iterrows():
            message = str(row[message_column])
            result = self._miner.add_log_message(message)

            cluster_id = result["cluster_id"]
            if cluster_id not in self._pattern_stats:
                timestamp = row.get("timestamp", row.get("@timestamp", datetime.now()))
                if isinstance(timestamp, str):
                    timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

                self._pattern_stats[cluster_id] = {
                    "count": 0,
                    "first_seen": timestamp,
                    "last_seen": timestamp,
                    "samples": [],
                }

            stats = self._pattern_stats[cluster_id]
            stats["count"] += 1

            timestamp = row.get("timestamp", row.get("@timestamp", datetime.now()))
            if isinstance(timestamp, str):
                timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            stats["last_seen"] = timestamp

            # Keep up to 5 samples
            if len(stats["samples"]) < 5:
                stats["samples"].append(message)

        self._fitted = True

        logger.info(
            "Drain parser trained",
            n_logs=len(data),
            n_patterns=len(self._miner.drain.clusters),
        )

    def predict(self, data: pd.DataFrame, message_column: str = "message") -> pd.DataFrame:
        """
        Assign logs to patterns.

        Returns DataFrame with 'pattern_id' and 'pattern_template' columns.
        """
        if not self._fitted or self._miner is None:
            raise RuntimeError("Parser not fitted. Call fit() first.")

        result = data.copy()
        pattern_ids = []
        templates = []

        for idx, row in data.iterrows():
            message = str(row[message_column])
            match = self._miner.match(message)

            if match:
                pattern_ids.append(match.cluster_id)
                templates.append(match.get_template())
            else:
                pattern_ids.append(-1)
                templates.append("UNMATCHED")

        result["pattern_id"] = pattern_ids
        result["pattern_template"] = templates

        return result

    def analyze_logs(
        self,
        logs: pd.DataFrame,
        message_column: str = "message",
    ) -> list[PatternResult]:
        """Analyze logs and extract patterns."""
        # Fit if not already fitted
        if not self._fitted:
            self.fit(logs, message_column)

        # Get patterns from fitted parser
        patterns = []

        if self._miner is None:
            return patterns

        for cluster in self._miner.drain.clusters:
            cluster_id = cluster.cluster_id
            template = cluster.get_template()

            # Generate stable pattern ID from template
            pattern_id = hashlib.md5(template.encode()).hexdigest()[:12]

            # Extract parameter positions
            params = []
            for i, token in enumerate(template.split()):
                if token == self.param_str:
                    params.append(f"param_{i}")

            stats = self._pattern_stats.get(cluster_id, {
                "count": cluster.size,
                "first_seen": datetime.now(),
                "last_seen": datetime.now(),
                "samples": [],
            })

            pattern = PatternResult(
                pattern_id=pattern_id,
                pattern_template=template,
                sample_logs=stats["samples"],
                count=stats["count"],
                first_seen=stats["first_seen"],
                last_seen=stats["last_seen"],
                parameters=params,
                cluster_id=cluster_id,
            )
            patterns.append(pattern)

        logger.info(
            "Log analysis complete",
            total_logs=len(logs),
            patterns_found=len(patterns),
        )

        return sorted(patterns, key=lambda p: p.count, reverse=True)

    def get_new_patterns(self, logs: pd.DataFrame, message_column: str = "message") -> list[PatternResult]:
        """Identify patterns that were not seen during training."""
        if not self._fitted or self._miner is None:
            raise RuntimeError("Parser not fitted. Call fit() first.")

        existing_clusters = set(c.cluster_id for c in self._miner.drain.clusters)
        new_patterns = []

        for idx, row in logs.iterrows():
            message = str(row[message_column])
            result = self._miner.add_log_message(message)

            if result["cluster_id"] not in existing_clusters:
                cluster = self._miner.drain.id_to_cluster.get(result["cluster_id"])
                if cluster:
                    template = cluster.get_template()
                    pattern_id = hashlib.md5(template.encode()).hexdigest()[:12]

                    timestamp = row.get("timestamp", row.get("@timestamp", datetime.now()))
                    if isinstance(timestamp, str):
                        timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))

                    pattern = PatternResult(
                        pattern_id=pattern_id,
                        pattern_template=template,
                        sample_logs=[message],
                        count=1,
                        first_seen=timestamp,
                        last_seen=timestamp,
                        parameters=[],
                        cluster_id=result["cluster_id"],
                    )
                    new_patterns.append(pattern)
                    existing_clusters.add(result["cluster_id"])

        return new_patterns

    def save(self, path: str) -> None:
        """Save parser state to disk."""
        state = {
            "miner": self._miner,
            "pattern_stats": self._pattern_stats,
            "params": self.get_params(),
            "fitted": self._fitted,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info("Parser saved", path=path)

    def load(self, path: str) -> None:
        """Load parser state from disk."""
        with open(path, "rb") as f:
            state = pickle.load(f)

        self._miner = state["miner"]
        self._pattern_stats = state["pattern_stats"]
        self._fitted = state["fitted"]
        self.set_params(**state["params"])

        logger.info("Parser loaded", path=path)

    def get_params(self) -> dict[str, Any]:
        """Get parser parameters."""
        return {
            "depth": self.depth,
            "sim_th": self.sim_th,
            "max_children": self.max_children,
            "max_clusters": self.max_clusters,
            "extra_delimiters": self.extra_delimiters,
            "param_str": self.param_str,
        }

    def set_params(self, **params: Any) -> None:
        """Set parser parameters."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
