"""Deployment strategies and production monitoring."""

import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Any
import random


class ModelArtifact:
    """Package model with metadata for versioning and deployment."""
    
    def __init__(self, model: Any, version: str, metadata: Dict):
        self.model = model
        self.version = version
        self.metadata = metadata
    
    def save(self, filepath: str) -> None:
        """Pickle model to file."""
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @staticmethod
    def load(filepath: str) -> 'ModelArtifact':
        """Load model from pickle file."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "version": self.version,
            "metadata": self.metadata,
            "model_type": type(self.model).__name__
        }


class ExperimentTracker:
    """Track experiments and results."""
    
    def __init__(self):
        self.runs = []
    
    def log_run(self, run_name: str, params: Dict, metrics: Dict) -> None:
        """Log experiment run."""
        run = {
            "name": run_name,
            "timestamp": datetime.utcnow().isoformat(),
            "params": params,
            "metrics": metrics
        }
        self.runs.append(run)
    
    def get_best_run(self, metric_name: str) -> Dict:
        """Get best run by metric."""
        if not self.runs:
            return {}
        return max(self.runs, key=lambda r: r["metrics"].get(metric_name, 0))


class CanaryDeploymentStrategy:
    """Implement canary deployment: gradual rollout of new model."""
    
    def __init__(self, old_model, new_model):
        self.old_model = old_model
        self.new_model = new_model
        self.traffic_percentage = 0
        self.phase_metrics = {}
    
    @property
    def status(self) -> str:
        """Get deployment status."""
        if self.traffic_percentage == 0:
            return "Not Started"
        elif self.traffic_percentage < 100:
            return f"Canary ({self.traffic_percentage}%)"
        else:
            return "Fully Deployed"
    
    def increase_traffic(self, percentage: int) -> None:
        """Increase traffic to new model."""
        self.traffic_percentage = min(percentage, 100)
    
    def predict_with_canary(self, sentence) -> Tuple[List[str], str]:
        """
        Make prediction using canary deployment.
        
        Returns prediction and which model was used.
        """
        if random.random() < self.traffic_percentage / 100:
            pred = self.new_model.predict([sentence])[0]
            return pred, "new"
        else:
            pred = self.old_model.predict([sentence])[0]
            return pred, "old"
    
    def log_phase_metrics(self, phase: int, metrics: Dict) -> None:
        """Log metrics for a deployment phase."""
        self.phase_metrics[phase] = metrics
    
    def get_canary_report(self) -> str:
        """Get deployment report."""
        lines = ["Canary Deployment Report", "=" * 50]
        lines.append(f"Current Status: {self.status}")
        lines.append(f"Traffic to New Model: {self.traffic_percentage}%")
        
        if self.phase_metrics:
            lines.append("\nPhase Metrics:")
            for phase, metrics in sorted(self.phase_metrics.items()):
                lines.append(f"  Phase {phase}: {metrics}")
        
        return "\n".join(lines)


class ProductionMonitor:
    """Monitor model performance in production."""
    
    def __init__(self, train_label_dist: Dict[str, float], window_size: int = 1000):
        self.train_label_dist = train_label_dist
        self.window_size = window_size
        self.predictions_window = {"true": [], "pred": []}
    
    def record_prediction(self, true_tags: List[str], pred_tags: List[str]) -> None:
        """Record predictions in monitoring window."""
        self.predictions_window["true"].extend(true_tags)
        self.predictions_window["pred"].extend(pred_tags)
        
        # Keep only recent predictions
        if len(self.predictions_window["true"]) > self.window_size:
            self.predictions_window["true"] = self.predictions_window["true"][-self.window_size:]
            self.predictions_window["pred"] = self.predictions_window["pred"][-self.window_size:]
    
    def get_window_metrics(self) -> Dict:
        """Compute metrics for current monitoring window."""
        true_tags = self.predictions_window["true"]
        pred_tags = self.predictions_window["pred"]
        
        if not true_tags:
            return {
                "window_size": self.window_size,
                "accuracy": 0,
                "total_variation_distance": 0,
                "drift_detected": False
            }
        
        # Accuracy
        accuracy = sum(1 for t, p in zip(true_tags, pred_tags) if t == p) / len(true_tags)
        
        # Total Variation Distance
        from collections import Counter
        true_dist = Counter(true_tags)
        pred_dist = Counter(pred_tags)
        all_tags = set(true_dist.keys()) | set(pred_dist.keys())
        
        tvd = 0.5 * sum(
            abs(true_dist.get(tag, 0) / len(true_tags) - 
                pred_dist.get(tag, 0) / len(pred_tags))
            for tag in all_tags
        )
        
        drift = tvd > 0.1
        
        return {
            "window_size": len(true_tags),
            "accuracy": accuracy,
            "total_variation_distance": tvd,
            "drift_detected": drift
        }
