"""Package initialization for NER project."""

__version__ = "2.0.0"
__author__ = "ML Team"

from .schema import Token, Sentence
from .data_loading import parse_dataset, train_val_test_split
from .preprocessing import token_features, iob2_fix, extract_entities
from .training import BaselineNER, ImprovedNER, evaluate_corpus
from .metrics import token_level_metrics, entity_level_metrics, format_metrics_table
from .deployment import ModelArtifact, CanaryDeploymentStrategy, ProductionMonitor

__all__ = [
    "Token",
    "Sentence",
    "parse_dataset",
    "train_val_test_split",
    "token_features",
    "iob2_fix",
    "extract_entities",
    "BaselineNER",
    "ImprovedNER",
    "evaluate_corpus",
    "token_level_metrics",
    "entity_level_metrics",
    "format_metrics_table",
    "ModelArtifact",
    "CanaryDeploymentStrategy",
    "ProductionMonitor",
]
