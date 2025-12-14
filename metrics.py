"""Evaluation metrics for NER models."""

from typing import List, Dict, Tuple
from collections import Counter, defaultdict
from preprocessing import extract_entities
from schema import Sentence


def token_level_metrics(true_tags: List[str], pred_tags: List[str]) -> Dict:
    """Compute token-level metrics."""
    accuracy = sum(1 for t, p in zip(true_tags, pred_tags) if t == p) / len(true_tags)
    
    # Per-tag metrics
    tag_metrics = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    
    for true_tag, pred_tag in zip(true_tags, pred_tags):
        if true_tag == pred_tag:
            tag_metrics[true_tag]["tp"] += 1
        else:
            tag_metrics[true_tag]["fn"] += 1
            tag_metrics[pred_tag]["fp"] += 1
    
    return {"accuracy": accuracy, "per_tag": dict(tag_metrics)}


def entity_level_metrics(
    test_sentences: List[Sentence],
    pred_tags: List[List[str]]
) -> Dict:
    """Compute entity-level metrics."""
    true_entities = []
    pred_entities = []
    
    for sentence, pred in zip(test_sentences, pred_tags):
        true_ent = extract_entities(sentence, [t.tag for t in sentence])
        pred_ent = extract_entities(sentence, pred)
        true_entities.extend(true_ent)
        pred_entities.extend(pred_ent)
    
    true_entities_set = set(true_entities)
    pred_entities_set = set(pred_entities)
    
    tp = len(true_entities_set & pred_entities_set)
    fp = len(pred_entities_set - true_entities_set)
    fn = len(true_entities_set - pred_entities_set)
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn
    }


def entity_type_metrics(
    test_sentences: List[Sentence],
    pred_tags: List[List[str]]
) -> Dict:
    """Compute per-entity-type metrics."""
    metrics = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "count": 0})
    
    for sentence, pred in zip(test_sentences, pred_tags):
        true_ent = extract_entities(sentence, [t.tag for t in sentence])
        pred_ent = extract_entities(sentence, pred)
        
        for start, end, ent_type in true_ent:
            metrics[ent_type]["count"] += 1
            if (start, end, ent_type) in pred_ent:
                metrics[ent_type]["tp"] += 1
            else:
                metrics[ent_type]["fn"] += 1
        
        for start, end, ent_type in pred_ent:
            if (start, end, ent_type) not in true_ent:
                metrics[ent_type]["fp"] += 1
    
    # Compute P/R/F1
    result = {}
    for ent_type, counts in metrics.items():
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        result[ent_type] = {
            "count": counts["count"],
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
    
    return result


def tag_distribution(tags: List[str]) -> Dict[str, float]:
    """Get tag distribution as percentages."""
    counter = Counter(tags)
    total = len(tags)
    return {tag: count / total for tag, count in counter.items()}


def format_metrics_table(metrics: Dict) -> str:
    """Format metrics as a readable table."""
    lines = []
    
    if "token" in metrics:
        lines.append("\nToken-Level Metrics:")
        lines.append(f"  Accuracy: {metrics['token']['accuracy']:.4f}")
        lines.append(f"  Precision (non-O): {metrics['token']['precision']:.4f}")
        lines.append(f"  Recall (non-O): {metrics['token']['recall']:.4f}")
        if 'micro' in metrics['token']:
            lines.append(f"  Micro F1: {metrics['token']['micro']['f1']:.4f}")
    
    if "entity" in metrics:
        lines.append("\nEntity-Level Metrics:")
        lines.append(f"  Precision: {metrics['entity']['precision']:.4f}")
        lines.append(f"  Recall: {metrics['entity']['recall']:.4f}")
        lines.append(f"  F1 Score: {metrics['entity']['f1']:.4f}")
    
    return "\n".join(lines)
