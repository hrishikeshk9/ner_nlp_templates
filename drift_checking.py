"""Data drift detection utilities."""

from typing import List, Dict
from collections import Counter
from schema import Sentence


def label_distribution(sentences: List[Sentence]) -> Dict[str, float]:
    """
    Compute label distribution in dataset.
    
    Returns dictionary of {tag: proportion}
    """
    tags = []
    for sentence in sentences:
        for token in sentence:
            tags.append(token.tag)
    
    if not tags:
        return {}
    
    counter = Counter(tags)
    total = len(tags)
    return {tag: count / total for tag, count in counter.items()}


def check_label_drift(
    train: List[Sentence],
    test: List[Sentence],
    threshold: float = 0.1
) -> Dict:
    """
    Check for distribution shift between train and test sets.
    
    Uses Total Variation Distance (TVD).
    
    Args:
        train: Training sentences
        test: Test sentences
        threshold: TVD threshold for drift detection
        
    Returns:
        Dictionary with TVD and drift detection flag
    """
    train_dist = label_distribution(train)
    test_dist = label_distribution(test)
    
    # Compute Total Variation Distance
    all_tags = set(train_dist.keys()) | set(test_dist.keys())
    tvd = 0.5 * sum(
        abs(train_dist.get(tag, 0) - test_dist.get(tag, 0))
        for tag in all_tags
    )
    
    drift_detected = tvd > threshold
    
    return {
        "tvd": tvd,
        "drift": drift_detected,
        "threshold": threshold,
        "train_dist": train_dist,
        "test_dist": test_dist
    }
