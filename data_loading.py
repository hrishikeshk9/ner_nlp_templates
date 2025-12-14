"""Data loading utilities for NER dataset."""

import re
from typing import List
from schema import Token, Sentence


def parse_dataset(raw_text: str) -> List[Sentence]:
    """
    Parse raw dataset text into sentences with tokens.
    
    Expected format:
    word1 POS1 TAG1
    word2 POS2 TAG2
    ...
    (empty line for sentence boundary)
    """
    sentences = []
    current_tokens = []
    
    for line in raw_text.strip().split('\n'):
        line = line.strip()
        
        if not line:
            if current_tokens:
                sentences.append(Sentence(current_tokens))
                current_tokens = []
        else:
            parts = line.split()
            if len(parts) >= 3:
                word = parts[0]
                pos = parts[1]
                tag = parts[2]
                current_tokens.append(Token(word, pos, tag))
    
    if current_tokens:
        sentences.append(Sentence(current_tokens))
    
    return sentences


def train_val_test_split(
    sentences: List[Sentence],
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42
) -> tuple:
    """
    Split dataset into train, validation, and test sets.
    
    Args:
        sentences: List of sentences
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train, val, test) sentence lists
    """
    import random
    
    random.seed(seed)
    shuffled = sentences.copy()
    random.shuffle(shuffled)
    
    n = len(shuffled)
    val_size = int(n * val_ratio)
    test_size = int(n * test_ratio)
    train_size = n - val_size - test_size
    
    train = shuffled[:train_size]
    val = shuffled[train_size:train_size + val_size]
    test = shuffled[train_size + val_size:]
    
    return train, val, test
