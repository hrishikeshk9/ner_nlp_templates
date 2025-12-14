"""Preprocessing and feature engineering utilities."""

import re
from typing import List, Dict, Tuple
from schema import Token, Sentence


def token_features(sentence: Sentence, token_idx: int, window: int = 2) -> Dict[str, str]:
    """
    Extract features for a token including context window.
    
    Args:
        sentence: The sentence containing the token
        token_idx: Index of the target token
        window: Context window size (includes both sides)
        
    Returns:
        Dictionary of features
    """
    features = {}
    
    # Target token features
    token = sentence[token_idx]
    features['word'] = token.word.lower()
    features['pos'] = token.pos
    
    # Word shape features
    features['is_capitalized'] = token.word[0].isupper() if token.word else False
    features['is_all_caps'] = token.word.isupper() if token.word else False
    features['is_digit'] = token.word.isdigit()
    
    # Context features
    for i in range(1, window + 1):
        # Previous tokens
        if token_idx - i >= 0:
            prev_token = sentence[token_idx - i]
            features[f'word-{i}'] = prev_token.word.lower()
            features[f'pos-{i}'] = prev_token.pos
        
        # Next tokens
        if token_idx + i < len(sentence):
            next_token = sentence[token_idx + i]
            features[f'word+{i}'] = next_token.word.lower()
            features[f'pos+{i}'] = next_token.pos
    
    return features


def iob2_fix(tags: List[str]) -> List[str]:
    """
    Fix invalid IOB2 sequences (e.g., I-X following O should be B-X).
    
    Args:
        tags: List of IOB2 tags
        
    Returns:
        Fixed list of IOB2 tags
    """
    fixed = []
    
    for i, tag in enumerate(tags):
        if tag.startswith('I-'):
            if i == 0:
                # I-tag at start should be B-tag
                fixed.append('B-' + tag[2:])
            elif fixed[i-1] == 'O' or not fixed[i-1].endswith(tag[2:]):
                # I-tag after O or different entity type should be B-tag
                fixed.append('B-' + tag[2:])
            else:
                fixed.append(tag)
        else:
            fixed.append(tag)
    
    return fixed


def extract_entities(sentence: Sentence, tags: List[str]) -> List[Tuple[int, int, str]]:
    """
    Extract entities from IOB2 tagged sentence.
    
    Args:
        sentence: The sentence
        tags: IOB2 tags for each token
        
    Returns:
        List of (start_idx, end_idx, entity_type) tuples
    """
    entities = []
    current_entity = None
    start_idx = 0
    
    for i, tag in enumerate(tags):
        if tag == 'O':
            if current_entity:
                entities.append((start_idx, i, current_entity))
                current_entity = None
        else:
            prefix, entity_type = tag.split('-', 1)
            if prefix == 'B':
                if current_entity:
                    entities.append((start_idx, i, current_entity))
                current_entity = entity_type
                start_idx = i
            elif prefix == 'I':
                if current_entity != entity_type:
                    if current_entity:
                        entities.append((start_idx, i, current_entity))
                    current_entity = entity_type
                    start_idx = i
    
    if current_entity:
        entities.append((start_idx, len(tags), current_entity))
    
    return entities
