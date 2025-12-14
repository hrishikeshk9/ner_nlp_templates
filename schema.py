"""Data schema definitions for NER task."""

from dataclasses import dataclass
from typing import List


@dataclass
class Token:
    """Represents a single token with its linguistic features."""
    word: str
    pos: str  # Part-of-speech tag
    tag: str  # NER tag (IOB2 format)


@dataclass
class Sentence:
    """Represents a sentence as a list of tokens."""
    tokens: List[Token]
    
    def __iter__(self):
        return iter(self.tokens)
    
    def __len__(self):
        return len(self.tokens)
    
    def __getitem__(self, idx):
        return self.tokens[idx]
