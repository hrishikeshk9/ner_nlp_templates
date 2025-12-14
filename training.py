"""NER model implementations: Baseline and Improved."""

from typing import List, Dict, Tuple
from collections import Counter, defaultdict
import numpy as np
from schema import Token, Sentence
from preprocessing import token_features, iob2_fix, extract_entities

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction import DictVectorizer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class BaselineNER:
    """Baseline NER model using frequency-based tag assignment."""
    
    def __init__(self):
        self.tag_counts = Counter()
        self.word_tag_counts = defaultdict(Counter)
    
    def fit(self, sentences: List[Sentence]) -> None:
        """Train the baseline model."""
        for sentence in sentences:
            for token in sentence:
                self.tag_counts[token.tag] += 1
                self.word_tag_counts[token.word.lower()][token.tag] += 1
    
    def predict(self, sentences: List[Sentence]) -> List[List[str]]:
        """Predict tags for sentences."""
        predictions = []
        most_common_tag = self.tag_counts.most_common(1)[0][0]
        
        for sentence in sentences:
            pred_tags = []
            for token in sentence:
                word_lower = token.word.lower()
                if word_lower in self.word_tag_counts:
                    tag = self.word_tag_counts[word_lower].most_common(1)[0][0]
                else:
                    tag = most_common_tag
                pred_tags.append(tag)
            predictions.append(pred_tags)
        
        return predictions


class ImprovedNER:
    """Improved NER model using LogisticRegression with context features."""
    
    def __init__(self, window: int = 2, C: float = 1.0, max_iter: int = 200):
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn is required for ImprovedNER")
        
        self.window = window
        self.C = C
        self.max_iter = max_iter
        
        self.vectorizer = DictVectorizer()
        self.classifier = LogisticRegression(
            C=C,
            solver='lbfgs',
            max_iter=max_iter,
            multi_class='multinomial'
        )
        self.classes_ = None
    
    def fit(self, sentences: List[Sentence]) -> None:
        """Train the improved model."""
        X = []
        y = []
        
        for sentence in sentences:
            for token_idx in range(len(sentence)):
                features = token_features(sentence, token_idx, self.window)
                X.append(features)
                y.append(sentence[token_idx].tag)
        
        X_vec = self.vectorizer.fit_transform(X)
        self.classifier.fit(X_vec, y)
        self.classes_ = self.classifier.classes_
    
    def predict(self, sentences: List[Sentence]) -> List[List[str]]:
        """Predict tags for sentences."""
        predictions = []
        
        for sentence in sentences:
            X = []
            for token_idx in range(len(sentence)):
                features = token_features(sentence, token_idx, self.window)
                X.append(features)
            
            X_vec = self.vectorizer.transform(X)
            pred_tags = self.classifier.predict(X_vec).tolist()
            pred_tags = iob2_fix(pred_tags)
            predictions.append(pred_tags)
        
        return predictions


def evaluate_corpus(
    test_sentences: List[Sentence],
    predictions: List[List[str]]
) -> Dict:
    """
    Evaluate predictions against ground truth.
    
    Returns comprehensive metrics including token-level and entity-level scores.
    """
    true_tags = []
    pred_tags = []
    true_entities = []
    pred_entities = []
    
    for sentence, pred in zip(test_sentences, predictions):
        true_tags.extend([t.tag for t in sentence])
        pred_tags.extend(pred)
        
        true_ent = extract_entities(sentence, [t.tag for t in sentence])
        pred_ent = extract_entities(sentence, pred)
        true_entities.extend(true_ent)
        pred_entities.extend(pred_ent)
    
    # Token-level metrics
    token_accuracy = sum(1 for t, p in zip(true_tags, pred_tags) if t == p) / len(true_tags)
    
    # Micro-averaged F1
    from collections import Counter
    tp = sum(1 for t, p in zip(true_tags, pred_tags) if t == p and t != 'O')
    fp = sum(1 for p in pred_tags if p != 'O') - tp
    fn = sum(1 for t in true_tags if t != 'O') - tp
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_micro = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    # Entity-level metrics
    true_entities_set = set(true_entities)
    pred_entities_set = set(pred_entities)
    
    entity_tp = len(true_entities_set & pred_entities_set)
    entity_fp = len(pred_entities_set - true_entities_set)
    entity_fn = len(true_entities_set - pred_entities_set)
    
    entity_precision = entity_tp / (entity_tp + entity_fp) if (entity_tp + entity_fp) > 0 else 0
    entity_recall = entity_tp / (entity_tp + entity_fn) if (entity_tp + entity_fn) > 0 else 0
    entity_f1 = 2 * entity_precision * entity_recall / (entity_precision + entity_recall) if (entity_precision + entity_recall) > 0 else 0
    
    return {
        "token": {
            "accuracy": token_accuracy,
            "precision": precision,
            "recall": recall,
            "micro": {"f1": f1_micro, "precision": precision, "recall": recall}
        },
        "entity": {
            "precision": entity_precision,
            "recall": entity_recall,
            "f1": entity_f1,
            "tp": entity_tp,
            "fp": entity_fp,
            "fn": entity_fn
        }
    }


def predict_sentence_from_text(
    text: str,
    model: ImprovedNER
) -> List[Tuple[str, str, str]]:
    """
    Predict NER tags for raw text using a simple POS tagger.
    
    Returns list of (word, pos, tag) tuples.
    Note: This requires external POS tagger (e.g., nltk)
    """
    import nltk
    try:
        from nltk import pos_tag, word_tokenize
    except ImportError:
        # Fallback: simple tokenization
        words = text.split()
        return [(w, 'NN', 'O') for w in words]
    
    try:
        tokens = word_tokenize(text)
        pos_tags = pos_tag(tokens)
        
        # Create a minimal sentence for prediction
        sentence = Sentence([Token(word, pos, 'O') for word, pos in pos_tags])
        predictions = model.predict([sentence])[0]
        
        return [(word, pos, tag) for (word, pos), tag in zip(pos_tags, predictions)]
    except Exception as e:
        print(f"Error in text prediction: {e}")
        return [(w, 'NN', 'O') for w in text.split()]
