"""Model improvement utilities including hyperparameter search."""

from typing import List, Dict, Optional
from training import ImprovedNER, evaluate_corpus
from schema import Sentence


def simple_grid_search(
    train: List[Sentence],
    val: List[Sentence],
    Cs: List[float],
    windows: List[int]
) -> Dict:
    """
    Simple grid search for hyperparameters.
    
    Args:
        train: Training sentences
        val: Validation sentences
        Cs: List of C values to try
        windows: List of window sizes to try
        
    Returns:
        Dictionary with best model and hyperparameters
    """
    best_model = None
    best_score = 0
    best_params = {}
    
    for window in windows:
        for C in Cs:
            try:
                model = ImprovedNER(window=window, C=C, max_iter=200)
                model.fit(train)
                preds = model.predict(val)
                metrics = evaluate_corpus(val, preds)
                score = metrics["entity"]["f1"]
                
                if score > best_score:
                    best_score = score
                    best_model = model
                    best_params = {"window": window, "C": C}
                
                print(f"  window={window}, C={C}: Entity F1={score:.4f}")
            except Exception as e:
                print(f"  window={window}, C={C}: Failed - {str(e)[:50]}")
    
    return {
        "model": best_model,
        "window": best_params.get("window"),
        "C": best_params.get("C"),
        "score": best_score
    }
