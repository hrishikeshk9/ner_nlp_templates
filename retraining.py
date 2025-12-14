"""Model retraining utilities."""

from typing import List, Dict
from training import ImprovedNER, evaluate_corpus
from schema import Sentence


def retrain_model(
    old_model: ImprovedNER,
    new_train_data: List[Sentence],
    validation_data: List[Sentence],
    hyperparams: Dict = None
) -> Dict:
    """
    Retrain a model with new data.
    
    Args:
        old_model: Previous model to compare against
        new_train_data: New training data
        validation_data: Validation data for evaluation
        hyperparams: Optional hyperparameters for new model
        
    Returns:
        Dictionary with new model and performance comparison
    """
    if hyperparams is None:
        hyperparams = {
            "window": old_model.window,
            "C": old_model.C,
            "max_iter": 200
        }
    
    # Train new model
    new_model = ImprovedNER(**hyperparams)
    new_model.fit(new_train_data)
    
    # Evaluate
    old_preds = old_model.predict(validation_data)
    new_preds = new_model.predict(validation_data)
    
    old_metrics = evaluate_corpus(validation_data, old_preds)
    new_metrics = evaluate_corpus(validation_data, new_preds)
    
    improvement = new_metrics["entity"]["f1"] - old_metrics["entity"]["f1"]
    
    return {
        "model": new_model,
        "old_f1": old_metrics["entity"]["f1"],
        "new_f1": new_metrics["entity"]["f1"],
        "improvement": improvement,
        "hyperparams": hyperparams
    }
