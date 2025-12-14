"""Command-line interface for NER model."""

import argparse
import sys
from pathlib import Path
from data_loading import parse_dataset, train_val_test_split
from training import BaselineNER, ImprovedNER, evaluate_corpus
from metrics import format_metrics_table
from model_improvement import simple_grid_search
from drift_checking import check_label_drift


def main():
    parser = argparse.ArgumentParser(
        description="NER ML Lifecycle - Command Line Interface"
    )
    
    parser.add_argument(
        "--data",
        required=True,
        help="Path to dataset (CSV format)"
    )
    
    parser.add_argument(
        "--train-all",
        action="store_true",
        help="Train baseline and improved models"
    )
    
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Train baseline model only"
    )
    
    parser.add_argument(
        "--improved",
        action="store_true",
        help="Train improved model"
    )
    
    parser.add_argument(
        "--window",
        type=int,
        default=2,
        help="Context window size for improved model"
    )
    
    parser.add_argument(
        "--C",
        type=float,
        default=2.0,
        help="Regularization parameter C"
    )
    
    parser.add_argument(
        "--search",
        action="store_true",
        help="Run hyperparameter grid search"
    )
    
    parser.add_argument(
        "--drift",
        action="store_true",
        help="Check for data drift between train and test"
    )
    
    parser.add_argument(
        "--text",
        type=str,
        help="Predict tags for custom text (requires --improved model trained)"
    )
    
    parser.add_argument(
        "--save",
        type=str,
        help="Save trained model to file"
    )
    
    args = parser.parse_args()
    
    # Load data
    print(f"\n📂 Loading data from {args.data}...")
    data_path = Path(args.data)
    if not data_path.exists():
        print(f"❌ Error: File not found: {args.data}")
        sys.exit(1)
    
    with open(data_path) as f:
        sentences = parse_dataset(f.read())
    
    print(f"✓ Loaded {len(sentences)} sentences")
    
    # Split data
    print("\n📊 Splitting data (80-10-10)...")
    train, val, test = train_val_test_split(sentences)
    print(f"✓ Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    
    # Train models
    if args.train_all or args.baseline:
        print("\n🎯 Training baseline model...")
        baseline = BaselineNER()
        baseline.fit(train)
        baseline_preds = baseline.predict(test)
        baseline_metrics = evaluate_corpus(test, baseline_preds)
        print("✓ Baseline results:")
        print(format_metrics_table(baseline_metrics))
    
    if args.train_all or args.improved:
        print(f"\n🎯 Training improved model (window={args.window}, C={args.C})...")
        improved = ImprovedNER(window=args.window, C=args.C)
        improved.fit(train)
        improved_preds = improved.predict(test)
        improved_metrics = evaluate_corpus(test, improved_preds)
        print("✓ Improved results:")
        print(format_metrics_table(improved_metrics))
        
        if args.save:
            from deployment import ModelArtifact
            from datetime import datetime
            artifact = ModelArtifact(
                improved,
                version="1.0.0",
                metadata={
                    "hyperparams": {"window": args.window, "C": args.C},
                    "performance": improved_metrics,
                    "created_timestamp": datetime.utcnow().isoformat()
                }
            )
            artifact.save(args.save)
            print(f"\n✓ Model saved to {args.save}")
    
    # Hyperparameter search
    if args.search:
        print("\n🔍 Running hyperparameter grid search...")
        best = simple_grid_search(
            train=train,
            val=val,
            Cs=[0.5, 1.0, 2.0, 5.0],
            windows=[1, 2, 3]
        )
        print(f"\n✓ Best hyperparameters:")
        print(f"  Window: {best['window']}")
        print(f"  C: {best['C']}")
        print(f"  Validation F1: {best['score']:.4f}")
    
    # Drift detection
    if args.drift:
        print("\n⚠️  Checking for data drift...")
        drift = check_label_drift(train, test, threshold=0.1)
        print(f"✓ Total Variation Distance: {drift['tvd']:.4f}")
        print(f"✓ Drift Detected (threshold=0.1): {drift['drift']}")
    
    # Custom text prediction
    if args.text:
        print(f"\n📝 Predicting tags for: '{args.text}'")
        if 'improved' not in locals():
            print("❌ Error: Must train improved model first (use --improved)")
            sys.exit(1)
        
        try:
            from preprocessing import token_features
            from schema import Sentence, Token
            import nltk
            from nltk import pos_tag, word_tokenize
            
            tokens = word_tokenize(args.text)
            pos_tags = pos_tag(tokens)
            
            sent_tokens = [Token(w, p, 'O') for w, p in pos_tags]
            sentence = Sentence(sent_tokens)
            
            predictions = improved.predict([sentence])
            
            print("\n" + "="*50)
            print(f"{'Word':<15} {'POS':<8} {'NER Tag':<15}")
            print("="*50)
            for (word, pos), tag in zip(pos_tags, predictions[0]):
                print(f"{word:<15} {pos:<8} {tag:<15}")
            print("="*50)
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Tip: Install nltk with: pip install nltk")
    
    print("\n✨ Done!\n")


if __name__ == "__main__":
    main()
