import sys
import argparse
import pickle
import os
from data_processor  import DataProcessor
from feature_selector import FeatureSelector
from svm_classifier   import BinaryTreeSVM


def parse_args():
    parser = argparse.ArgumentParser(description="Train the NSL-KDD IDS")
    parser.add_argument("data",    type=str,   help="Path to NSL-KDD CSV file")
    parser.add_argument("--fast",  action="store_true",
                        help="Skip CSA, use default SVM parameters")
    parser.add_argument("--k",     type=int,   default=20,
                        help="Number of top features to select (default: 20)")
    parser.add_argument("--crows", type=int,   default=15,
                        help="CSA flock size (default: 15)")
    parser.add_argument("--iters", type=int,   default=30,
                        help="CSA iterations per SVM node (default: 30)")
    return parser.parse_args()


def main():
    args = parse_args()

    print("\n" + "=" * 55)
    print("  NSL-KDD Intrusion Detection System — Training")
    print("=" * 55)
    print(f"  Dataset   : {args.data}")
    print(f"  Top-K     : {args.k}")
    print(f"  Use CSA   : {not args.fast}")
    if not args.fast:
        print(f"  Crows     : {args.crows}")
        print(f"  CSA iters : {args.iters}")

    # Step 1 — Data Processing
    processor = DataProcessor(filepath=args.data)
    X_train, X_test, y_train, y_test = processor.load_and_prepare()

    # Step 2 — Feature Selection
    selector = FeatureSelector(top_k=args.k)
    X_train_sel = selector.fit_transform(X_train, y_train,
                                         processor.feature_columns)
    X_test_sel  = selector.transform(X_test)
    selector.save_importance_chart("feature_importances.png")

    # Step 3 — Train Binary Tree SVM with optional CSA
    classifier = BinaryTreeSVM(
        use_csa        = not args.fast,
        n_crows        = args.crows,
        csa_iterations = args.iters,
    )
    classifier.train(X_train_sel, y_train)

    # Step 4 — Evaluate on the held-out test set
    metrics = classifier.evaluate(X_test_sel, y_test)

    # Step 5 — Save everything the dashboard needs
    os.makedirs("models", exist_ok=True)
    bundle = {
        "processor" : processor,
        "selector"  : selector,
        "classifier": classifier,
    }
    with open("models/ids_model.pkl", "wb") as f:
        pickle.dump(bundle, f)

    print("\n  Model saved to models/ids_model.pkl")
    print("  Launch the dashboard with:  streamlit run dashboard.py\n")


if __name__ == "__main__":
    main()
