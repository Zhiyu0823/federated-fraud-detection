"""
Official federated evaluation (step 12's alternative / step 10):
loads the saved global model, selects its threshold on VALIDATION_PATH
only, then scores it ONCE on COMMON_TEST_PATH. This is the number that
counts for Objective 2 - the per-round numbers in federated_results.csv
are monitor-only and use a fixed threshold on each client's local
holdout, not the shared test set.
"""

import argparse
import os
import sys

import joblib
import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    VALIDATION_PATH,
    COMMON_TEST_PATH,
    SHARED_SCALER_PATH,
    MODELS_DIR,
    RESULTS_DIR,
)
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import (
    metrics_from_predictions,
    select_best_threshold,
    save_results,
)
from src.utils.model_registry import register_training_run, update_best_pointer

MODEL_PATH = os.path.join(MODELS_DIR, "federated_global_sgd.pkl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--description",
        default="",
        help="Short note on what was deliberately changed for this run "
             "(only recorded if this run creates a NEW version).",
    )
    args = parser.parse_args()

    scaler = load_scaler(SHARED_SCALER_PATH)
    model = joblib.load(MODEL_PATH)

    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    X_test, y_test = transform(pd.read_csv(COMMON_TEST_PATH), scaler)

    y_prob_val = model.predict_proba(X_val)[:, 1]
    threshold = select_best_threshold(y_val, y_prob_val)

    y_prob_test = model.predict_proba(X_test)[:, 1]
    row = metrics_from_predictions(
        y_test,
        y_prob_test,
        threshold,
        model_name="Federated SGD Logistic Regression (final)",
    )

    print(f"Selected threshold (on validation): {threshold}")
    print(f"Official F1 (on common test): {row['F1-score']}")
    print(f"Official FPR (on common test): {row['False Positive Rate']}")

    results_df = save_results(
        [row],
        os.path.join(RESULTS_DIR, "federated_final_results.csv"),
    )

    print("\nFederated Final (official) Results")
    print(results_df.to_string(index=False))

    version, is_new = register_training_run(
        model, row, description=args.description,
    )
    update_best_pointer()

    print(f"\nRegistered as version {version} (new version: {is_new})")


if __name__ == "__main__":
    main()
