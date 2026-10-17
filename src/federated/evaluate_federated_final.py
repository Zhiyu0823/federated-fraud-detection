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
    NUM_ROUNDS,
)
from src.utils.logging_utils import log_audit_event
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import (
    metrics_from_predictions,
    select_best_threshold,
    save_results,
)
from src.utils.model_registry import load_index, register_training_run, update_best_pointer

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

    details = (
        f"official_F1={row['F1-score']}, official_FPR={row['False Positive Rate']}, "
        f"threshold={threshold}, evaluated_on=common_test"
    )
    if not is_new:
        # The registry records whether this rerun reproduced the version's F1.
        record = next(v for v in load_index()["versions"] if v["version"] == version)
        within = record["rerun_history"][-1].get("within_tolerance")
        details += f", check={'PASS' if within else 'FAIL'}"

    log_audit_event(
        "MODEL_REGISTERED" if is_new else "REPRODUCIBILITY_CHECK",
        round_number=NUM_ROUNDS,
        model_version=f"Federated SGD {version}",
        details=details,
    )

    print(f"\nRegistered as version {version} (new version: {is_new})")


if __name__ == "__main__":
    main()
