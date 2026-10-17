"""
Random Forest local-only benchmark (step 8: kept as an ADDITIONAL
benchmark, not part of the controlled Local/Centralized/Federated SGD
fairness comparison). Uses the same fixed splits and shared scaler as
every other model so results stay comparable.
"""

import os
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_TRAIN_PATHS,
    VALIDATION_PATH,
    COMMON_TEST_PATH,
    RF_PARAMS,
    RESULTS_DIR,
    MODELS_DIR,
    SHARED_SCALER_PATH,
)
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import (
    evaluate_operating_points,
    pool_confusion_counts,
    save_results,
    save_test_scores,
)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    scaler = load_scaler(SHARED_SCALER_PATH)

    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    X_test, y_test = transform(pd.read_csv(COMMON_TEST_PATH), scaler)

    results = []
    matched_results = []

    for bank_name, train_path in BANK_TRAIN_PATHS.items():
        print(f"\nTraining Local RF for {bank_name}...")

        X_train, y_train = transform(pd.read_csv(train_path), scaler)

        model = RandomForestClassifier(**RF_PARAMS)
        model.fit(X_train, y_train)

        joblib.dump(
            model,
            os.path.join(MODELS_DIR, f"{bank_name}_local_rf.pkl"),
        )

        y_prob_val = model.predict_proba(X_val)[:, 1]
        y_prob_test = model.predict_proba(X_test)[:, 1]
        row, matched = evaluate_operating_points(
            y_val, y_prob_val, y_test, y_prob_test, model_name=f"{bank_name} Local RF",
        )
        save_test_scores(
            os.path.join(RESULTS_DIR, "test_scores", f"local_rf_{bank_name}.npz"),
            y_prob_test, row, matched,
        )

        print(f"{bank_name}: threshold={row['Threshold']}, F1={row['F1-score']}")

        results.append(row)
        matched_results.append(matched)

    for rows in (results, matched_results):
        pooled = pool_confusion_counts(rows)
        pooled["Model"] = "Local RF (pooled baseline)"
        pooled["Threshold"] = "N/A"
        rows.append(pooled)

    results_df = save_results(
        results, os.path.join(RESULTS_DIR, "local_rf_results.csv")
    )
    save_results(matched_results, os.path.join(RESULTS_DIR, "local_rf_matched_recall_results.csv"))

    print("\nLocal RF Results")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
