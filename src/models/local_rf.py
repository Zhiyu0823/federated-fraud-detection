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
    metrics_from_predictions,
    select_best_threshold,
    pool_confusion_counts,
    save_results,
)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    scaler = load_scaler(SHARED_SCALER_PATH)

    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    X_test, y_test = transform(pd.read_csv(COMMON_TEST_PATH), scaler)

    results = []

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
        threshold = select_best_threshold(y_val, y_prob_val)

        y_prob_test = model.predict_proba(X_test)[:, 1]
        row = metrics_from_predictions(
            y_test,
            y_prob_test,
            threshold,
            model_name=f"{bank_name} Local RF",
        )

        print(f"{bank_name}: threshold={threshold}, F1={row['F1-score']}")

        results.append(row)

    pooled = pool_confusion_counts(results)
    pooled["Model"] = "Local RF (pooled baseline)"
    pooled["Threshold"] = "N/A"
    results.append(pooled)

    results_df = save_results(
        results, os.path.join(RESULTS_DIR, "local_rf_results.csv")
    )

    print("\nLocal RF Results")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
