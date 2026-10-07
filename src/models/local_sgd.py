"""
Local-only SGD baseline (step 5 of "start now" / step 7 of the restart
plan) - one independent SGDClassifier per simulated bank, trained ONLY
on that bank's training partition, using the shared scaler and the
shared validation set for threshold selection, evaluated once on the
shared common_test set.

This is part of the CONTROLLED comparison: Local SGD vs Centralized SGD
vs Federated SGD all use the same algorithm, preprocessing, and splits,
so differences in results reflect the training paradigm, not the model.
"""

import os
import sys

import pandas as pd
from sklearn.linear_model import SGDClassifier

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_TRAIN_PATHS,
    VALIDATION_PATH,
    COMMON_TEST_PATH,
    SGD_BASE_PARAMS,
    RESULTS_DIR,
    SHARED_SCALER_PATH,
)
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.imbalance import compute_dampened_class_weight
from src.utils.evaluation import (
    metrics_from_predictions,
    select_best_threshold,
    pool_confusion_counts,
    save_results,
)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    scaler = load_scaler(SHARED_SCALER_PATH)

    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    X_test, y_test = transform(pd.read_csv(COMMON_TEST_PATH), scaler)

    results = []

    for bank_name, train_path in BANK_TRAIN_PATHS.items():
        print(f"\nTraining Local SGD for {bank_name}...")

        X_train, y_train = transform(pd.read_csv(train_path), scaler)

        class_weight = compute_dampened_class_weight(y_train)
        model = SGDClassifier(**SGD_BASE_PARAMS, class_weight=class_weight)
        model.fit(X_train, y_train)

        y_prob_val = model.predict_proba(X_val)[:, 1]
        threshold = select_best_threshold(y_val, y_prob_val)

        y_prob_test = model.predict_proba(X_test)[:, 1]
        row = metrics_from_predictions(
            y_test,
            y_prob_test,
            threshold,
            model_name=f"{bank_name} Local SGD",
        )

        print(f"{bank_name}: threshold={threshold}, F1={row['F1-score']}")

        results.append(row)

    pooled = pool_confusion_counts(results)
    pooled["Model"] = "Local SGD (pooled baseline)"
    pooled["Threshold"] = "N/A"
    results.append(pooled)

    results_df = save_results(
        results, os.path.join(RESULTS_DIR, "local_sgd_results.csv")
    )

    print("\nLocal SGD Results")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
