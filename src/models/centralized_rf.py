"""
Random Forest centralized benchmark (step 8: additional benchmark,
not part of the controlled SGD fairness comparison). Same fixed
splits and shared scaler as every other model.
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
    TRAIN_PATH,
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
    save_results,
    save_test_scores,
)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    scaler = load_scaler(SHARED_SCALER_PATH)

    X_train, y_train = transform(pd.read_csv(TRAIN_PATH), scaler)
    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    X_test, y_test = transform(pd.read_csv(COMMON_TEST_PATH), scaler)

    print("\nTraining Centralized RF...")

    model = RandomForestClassifier(**RF_PARAMS)
    model.fit(X_train, y_train)

    joblib.dump(model, os.path.join(MODELS_DIR, "centralized_rf.pkl"))

    y_prob_val = model.predict_proba(X_val)[:, 1]
    y_prob_test = model.predict_proba(X_test)[:, 1]
    row, matched = evaluate_operating_points(
        y_val, y_prob_val, y_test, y_prob_test, model_name="Centralized RF",
    )
    save_test_scores(os.path.join(RESULTS_DIR, "test_scores", "centralized_rf.npz"), y_prob_test, row, matched)

    print(f"threshold={row['Threshold']}, F1={row['F1-score']}")

    results_df = save_results(
        [row], os.path.join(RESULTS_DIR, "centralized_rf_results.csv")
    )
    save_results([matched], os.path.join(RESULTS_DIR, "centralized_rf_matched_recall_results.csv"))

    print("\nCentralized RF Results")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
