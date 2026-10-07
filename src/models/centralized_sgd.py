"""
Centralized SGD baseline - one SGDClassifier trained on the full
pooled training portion (all banks combined), using the shared scaler,
validation-only threshold selection, and the shared common_test set.

Part of the controlled Local vs Centralized vs Federated comparison -
same algorithm (SGDClassifier) as local_sgd.py and the federated model.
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
    TRAIN_PATH,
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
    save_results,
)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    scaler = load_scaler(SHARED_SCALER_PATH)

    X_train, y_train = transform(pd.read_csv(TRAIN_PATH), scaler)
    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    X_test, y_test = transform(pd.read_csv(COMMON_TEST_PATH), scaler)

    print("\nTraining Centralized SGD...")

    class_weight = compute_dampened_class_weight(y_train)
    model = SGDClassifier(**SGD_BASE_PARAMS, class_weight=class_weight)
    model.fit(X_train, y_train)

    import joblib
    joblib.dump(model, os.path.join("models", "centralized_sgd.pkl"))

    y_prob_val = model.predict_proba(X_val)[:, 1]
    threshold = select_best_threshold(y_val, y_prob_val)

    y_prob_test = model.predict_proba(X_test)[:, 1]
    row = metrics_from_predictions(
        y_test,
        y_prob_test,
        threshold,
        model_name="Centralized SGD",
    )

    print(f"threshold={threshold}, F1={row['F1-score']}")

    results_df = save_results(
        [row], os.path.join(RESULTS_DIR, "centralized_sgd_results.csv")
    )

    print("\nCentralized SGD Results")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
