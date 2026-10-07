"""
Final evaluation of a federated scenario run.

Same procedure as the official evaluation: the threshold is chosen on the
validation split, then the model is scored once on the common test split.
Writes only to the scenario's own results folder. The model registry is
never touched, so scenario runs cannot change official versions.

Run with the scenario selected, for example:
    FL_SCENARIO=non_iid_label python -m src.federated.evaluate_scenario
"""

import json
import os
import sys

import joblib
import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    FL_SCENARIO,
    FL_RESULTS_DIR,
    FL_MODELS_DIR,
    VALIDATION_PATH,
    COMMON_TEST_PATH,
    SHARED_SCALER_PATH,
)
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import metrics_from_predictions, select_best_threshold


def main():
    os.makedirs(FL_RESULTS_DIR, exist_ok=True)
    model = joblib.load(os.path.join(FL_MODELS_DIR, "federated_global_sgd.pkl"))
    scaler = load_scaler(SHARED_SCALER_PATH)

    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    X_test, y_test = transform(pd.read_csv(COMMON_TEST_PATH), scaler)

    threshold = select_best_threshold(y_val, model.predict_proba(X_val)[:, 1])
    row = metrics_from_predictions(
        y_test,
        model.predict_proba(X_test)[:, 1],
        threshold,
        model_name=f"Federated SGD ({FL_SCENARIO})",
    )

    pd.DataFrame([row]).to_csv(os.path.join(FL_RESULTS_DIR, "federated_final_results.csv"), index=False)
    with open(os.path.join(FL_RESULTS_DIR, "federated_final_metrics.json"), "w") as f:
        json.dump({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in row.items()}, f, indent=2)

    print(f"{FL_SCENARIO}: threshold {threshold}, F1 {row['F1-score']}, FPR {row['False Positive Rate']}, ROC-AUC {row['ROC-AUC']}, PR-AUC {row['PR-AUC']}")


if __name__ == "__main__":
    main()
