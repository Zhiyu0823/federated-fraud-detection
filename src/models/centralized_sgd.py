"""
Centralized baseline - one model (SGD by default; the MLP extension with
MODEL_FAMILY="mlp", files then named centralized_mlp_*) trained on the full pooled
training portion (all banks combined), using the shared scaler, the
shared epoch/round selection rule and validation-only thresholds, and
the shared common_test set.

Part of the controlled Local vs Centralized vs Federated comparison -
same training procedure as local_sgd.py and the federated model
(src/models/sgd_training.py).

Writes to FL_RESULTS_DIR / FL_MODELS_DIR:
  centralized_sgd_results.csv, centralized_sgd_matched_recall_results.csv,
  centralized_sgd_epoch_history.csv, test_scores/centralized_sgd.npz,
  centralized_sgd.pkl
"""

import os
import sys

import joblib
import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    TRAIN_PATH,
    VALIDATION_PATH,
    COMMON_TEST_PATH,
    FL_MODELS_DIR,
    FL_RESULTS_DIR,
    SHARED_SCALER_PATH,
)
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.imbalance import compute_dampened_class_weight
from src.models.sgd_training import CENTRALIZED_STREAM
from src.models.model_family import CENTRALIZED_LABEL, CENTRALIZED_PREFIX, trainer
from src.utils.evaluation import (
    evaluate_operating_points,
    fraud_scores,
    score_scale,
    save_results,
    save_test_scores,
)


def main():
    os.makedirs(FL_MODELS_DIR, exist_ok=True)

    scaler = load_scaler(SHARED_SCALER_PATH)

    X_train, y_train = transform(pd.read_csv(TRAIN_PATH), scaler)
    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    X_test, y_test = transform(pd.read_csv(COMMON_TEST_PATH), scaler)

    print(f"\nTraining {CENTRALIZED_LABEL}...")

    model, best_epoch, history = trainer.train_with_validation(
        compute_dampened_class_weight(y_train),
        X_train, y_train, X_val, y_val,
        stream=CENTRALIZED_STREAM,
    )
    joblib.dump(model, os.path.join(FL_MODELS_DIR, f"{CENTRALIZED_PREFIX}.pkl"))

    score_test = fraud_scores(model, X_test)
    official, matched = evaluate_operating_points(
        y_val, fraud_scores(model, X_val), y_test, score_test,
        model_name=CENTRALIZED_LABEL, scale=score_scale(model),
    )
    for row in (official, matched):
        row["Selected Epoch"] = best_epoch
    save_test_scores(os.path.join(FL_RESULTS_DIR, "test_scores", f"{CENTRALIZED_PREFIX}.npz"), score_test, official, matched)

    print(f"epoch={best_epoch}, threshold={official['Threshold']:.4f} (log-odds), F1={official['F1-score']}")

    results_df = save_results([official], os.path.join(FL_RESULTS_DIR, f"{CENTRALIZED_PREFIX}_results.csv"))
    save_results([matched], os.path.join(FL_RESULTS_DIR, f"{CENTRALIZED_PREFIX}_matched_recall_results.csv"))
    save_results(
        [{**row, "Selected": row["Epoch"] == best_epoch} for row in history],
        os.path.join(FL_RESULTS_DIR, f"{CENTRALIZED_PREFIX}_epoch_history.csv"),
    )

    print(f"\n{CENTRALIZED_LABEL} Results")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
