"""
Local-only baseline - one independent model per simulated bank (SGD by
default; the MLP extension with MODEL_FAMILY="mlp", files then named
local_mlp_*), trained ONLY on that bank's training partition, using the shared
scaler and the shared validation set for epoch and threshold selection,
evaluated once on the shared common_test set.

Part of the CONTROLLED comparison (Local vs Centralized vs Federated SGD).
The three share the classifier, hyperparameters, class-weight method,
preprocessing, initial parameters, training budget (one pass per
epoch/round, at most MAX_EPOCHS), epoch/round selection rule and
threshold procedure (src/models/sgd_training.py). They differ in the
training paradigm - which data each model learns from, and FedAvg
averaging between passes for the federated model.

Writes to FL_RESULTS_DIR (results/ for the official run, the scenario
folder for multi-seed runs):
  local_sgd_results.csv                  per bank + pooled baseline (official thresholds)
  local_sgd_matched_recall_results.csv   per bank + pooled, matched-recall thresholds
  local_sgd_epoch_history.csv            validation curve per bank and epoch
  test_scores/local_sgd_<bank>.npz       test scores for paired bootstrap
"""

import os
import sys

import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_TRAIN_PATHS,
    VALIDATION_PATH,
    COMMON_TEST_PATH,
    FL_RESULTS_DIR,
    SHARED_SCALER_PATH,
)
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.imbalance import compute_dampened_class_weight
from src.models.sgd_training import bank_stream
from src.models.model_family import LOCAL_POOLED_LABEL, LOCAL_PREFIX, local_label, trainer
from src.utils.evaluation import (
    evaluate_operating_points,
    fraud_scores,
    score_scale,
    pool_confusion_counts,
    save_results,
    save_test_scores,
)


def _pooled(rows, label):
    pooled = pool_confusion_counts(rows)
    pooled["Model"] = label
    pooled["Threshold"] = "N/A"
    pooled["Selected Epoch"] = "N/A"
    return pooled


def main():
    scaler = load_scaler(SHARED_SCALER_PATH)

    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    X_test, y_test = transform(pd.read_csv(COMMON_TEST_PATH), scaler)

    official_rows, matched_rows, history_rows = [], [], []

    for bank_name, train_path in BANK_TRAIN_PATHS.items():
        print(f"\nTraining {local_label(bank_name)}...")

        X_train, y_train = transform(pd.read_csv(train_path), scaler)

        model, best_epoch, history = trainer.train_with_validation(
            compute_dampened_class_weight(y_train),
            X_train, y_train, X_val, y_val,
            stream=bank_stream(bank_name),
        )
        history_rows += [{"Bank": bank_name, **row, "Selected": row["Epoch"] == best_epoch} for row in history]

        score_test = fraud_scores(model, X_test)
        official, matched = evaluate_operating_points(
            y_val, fraud_scores(model, X_val), y_test, score_test,
            model_name=local_label(bank_name), scale=score_scale(model),
        )
        for row in (official, matched):
            row["Selected Epoch"] = best_epoch
        save_test_scores(
            os.path.join(FL_RESULTS_DIR, "test_scores", f"{LOCAL_PREFIX}_{bank_name}.npz"),
            score_test, official, matched,
        )

        print(f"{bank_name}: epoch={best_epoch}, threshold={official['Threshold']:.4f} (log-odds), F1={official['F1-score']}")

        official_rows.append(official)
        matched_rows.append(matched)

    official_rows.append(_pooled(official_rows, LOCAL_POOLED_LABEL))
    matched_rows.append(_pooled(matched_rows, LOCAL_POOLED_LABEL))

    results_df = save_results(official_rows, os.path.join(FL_RESULTS_DIR, f"{LOCAL_PREFIX}_results.csv"))
    save_results(matched_rows, os.path.join(FL_RESULTS_DIR, f"{LOCAL_PREFIX}_matched_recall_results.csv"))
    save_results(history_rows, os.path.join(FL_RESULTS_DIR, f"{LOCAL_PREFIX}_epoch_history.csv"))

    print(f"\n{LOCAL_POOLED_LABEL.split(' (')[0]} Results")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
