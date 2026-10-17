"""
Selects and evaluates the final federated model from its round checkpoints.
Shared by the official evaluation (evaluate_federated_final.py) and the
scenario evaluation (evaluate_scenario.py), so both follow one procedure:

  1. Score every round's global model on the VALIDATION set.
  2. Keep the round with the best validation CHECKPOINT_SELECTION_METRIC
     (same rule as the Local/Centralized SGD epoch selection).
  3. Choose its thresholds on validation (F1-optimal and matched-recall),
     on the log-odds scale (evaluation.fraud_scores).
  4. Score the common test set once per threshold.

Writes to FL_RESULTS_DIR / FL_MODELS_DIR:
  federated_results.csv                  validation curve, one row per round
  federated_final_results.csv            official result of the selected round
  federated_matched_recall_results.csv   matched-recall result
  test_scores/federated.npz              test scores for paired bootstrap
  federated_global_<family>.pkl          the selected model
"""

import glob
import os
import re
import shutil
import sys

import joblib
import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    CHECKPOINT_SELECTION_METRIC,
    COMMON_TEST_PATH,
    FL_CHECKPOINT_DIR,
    FL_MODELS_DIR,
    FL_RESULTS_DIR,
    MODEL_FAMILY,
    SHARED_SCALER_PATH,
    VALIDATION_PATH,
)
from src.models.sgd_training import select_best_checkpoint, validation_scores  # family-independent
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import (
    evaluate_operating_points,
    fraud_scores,
    score_scale,
    metrics_from_predictions,
    save_results,
    save_test_scores,
    select_best_threshold,
)

SELECTED_MODEL_PATH = os.path.join(FL_MODELS_DIR, f"federated_global_{MODEL_FAMILY}.pkl")


def load_checkpoints(checkpoint_dir=FL_CHECKPOINT_DIR):
    paths = glob.glob(os.path.join(checkpoint_dir, "global_round_*.pkl"))
    if not paths:
        raise FileNotFoundError(f"No round checkpoints in {checkpoint_dir} - run federated training first.")
    rounds = sorted((int(re.search(r"(\d+)\.pkl$", p).group(1)), p) for p in paths)
    return [(number, path, joblib.load(path)) for number, path in rounds]


def validation_curve(checkpoints, X_val, y_val, model_name):
    """
    Per-round validation scores. The F1/FPR columns use each round's own
    validation-F1 threshold, so they describe validation behaviour only.
    """
    rows = []
    for number, _, model in checkpoints:
        score = fraud_scores(model, X_val)
        scores = validation_scores(model, X_val, y_val)
        at_threshold = metrics_from_predictions(y_val, score, select_best_threshold(y_val, score))
        rows.append({
            "Round": number,
            "Model": model_name,
            **{k: at_threshold[k] for k in ["Threshold", "Accuracy", "Precision", "Recall", "F1-score",
                                             "False Positive Rate", "TP", "TN", "FP", "FN"]},
            "PR-AUC": scores["PR-AUC"],
            "ROC-AUC": scores["ROC-AUC"],
            "Loss": scores["Loss"],
            "Data": "validation",
        })
    return rows


def select_and_evaluate(model_name):
    scaler = load_scaler(SHARED_SCALER_PATH)
    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    X_test, y_test = transform(pd.read_csv(COMMON_TEST_PATH), scaler)

    checkpoints = load_checkpoints()
    curve = validation_curve(checkpoints, X_val, y_val, model_name)
    best = select_best_checkpoint(curve)
    selected_round, selected_path, model = checkpoints[best]
    for row in curve:
        row["Selected"] = row["Round"] == selected_round

    score_test = fraud_scores(model, X_test)
    official, matched = evaluate_operating_points(
        y_val, fraud_scores(model, X_val), y_test, score_test, model_name, scale=score_scale(model),
    )
    for row in (official, matched):
        row["Selected Round"] = selected_round
        row["Selection Metric"] = f"validation {CHECKPOINT_SELECTION_METRIC}"

    save_results(curve, os.path.join(FL_RESULTS_DIR, "federated_results.csv"))
    save_results([official], os.path.join(FL_RESULTS_DIR, "federated_final_results.csv"))
    save_results([matched], os.path.join(FL_RESULTS_DIR, "federated_matched_recall_results.csv"))
    save_test_scores(os.path.join(FL_RESULTS_DIR, "test_scores", "federated.npz"), score_test, official, matched)
    shutil.copy(selected_path, SELECTED_MODEL_PATH)

    return {
        "model": model,
        "selected_round": selected_round,
        "rounds_available": len(checkpoints),
        "official": official,
        "matched": matched,
    }
