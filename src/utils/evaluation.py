"""
One shared evaluation function used by every model (local, centralized,
federated, RF benchmark, anomaly detection) so that metrics are computed
identically everywhere - step 11 of the restart plan.
"""

import sys
import os

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import CANDIDATE_THRESHOLDS


def metrics_from_predictions(y_true, y_prob, threshold, model_name=None):
    """
    Compute the full metric set for one (y_true, y_prob) pair at one
    threshold. Used for local/centralized/RF evaluation on the shared
    validation or common_test set.
    """

    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1],
    ).ravel()

    metrics = metrics_from_confusion_counts(tp=tp, tn=tn, fp=fp, fn=fn)

    metrics["Threshold"] = threshold
    metrics["ROC-AUC"] = round(float(roc_auc_score(y_true, y_prob)), 4)
    metrics["PR-AUC"] = round(
        float(average_precision_score(y_true, y_prob)), 4
    )

    if model_name is not None:
        metrics = {"Model": model_name, **metrics}

    return metrics


def metrics_from_confusion_counts(tp, tn, fp, fn):
    """
    Compute accuracy/precision/recall/F1/FPR directly from pooled
    confusion-matrix counts. This is the mathematically correct way to
    aggregate metrics across federated clients (step 12) - averaging
    each client's own F1 is NOT equivalent to this.
    """

    tp, tn, fp, fn = int(tp), int(tn), int(fp), int(fn)
    total = tp + tn + fp + fn

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-score": round(f1, 4),
        "False Positive Rate": round(fpr, 4),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def select_best_threshold(y_true_val, y_prob_val, metric="F1-score"):
    """
    Pick the threshold (from CANDIDATE_THRESHOLDS) that maximizes
    `metric` on the VALIDATION set only. The test set must never be
    used to pick a threshold (step 10).
    """

    best_threshold = None
    best_score = -1.0

    for threshold in CANDIDATE_THRESHOLDS:
        candidate = metrics_from_predictions(
            y_true_val, y_prob_val, threshold,
        )

        if candidate[metric] > best_score:
            best_score = candidate[metric]
            best_threshold = threshold

    return best_threshold


def pool_confusion_counts(rows):
    """
    Sum TP/TN/FP/FN across multiple result rows (e.g. Bank A/B/C local
    models) to compute one pooled "local baseline" - step 16.
    """

    total_tp = sum(row["TP"] for row in rows)
    total_tn = sum(row["TN"] for row in rows)
    total_fp = sum(row["FP"] for row in rows)
    total_fn = sum(row["FN"] for row in rows)

    pooled = metrics_from_confusion_counts(
        tp=total_tp, tn=total_tn, fp=total_fp, fn=total_fn,
    )

    return pooled


def save_results(results, path):
    results_df = pd.DataFrame(results)
    results_df.to_csv(path, index=False)
    return results_df
