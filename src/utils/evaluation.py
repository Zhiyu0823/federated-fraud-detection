"""
One shared evaluation function used by every model (local, centralized,
federated, RF benchmark, anomaly detection) so that metrics are computed
identically everywhere - step 11 of the restart plan.
"""

import sys
import os

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import MATCHED_RECALL_TARGET


def fraud_scores(model, X):
    """
    Score used for ranking and thresholding (higher = more likely fraud).

    Linear SGD models are scored by their log-odds (decision_function).
    Their predict_proba saturates to exactly 1.0 once the log-odds exceed
    ~37, which here happens for dozens of test transactions - erasing the
    ranking among the most suspicious ones and forcing thresholds such as
    0.999999999 or 1.0. Thresholding the log-odds is equivalent to
    thresholding the probability, without that loss of resolution.
    The MLP extension is scored by its output-layer log-odds for the same
    reason. Other models (Random Forest) are scored by predicted probability.
    """
    if hasattr(model, "coefs_"):
        return mlp_log_odds(model, X)
    if hasattr(model, "coef_") and hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def mlp_log_odds(model, X):
    """Pre-sigmoid output of a binary MLPClassifier with ReLU hidden layers."""
    activation = np.asarray(X, dtype=np.float64)
    last = len(model.coefs_) - 1
    for index, (weights, bias) in enumerate(zip(model.coefs_, model.intercepts_)):
        activation = activation @ weights + bias
        if index < last:
            activation = np.maximum(activation, 0)
    return activation.ravel()


def score_scale(model):
    return "log-odds" if hasattr(model, "coef_") or hasattr(model, "coefs_") else "probability"


def probability_threshold(threshold, scale):
    """Probability equivalent of a threshold, for display only."""
    return float(expit(threshold)) if scale == "log-odds" else float(threshold)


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

    # FPR keeps 6 decimals: at ~0.0002 four decimals leave one significant
    # digit. Comparisons should still use the raw counts (fpr_from_counts).
    return {
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-score": round(f1, 4),
        "False Positive Rate": round(fpr, 6),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


def _validation_curve(y_true_val, y_prob_val):
    """
    Precision/recall at every distinct validation score. Element i of
    each array corresponds to predicting fraud when score >= thresholds[i];
    thresholds are increasing, recall is non-increasing.
    """
    precision, recall, thresholds = precision_recall_curve(y_true_val, y_prob_val)
    return precision[:-1], recall[:-1], thresholds


def select_best_threshold(y_true_val, y_prob_val):
    """
    Threshold that maximises F1 on the VALIDATION set, searched over every
    distinct validation score (the precision-recall curve) rather than a
    fixed candidate list. Ties go to the highest threshold (fewest alerts).
    The test set must never be used to pick a threshold.
    """
    precision, recall, thresholds = _validation_curve(y_true_val, y_prob_val)
    denominator = precision + recall
    f1 = np.divide(
        2 * precision * recall, denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best])


def select_threshold_for_recall(y_true_val, y_prob_val, target_recall=MATCHED_RECALL_TARGET):
    """
    Highest threshold whose VALIDATION recall is still >= target_recall.
    Because recall and FPR both fall as the threshold rises, this is the
    lowest-FPR operating point that meets the recall target on validation.
    """
    _, recall, thresholds = _validation_curve(y_true_val, y_prob_val)
    eligible = np.flatnonzero(recall >= target_recall)
    return float(thresholds[eligible[-1]])


def evaluate_operating_points(y_val, score_val, y_test, score_test, model_name, scale="probability"):
    """
    Official (validation-F1) and matched-recall results for one model.
    Both thresholds are chosen on validation; the test set is scored once
    per threshold. `scale` names the score the thresholds apply to (see
    fraud_scores). Returns (official_row, matched_recall_row).
    """
    threshold = select_best_threshold(y_val, score_val)
    official = metrics_from_predictions(y_test, score_test, threshold, model_name=model_name)

    matched_threshold = select_threshold_for_recall(y_val, score_val)
    matched = metrics_from_predictions(y_test, score_test, matched_threshold, model_name=model_name)
    matched["Target Recall (validation)"] = MATCHED_RECALL_TARGET

    for row in (official, matched):
        row["Score"] = scale
        row["Threshold (probability)"] = probability_threshold(row["Threshold"], scale)

    return official, matched


def fpr_from_counts(fp, tn):
    fp, tn = int(fp), int(tn)
    return fp / (fp + tn) if (fp + tn) > 0 else 0.0


def fpr_reduction_percent(baseline_row, model_row):
    """
    Relative FPR reduction computed from the raw FP/TN counts of each
    row; nothing is rounded before the final percentage.
    """
    baseline = fpr_from_counts(baseline_row["FP"], baseline_row["TN"])
    model = fpr_from_counts(model_row["FP"], model_row["TN"])
    if baseline == 0:
        return float("nan")
    return (baseline - model) / baseline * 100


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
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv(path, index=False)
    return results_df


def save_test_scores(path, prob_test, official_row, matched_row):
    """
    Keeps one model's common-test scores (fraud_scores: log-odds for SGD,
    probability for RF) and its two validation-chosen thresholds on the
    same scale, so src/utils/statistics.py can bootstrap paired model
    differences on the same test observations.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(
        path,
        prob=np.asarray(prob_test, dtype=np.float64),
        threshold=float(official_row["Threshold"]),
        matched_threshold=float(matched_row["Threshold"]),
    )
