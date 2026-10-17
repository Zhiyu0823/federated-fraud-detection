"""
Paired bootstrap confidence intervals for model differences on the
common test set.

All compared models score the same test transactions, so every bootstrap
replicate resamples the test rows ONCE and evaluates every model on that
same resample (paired bootstrap) - never each model independently. Each
model keeps the thresholds it chose on validation; nothing is re-tuned.

A "system" is one model, or several whose confusion counts are summed
(the pooled Local SGD baseline = Bank A + B + C local models).

Reads FL_RESULTS_DIR/test_scores/*.npz (written by the training scripts)
and writes FL_RESULTS_DIR/bootstrap_differences.csv and
bootstrap_metric_intervals.csv. Run after the models are evaluated:
    python -m src.utils.statistics
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_NAMES,
    BOOTSTRAP_ITERATIONS,
    COMMON_TEST_PATH,
    FAMILY_LABEL,
    FL_RESULTS_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.models.model_family import CENTRALIZED_PREFIX, LOCAL_PREFIX

SCORES_DIR = os.path.join(FL_RESULTS_DIR, "test_scores")
FED, CEN, LOC = (f"{kind} {FAMILY_LABEL}" for kind in ("Federated", "Centralized", "Local"))
SYSTEMS = {
    FED: ["federated"],
    CEN: [CENTRALIZED_PREFIX],
    f"{LOC} (pooled)": [f"{LOCAL_PREFIX}_{bank}" for bank in BANK_NAMES],
    **{f"{LOC} {bank}": [f"{LOCAL_PREFIX}_{bank}"] for bank in BANK_NAMES},
}
COMPARISONS = [
    (FED, CEN),
    (FED, f"{LOC} (pooled)"),
    *[(FED, f"{LOC} {bank}") for bank in BANK_NAMES],
]
OPERATING_POINTS = {"official": "threshold", "matched recall": "matched_threshold"}


def _load_member(name, y):
    data = np.load(os.path.join(SCORES_DIR, f"{name}.npz"))
    positive = y == 1
    member = {"prob": data["prob"]}
    for key in OPERATING_POINTS.values():
        pred = data["prob"] >= float(data[key])
        # Indicator vectors, so weighted confusion counts are dot products.
        member[key] = {
            "tp": (pred & positive).astype(float), "fp": (pred & ~positive).astype(float),
            "fn": (~pred & positive).astype(float), "tn": (~pred & ~positive).astype(float),
        }
    return member


def _metrics(y, members, threshold_key, weights, with_pr_auc):
    """F1 / FPR from summed weighted confusion counts; PR-AUC for single models."""
    tp = fp = fn = tn = 0.0
    for member in members:
        cells = member[threshold_key]
        tp += weights @ cells["tp"]
        fp += weights @ cells["fp"]
        fn += weights @ cells["fn"]
        tn += weights @ cells["tn"]
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0.0
    out = {"F1-score": f1, "False Positive Rate": fp / (fp + tn) if fp + tn > 0 else 0.0}
    if with_pr_auc and len(members) == 1:
        out["PR-AUC"] = average_precision_score(y, members[0]["prob"], sample_weight=weights)
    return out


def main():
    y = pd.read_csv(COMMON_TEST_PATH, usecols=[TARGET_COLUMN])[TARGET_COLUMN].to_numpy()
    available = {
        name: [_load_member(m, y) for m in members]
        for name, members in SYSTEMS.items()
        if all(os.path.exists(os.path.join(SCORES_DIR, f"{m}.npz")) for m in members)
    }

    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y)
    # PR-AUC does not depend on the threshold, so it is computed once per
    # replicate and reported under the official operating point only.
    pr_auc_point = "official"

    def evaluate(weights):
        return {
            (system, point): _metrics(y, members, key, weights, point == pr_auc_point)
            for system, members in available.items()
            for point, key in OPERATING_POINTS.items()
        }

    observed = evaluate(np.ones(n))
    samples = {k: {m: [] for m in v} for k, v in observed.items()}

    for _ in range(BOOTSTRAP_ITERATIONS):
        weights = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for key, metrics in evaluate(weights).items():
            for metric, value in metrics.items():
                samples[key][metric].append(value)

    intervals = []
    for (system, point), metrics in observed.items():
        for metric, value in metrics.items():
            draws = np.asarray(samples[(system, point)][metric])
            intervals.append({
                "System": system, "Operating point": point, "Metric": metric,
                "Observed": round(value, 6),
                "CI 2.5%": round(float(np.percentile(draws, 2.5)), 6),
                "CI 97.5%": round(float(np.percentile(draws, 97.5)), 6),
            })

    differences = []
    for a, b in COMPARISONS:
        if a not in available or b not in available:
            continue
        for point in OPERATING_POINTS:
            for metric in observed[(a, point)]:
                if metric not in observed[(b, point)]:
                    continue
                draws = np.asarray(samples[(a, point)][metric]) - np.asarray(samples[(b, point)][metric])
                low, high = np.percentile(draws, [2.5, 97.5])
                differences.append({
                    "Comparison": f"{a} - {b}", "Operating point": point, "Metric": metric,
                    "Observed difference": round(observed[(a, point)][metric] - observed[(b, point)][metric], 6),
                    "CI 2.5%": round(float(low), 6),
                    "CI 97.5%": round(float(high), 6),
                    "Share of resamples > 0": round(float((draws > 0).mean()), 4),
                    "CI excludes 0": bool(low > 0 or high < 0),
                })

    pd.DataFrame(intervals).to_csv(os.path.join(FL_RESULTS_DIR, "bootstrap_metric_intervals.csv"), index=False)
    differences_df = pd.DataFrame(differences)
    differences_df.to_csv(os.path.join(FL_RESULTS_DIR, "bootstrap_differences.csv"), index=False)

    print(f"Paired bootstrap, {BOOTSTRAP_ITERATIONS} resamples of {n} test rows")
    print(differences_df.to_string(index=False))


if __name__ == "__main__":
    main()
