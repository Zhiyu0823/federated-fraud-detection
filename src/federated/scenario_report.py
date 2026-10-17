"""
Builds the scenario summaries and cross-scenario comparison.

Reads, for each scenario:
  results/scenarios/<mode>/partition_stats or manifest (partition statistics)
  results/scenarios/<mode>/federated_final_metrics.json (common test metrics)
  results/scenarios/<mode>/federated_results.csv (per-round validation curve)
  models/scenarios/<mode>/ (model reference only)

Writes:
  results/scenarios/<mode>/experiment_summary.json
  results/scenarios/comparison_table.csv        (final metrics + delta vs IID)
  results/scenarios/convergence_by_round.csv    (round-by-round comparison)

No official results or registry entries are read or changed.
"""

import json
import os
import sys

import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    SCENARIO_MODES,
    NUM_ROUNDS,
    NUM_CLIENTS,
    RANDOM_STATE,
    SGD_BASE_PARAMS,
    CLASS_WEIGHT_METHOD,
    PREPROCESSING_VERSION,
    EVALUATION_PROTOCOL_VERSION,
    CHECKPOINT_SELECTION_METRIC,
    SCENARIO_DATA_DIR,
    SCENARIO_RESULTS_DIR,
    SEED_TAG,
)
from src.utils.model_registry import compute_config_fingerprint

ROOT = SCENARIO_RESULTS_DIR
LABELS = {
    "iid": "Federated IID",
    "non_iid_quantity": "Federated Quantity Skew",
    "non_iid_label": "Federated Label Skew",
    "non_iid_feature": "Federated Feature Skew",
    "non_iid_combined": "Federated Combined Skew (stress test)",
}
METRIC_COLUMNS = ["Accuracy", "Precision", "Recall", "F1-score", "False Positive Rate", "ROC-AUC", "PR-AUC", "TP", "TN", "FP", "FN"]


def partition_stats(mode):
    if mode == "iid" and not SEED_TAG:
        with open(os.path.join(ROOT, "iid", "partition_stats.json")) as f:
            return json.load(f)
    with open(os.path.join(SCENARIO_DATA_DIR, mode, "manifest.json")) as f:
        return json.load(f)


def final_metrics(mode):
    with open(os.path.join(ROOT, mode, "federated_final_metrics.json")) as f:
        return json.load(f)


def model_version(mode):
    snapshot = {
        "scenario": mode,
        "algorithm": "SGDClassifier",
        "hyperparameters": SGD_BASE_PARAMS,
        "class_weight_method": CLASS_WEIGHT_METHOD,
        "random_state": RANDOM_STATE,
        "num_clients": NUM_CLIENTS,
        "num_rounds": NUM_ROUNDS,
        "preprocessing_version": PREPROCESSING_VERSION,
        "evaluation_protocol": EVALUATION_PROTOCOL_VERSION,
    }
    return f"{mode}-{compute_config_fingerprint(snapshot)}"


def write_summary(mode, stats, metrics):
    rounds = pd.read_csv(os.path.join(ROOT, mode, "federated_results.csv"))
    per_bank = stats["per_bank"]
    summary = {
        "partition_mode": mode,
        "random_seed": RANDOM_STATE,
        "institutions": {
            bank: {
                "records": per_bank[bank]["records"],
                "fraud_records": per_bank[bank]["fraud_records"],
                "fraud_rate_percent": per_bank[bank]["fraud_rate_percent"],
                "amount_statistics": per_bank[bank].get("amount"),
            }
            for bank in per_bank
        },
        "total_rows_used": stats.get("total_rows_used"),
        "training_configuration": {
            "algorithm": "SGDClassifier",
            "hyperparameters": SGD_BASE_PARAMS,
            "class_weight_method": CLASS_WEIGHT_METHOD,
            "clients": NUM_CLIENTS,
            "federated_rounds": NUM_ROUNDS,
            "aggregation": "FedAvg, sample-weighted, deterministic client order",
            "round_selection": f"best validation {CHECKPOINT_SELECTION_METRIC}",
            "official_threshold_policy": "validation F1-optimal on the precision-recall curve, scored once on common test",
            "evaluation_protocol": EVALUATION_PROTOCOL_VERSION,
        },
        "rounds_completed": int(rounds["Round"].max()),
        "selected_round": metrics.get("Selected Round"),
        "final_metrics": metrics,
        "model_version": model_version(mode),
        "data_locality": "Raw records stayed in each institution; only model parameters and aggregate metrics were sent.",
    }
    if "verification" in stats:
        summary["verification"] = stats["verification"]
    with open(os.path.join(ROOT, mode, "experiment_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return rounds


def main():
    comparison_rows = []
    convergence = []
    baseline = None

    for mode in SCENARIO_MODES:
        stats = partition_stats(mode)
        metrics = final_metrics(mode)
        rounds = write_summary(mode, stats, metrics)

        row = {"scenario": LABELS[mode], "mode": mode}
        for column in METRIC_COLUMNS:
            row[column] = metrics.get(column)
        comparison_rows.append(row)
        if mode == "iid":
            baseline = row

        for _, r in rounds.iterrows():
            convergence.append({
                "scenario": LABELS[mode],
                "mode": mode,
                "round": int(r["Round"]),
                "F1-score": r["F1-score"],
                "Precision": r["Precision"],
                "Recall": r["Recall"],
                "False Positive Rate": r["False Positive Rate"],
                "PR-AUC": r.get("PR-AUC"),
                "Loss": r.get("Loss"),
                "Selected": bool(r.get("Selected", False)),
            })

    for row in comparison_rows:
        for column in ["F1-score", "False Positive Rate", "ROC-AUC", "PR-AUC", "Precision", "Recall"]:
            row[f"delta_{column}_vs_iid"] = round(row[column] - baseline[column], 6)

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(os.path.join(ROOT, "comparison_table.csv"), index=False)
    pd.DataFrame(convergence).to_csv(os.path.join(ROOT, "convergence_by_round.csv"), index=False)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
