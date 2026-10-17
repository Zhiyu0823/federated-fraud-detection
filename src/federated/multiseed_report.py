"""
Aggregates the multi-seed results into mean and standard deviation.

What a seed varies: the bank partitioning and the models' training
randomness. The train / validation / common test split is identical for
every seed, so the spread describes the robustness of the whole
partition-and-training pipeline, not test-set sampling (see the paired
bootstrap in src/utils/statistics.py for that).

Writes, under results/scenarios_multiseed/:
  summary_mean_std.csv              federated scenarios (IID and non-IID)
  baseline_comparison_mean_std.csv  Local / Centralized / Federated SGD on
                                    each seed's IID partition, official and
                                    matched-recall operating points
  baseline_comparison_by_seed.csv   the per-seed rows behind it
Sample standard deviation (ddof=1). Differences are computed per seed and
then averaged, so each seed's pairing is preserved.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_NAMES, FAMILY_LABEL, FAMILY_SUFFIX, MODEL_FAMILY, MULTI_SEEDS, RESULTS_DIR, SCENARIO_MODES,
)
from src.utils.evaluation import fpr_from_counts, fpr_reduction_percent
from src.models.model_family import (
    CENTRALIZED_LABEL, CENTRALIZED_PREFIX, FEDERATED_LABEL, LOCAL_POOLED_LABEL, LOCAL_PREFIX, local_label,
)

ROOT = os.path.join(RESULTS_DIR, "scenarios_multiseed")
SEEDS = MULTI_SEEDS
METRICS = ["F1-score", "False Positive Rate", "ROC-AUC", "PR-AUC"]
LABELS = {
    "iid": "Federated IID (baseline)",
    "non_iid_quantity": "Quantity skew",
    "non_iid_label": "Label skew",
    "non_iid_feature": "Feature skew",
    "non_iid_combined": "Combined stress test",
}


def _mean_std(values):
    values = np.asarray(values, dtype=float)
    return round(float(values.mean()), 6), round(float(values.std(ddof=1)), 6)


def load():
    frames = []
    for seed in SEEDS:
        path = os.path.join(ROOT, f"seed_{seed}", "comparison_table.csv")
        df = pd.read_csv(path)
        df["seed"] = seed
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def scenario_summary():
    data = load()
    rows = []
    for mode in SCENARIO_MODES:
        sub = data[data["mode"] == mode]
        row = {"scenario": LABELS[mode], "mode": mode, "seeds": len(sub)}
        for metric in METRICS:
            row[f"{metric} mean"], row[f"{metric} std"] = _mean_std(sub[metric])
        for metric in ["F1-score", "False Positive Rate", "PR-AUC", "ROC-AUC"]:
            deltas = []
            for seed in SEEDS:
                base = data[(data["mode"] == "iid") & (data["seed"] == seed)][metric].iloc[0]
                value = sub[sub["seed"] == seed][metric].iloc[0]
                deltas.append(float(value) - float(base))
            row[f"{metric} delta vs IID mean"], row[f"{metric} delta vs IID std"] = _mean_std(deltas)
        rows.append(row)

    summary = pd.DataFrame(rows)
    out = os.path.join(ROOT, "summary_mean_std.csv")
    summary.to_csv(out, index=False)
    print(summary.T.to_string())
    print(f"\nSaved {out}")


def _seed_rows(seed, point):
    """One row per model for one seed's IID run, at one operating point."""
    folder = os.path.join(ROOT, f"seed_{seed}", f"iid{FAMILY_SUFFIX}")
    suffix = "_matched_recall_results.csv" if point == "matched recall" else "_results.csv"
    local = pd.read_csv(os.path.join(folder, f"{LOCAL_PREFIX}{suffix}"))
    centralized = pd.read_csv(os.path.join(folder, f"{CENTRALIZED_PREFIX}{suffix}")).iloc[0]
    federated_name = "federated_matched_recall_results.csv" if point == "matched recall" else "federated_final_results.csv"
    federated = pd.read_csv(os.path.join(folder, federated_name)).iloc[0]
    pooled = local[local["Model"] == LOCAL_POOLED_LABEL].iloc[0]

    local_name = f"Local {FAMILY_LABEL}"
    models = {
        FEDERATED_LABEL: federated,
        CENTRALIZED_LABEL: centralized,
        f"{local_name} (pooled)": pooled,
        **{f"{local_name} {bank}": local[local["Model"] == local_label(bank)].iloc[0] for bank in BANK_NAMES},
    }
    rows = []
    for name, r in models.items():
        rows.append({
            "seed": seed,
            "operating point": point,
            "model": name,
            "F1-score": float(r["F1-score"]),
            "Recall": float(r["Recall"]),
            "Precision": float(r["Precision"]),
            "False Positive Rate": fpr_from_counts(r["FP"], r["TN"]),
            "FP": int(r["FP"]),
            "PR-AUC": float(r["PR-AUC"]) if pd.notna(r.get("PR-AUC")) else np.nan,
            "ROC-AUC": float(r["ROC-AUC"]) if pd.notna(r.get("ROC-AUC")) else np.nan,
            "FPR reduction of Federated vs this (%)": fpr_reduction_percent(r, federated) if name != FEDERATED_LABEL else np.nan,
        })
    return rows


def baseline_summary():
    by_seed = pd.DataFrame([
        row for seed in SEEDS for point in ("official", "matched recall") for row in _seed_rows(seed, point)
    ])
    by_seed.to_csv(os.path.join(ROOT, f"baseline_comparison_by_seed{FAMILY_SUFFIX}.csv"), index=False)

    metrics = ["F1-score", "Recall", "Precision", "False Positive Rate", "FP", "PR-AUC", "ROC-AUC",
               "FPR reduction of Federated vs this (%)"]
    rows = []
    for (point, model), sub in by_seed.groupby(["operating point", "model"], sort=False):
        row = {"operating point": point, "model": model, "seeds": len(sub)}
        for metric in metrics:
            values = sub[metric].dropna()
            if len(values) == len(sub):
                row[f"{metric} mean"], row[f"{metric} std"] = _mean_std(values)
        rows.append(row)

    summary = pd.DataFrame(rows)
    out = os.path.join(ROOT, f"baseline_comparison_mean_std{FAMILY_SUFFIX}.csv")
    summary.to_csv(out, index=False)
    print(summary.to_string(index=False))
    print(f"\nSaved {out}")


def main():
    global SEEDS
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=MULTI_SEEDS)
    SEEDS = parser.parse_args().seeds

    # The non-IID scenario study covers the official (SGD) family only.
    if MODEL_FAMILY == "sgd":
        scenario_summary()
    baseline_summary()


if __name__ == "__main__":
    main()
