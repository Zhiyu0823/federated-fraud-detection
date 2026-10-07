"""
Aggregates the multi-seed scenario results into mean and standard deviation.

Reads results/scenarios_multiseed/seed_<n>/comparison_table.csv for each
seed and writes results/scenarios_multiseed/summary_mean_std.csv, with
F1, FPR, ROC-AUC and PR-AUC as mean ± standard deviation across seeds
(sample standard deviation). Differences from the IID baseline are computed
per seed and then averaged, so each seed's pairing is preserved.
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import SCENARIO_MODES

ROOT = os.path.join("results", "scenarios_multiseed")
SEEDS = [42, 43, 44]
METRICS = ["F1-score", "False Positive Rate", "ROC-AUC", "PR-AUC"]
LABELS = {
    "iid": "Federated IID (baseline)",
    "non_iid_quantity": "Quantity skew",
    "non_iid_label": "Label skew",
    "non_iid_feature": "Feature skew",
    "non_iid_combined": "Combined stress test",
}


def load():
    frames = []
    for seed in SEEDS:
        path = os.path.join(ROOT, f"seed_{seed}", "comparison_table.csv")
        df = pd.read_csv(path)
        df["seed"] = seed
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main():
    data = load()
    rows = []
    for mode in SCENARIO_MODES:
        sub = data[data["mode"] == mode]
        row = {"scenario": LABELS[mode], "mode": mode, "seeds": len(sub)}
        for metric in METRICS:
            values = sub[metric].astype(float).to_numpy()
            row[f"{metric} mean"] = round(float(values.mean()), 4)
            row[f"{metric} std"] = round(float(values.std(ddof=1)), 4)
        for metric in ["F1-score", "False Positive Rate", "PR-AUC", "ROC-AUC"]:
            deltas = []
            for seed in SEEDS:
                base = data[(data["mode"] == "iid") & (data["seed"] == seed)][metric].iloc[0]
                value = sub[sub["seed"] == seed][metric].iloc[0]
                deltas.append(float(value) - float(base))
            row[f"{metric} delta vs IID mean"] = round(float(np.mean(deltas)), 4)
            row[f"{metric} delta vs IID std"] = round(float(np.std(deltas, ddof=1)), 4)
        rows.append(row)

    summary = pd.DataFrame(rows)
    out = os.path.join(ROOT, "summary_mean_std.csv")
    summary.to_csv(out, index=False)
    print(summary.T.to_string())
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
