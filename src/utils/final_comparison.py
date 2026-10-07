"""
Aggregates results from the rebuilt pipeline (controlled SGD
comparison + RF benchmark + federated) into one comparison table.

Writes to results/final_model_comparison_v2.csv (a NEW file,
deliberately not overwriting the old results/final_model_comparison.csv
that the current Streamlit dashboard reads) so the existing dashboard
keeps working untouched until it is rebuilt in React.
"""

import os
import sys

import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import RESULTS_DIR

OUTPUT_PATH = os.path.join(RESULTS_DIR, "final_model_comparison_v2.csv")

COLUMNS = [
    "Model",
    "Threshold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "PR-AUC",
    "False Positive Rate",
]


def _read(name):
    return pd.read_csv(os.path.join(RESULTS_DIR, name))


def main():
    local_sgd = _read("local_sgd_results.csv")
    local_sgd_pooled = local_sgd[
        local_sgd["Model"] == "Local SGD (pooled baseline)"
    ]

    centralized_sgd = _read("centralized_sgd_results.csv")
    federated_final = _read("federated_final_results.csv")

    local_rf = _read("local_rf_results.csv")
    local_rf_pooled = local_rf[
        local_rf["Model"] == "Local RF (pooled baseline)"
    ]

    centralized_rf = _read("centralized_rf_results.csv")

    combined = pd.concat(
        [
            local_sgd_pooled,
            centralized_sgd,
            federated_final,
            local_rf_pooled,
            centralized_rf,
        ],
        ignore_index=True,
    )

    for col in COLUMNS:
        if col not in combined.columns:
            combined[col] = "N/A"

    combined = combined[COLUMNS].fillna("N/A")

    combined.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved {OUTPUT_PATH}")
    print(combined.to_string(index=False))


if __name__ == "__main__":
    main()
