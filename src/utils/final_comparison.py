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
MATCHED_OUTPUT_PATH = os.path.join(RESULTS_DIR, "final_model_comparison_matched_recall.csv")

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


def _combine(suffix, federated_file):
    local_sgd = _read(f"local_sgd{suffix}")
    local_sgd_pooled = local_sgd[
        local_sgd["Model"] == "Local SGD (pooled baseline)"
    ]

    centralized_sgd = _read(f"centralized_sgd{suffix}")
    federated_final = _read(federated_file)

    local_rf = _read(f"local_rf{suffix}")
    local_rf_pooled = local_rf[
        local_rf["Model"] == "Local RF (pooled baseline)"
    ]

    centralized_rf = _read(f"centralized_rf{suffix}")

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

    return combined[COLUMNS].fillna("N/A")


def main():
    combined = _combine("_results.csv", "federated_final_results.csv")
    combined.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {OUTPUT_PATH}")
    print(combined.to_string(index=False))

    # Same models, each at the threshold reaching the target recall on
    # validation (sensitivity analysis for the FPR comparison).
    matched = _combine("_matched_recall_results.csv", "federated_matched_recall_results.csv")
    matched.to_csv(MATCHED_OUTPUT_PATH, index=False)
    print(f"\nSaved {MATCHED_OUTPUT_PATH}")
    print(matched.to_string(index=False))


if __name__ == "__main__":
    main()
