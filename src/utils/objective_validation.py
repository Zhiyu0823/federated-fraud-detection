"""
Automatically checks whether Objective 2 (performance) and
Objective 3 (privacy/data-locality) pass, using the official
(validation-tuned, common_test-scored) results - steps 15 and 16.

"Local-only baseline" is defined precisely as the POOLED confusion
matrix across Bank A/B/C local SGD models (their individual test
predictions summed before computing FPR), not an average of their
FPRs - see methodology note in src/utils/evaluation.py:pool_confusion_counts.
"""

import os
import sys

import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    RESULTS_DIR,
    COMMUNICATION_LOG_PATH,
    OBJECTIVE_VALIDATION_PATH,
    TARGET_F1,
    TARGET_FPR_REDUCTION_PERCENT,
)


def load_local_baseline():
    local_results = pd.read_csv(
        os.path.join(RESULTS_DIR, "local_sgd_results.csv")
    )

    pooled_row = local_results[
        local_results["Model"] == "Local SGD (pooled baseline)"
    ].iloc[0]

    return float(pooled_row["False Positive Rate"])


def load_federated_final():
    federated_results = pd.read_csv(
        os.path.join(RESULTS_DIR, "federated_final_results.csv")
    )

    return federated_results.iloc[0]


def check_data_locality():
    """
    Objective 3 evidence: the communication log must show every
    MODEL_UPDATE_SENT event with raw_records_shared == False, and
    only "model_parameters" / "aggregate_metrics" payload types -
    never raw transaction data.
    """

    if not os.path.exists(COMMUNICATION_LOG_PATH):
        return False, "communication log not found"

    comm_log = pd.read_csv(COMMUNICATION_LOG_PATH)

    if comm_log.empty:
        return False, "communication log is empty"

    raw_shared = comm_log["raw_records_shared"].astype(str).str.lower()
    any_raw_shared = (raw_shared == "true").any()

    allowed_payloads = {"model_parameters", "aggregate_metrics"}
    unexpected_payloads = set(comm_log["payload_type"].unique()) - allowed_payloads

    passed = (not any_raw_shared) and (not unexpected_payloads)

    details = (
        f"raw_records_shared ever True: {any_raw_shared}; "
        f"unexpected payload types: {unexpected_payloads or 'none'}"
    )

    return passed, details


def main():
    local_baseline_fpr = load_local_baseline()
    federated_row = load_federated_final()

    federated_f1 = float(federated_row["F1-score"])
    federated_fpr = float(federated_row["False Positive Rate"])

    f1_pass = federated_f1 >= TARGET_F1

    fpr_reduction_percent = (
        (local_baseline_fpr - federated_fpr) / local_baseline_fpr * 100
        if local_baseline_fpr > 0
        else float("nan")
    )
    fpr_pass = fpr_reduction_percent >= TARGET_FPR_REDUCTION_PERCENT

    locality_pass, locality_details = check_data_locality()

    row = {
        "Local Baseline FPR (pooled Bank A/B/C)": round(local_baseline_fpr, 6),
        "Federated F1": round(federated_f1, 4),
        "Federated FPR": round(federated_fpr, 6),
        "Target F1": TARGET_F1,
        "F1 Pass": f1_pass,
        "FPR Reduction (%)": round(fpr_reduction_percent, 2),
        "Target FPR Reduction (%)": TARGET_FPR_REDUCTION_PERCENT,
        "FPR Reduction Pass": fpr_pass,
        "Objective 2 Overall": f1_pass and fpr_pass,
        "Objective 3 Data Locality Pass": locality_pass,
        "Objective 3 Details": locality_details,
    }

    results_df = pd.DataFrame([row])
    results_df.to_csv(OBJECTIVE_VALIDATION_PATH, index=False)

    print("\nObjective Validation")
    for key, value in row.items():
        print(f"{key}: {value}")

    print(f"\nSaved to {OBJECTIVE_VALIDATION_PATH}")


if __name__ == "__main__":
    main()
