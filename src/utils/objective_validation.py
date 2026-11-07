"""
Automatically checks whether Objective 2 (performance) and
Objective 3 (privacy/data-locality) pass, using the official
(validation-tuned, common_test-scored) results.

"Local-only baseline" is defined precisely as the POOLED confusion
matrix across Bank A/B/C local SGD models (their individual test
predictions summed before computing FPR), not an average of their
FPRs - see src/utils/evaluation.py:pool_confusion_counts.

FPR reduction is computed from the raw FP/TN counts; only the final
percentage is rounded. It is reported twice:
  official        each model at its own validation-F1 threshold
  matched recall  each model at the threshold reaching
                  MATCHED_RECALL_TARGET recall on validation, so the
                  comparison is not driven by one model alerting less
Objective 2 is judged on the official figures; the matched-recall
figure is a sensitivity analysis.
"""

import os
import sys

import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    FL_RESULTS_DIR,
    COMMUNICATION_LOG_PATH,
    MATCHED_RECALL_TARGET,
    RUN_ID,
    TARGET_F1,
    TARGET_FPR_REDUCTION_PERCENT,
)
from src.utils.evaluation import fpr_from_counts, fpr_reduction_percent
from src.models.model_family import LOCAL_POOLED_LABEL, LOCAL_PREFIX

OBJECTIVE_VALIDATION_PATH = os.path.join(FL_RESULTS_DIR, "objective_validation.csv")
POOLED_LABEL = LOCAL_POOLED_LABEL


def _read(name):
    return pd.read_csv(os.path.join(FL_RESULTS_DIR, name))


def _pooled_row(df):
    return df[df["Model"] == POOLED_LABEL].iloc[0]


ACCEPTED_EVENTS = {"MODEL_UPDATE_SENT", "EVALUATION_METRICS_SENT"}
# Sent once per bank before training (src/preprocessing/federated_scaler.py);
# checked on their own so the training-payload counts are unchanged.
SCALER_PAYLOAD = "scaler_statistics"


def check_data_locality():
    """
    Objective 3 evidence from the communication log. Every payload the
    server ACCEPTED must have passed server-side payload validation
    (payload_check == "PASS": exact parameter structure, aggregate-only
    metrics - src/federated/payload_validation.py), and only
    "model_parameters" / "aggregate_metrics" payload types may appear.
    Rejected payloads never reached aggregation; they are counted.

    This verifies the communication FORMAT. It does not show that model
    parameters reveal nothing about the training data.
    """

    if not os.path.exists(COMMUNICATION_LOG_PATH):
        return False, "communication log not found"

    comm_log = pd.read_csv(COMMUNICATION_LOG_PATH)

    if comm_log.empty:
        return False, "communication log is empty"

    if "payload_check" not in comm_log.columns:
        return False, "log predates payload validation - raw-record absence asserted, not verified"

    scaler = comm_log[comm_log["payload_type"] == SCALER_PAYLOAD]
    scaler_failed = int((~scaler["payload_check"].astype(str).str.startswith("PASS")).sum())
    comm_log = comm_log[comm_log["payload_type"] != SCALER_PAYLOAD]

    accepted = comm_log[comm_log["event_type"].isin(ACCEPTED_EVENTS)]
    unverified = int((~accepted["payload_check"].astype(str).str.startswith("PASS")).sum())
    rejected = int((~comm_log["event_type"].isin(ACCEPTED_EVENTS)).sum())

    allowed_payloads = {"model_parameters", "aggregate_metrics"}
    unexpected_payloads = set(comm_log["payload_type"].unique()) - allowed_payloads

    passed = unverified == 0 and not unexpected_payloads and len(accepted) > 0 and scaler_failed == 0

    details = (
        f"accepted payloads: {len(accepted)}, all passed validation: {unverified == 0}; "
        f"rejected payloads: {rejected}; "
        f"unexpected payload types: {unexpected_payloads or 'none'}"
    )
    if scaler_failed:
        details += f"; scaler statistics messages failing validation: {scaler_failed}"

    return passed, details


def main():
    local = _pooled_row(_read(f"{LOCAL_PREFIX}_results.csv"))
    federated = _read("federated_final_results.csv").iloc[0]
    local_matched = _pooled_row(_read(f"{LOCAL_PREFIX}_matched_recall_results.csv"))
    federated_matched = _read("federated_matched_recall_results.csv").iloc[0]

    federated_f1 = float(federated["F1-score"])
    f1_pass = federated_f1 >= TARGET_F1

    reduction = fpr_reduction_percent(local, federated)
    fpr_pass = reduction >= TARGET_FPR_REDUCTION_PERCENT
    matched_reduction = fpr_reduction_percent(local_matched, federated_matched)

    locality_pass, locality_details = check_data_locality()

    row = {
        "Run ID": RUN_ID or None,
        "Local Baseline FP (pooled Bank A/B/C)": int(local["FP"]),
        "Local Baseline TN (pooled Bank A/B/C)": int(local["TN"]),
        "Local Baseline FPR (pooled Bank A/B/C)": round(fpr_from_counts(local["FP"], local["TN"]), 6),
        "Federated FP": int(federated["FP"]),
        "Federated TN": int(federated["TN"]),
        "Federated F1": round(federated_f1, 4),
        "Federated FPR": round(fpr_from_counts(federated["FP"], federated["TN"]), 6),
        "Target F1": TARGET_F1,
        "F1 Pass": f1_pass,
        "FPR Reduction (%)": round(reduction, 1),
        "Target FPR Reduction (%)": TARGET_FPR_REDUCTION_PERCENT,
        "FPR Reduction Pass": fpr_pass,
        "Objective 2 Overall": f1_pass and fpr_pass,
        "Matched Recall Target (validation)": MATCHED_RECALL_TARGET,
        "Matched Recall: Local Test Recall": float(local_matched["Recall"]),
        "Matched Recall: Federated Test Recall": float(federated_matched["Recall"]),
        "Matched Recall: FPR Reduction (%)": round(matched_reduction, 1),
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
