"""
Communication log (FR-13 / NFR-07 / Objective 3 evidence) and a
broader audit log (FR-13 / NFR-06), shared by the federated server
and any other component that needs to record training/communication
events.
"""

import csv
import os
import sys
from datetime import datetime, timezone

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import COMMUNICATION_LOG_PATH, AUDIT_LOG_PATH, RUN_ID

COMMUNICATION_LOG_FIELDS = [
    "timestamp",
    "run_id",
    "round",
    "client_id",
    "event_type",
    "model_version",
    "payload_type",
    "parameter_count",
    "raw_records_shared",
    # Result of server-side payload validation (PASS or "REJECTED: reason");
    # raw_records_shared=False is only written for payloads that passed it.
    "payload_check",
]

AUDIT_LOG_FIELDS = [
    "timestamp",
    "run_id",
    "event_type",
    "round",
    "model_version",
    "details",
]


def _ensure_log(path, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if os.path.exists(path):
        with open(path, newline="") as f:
            header = next(csv.reader(f), None)
        if header == fieldnames:
            return
        # A log written with a different column layout is set aside
        # rather than appended to with mismatched columns.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        os.replace(path, f"{os.path.splitext(path)[0]}.legacy_{stamp}.csv")

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()


def log_communication_event(
    round_number,
    client_id,
    event_type,
    model_version,
    payload_type,
    parameter_count,
    raw_records_shared,
    payload_check,
):
    _ensure_log(COMMUNICATION_LOG_PATH, COMMUNICATION_LOG_FIELDS)

    with open(COMMUNICATION_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COMMUNICATION_LOG_FIELDS)
        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": RUN_ID,
            "round": round_number,
            "client_id": client_id,
            "event_type": event_type,
            "model_version": model_version,
            "payload_type": payload_type,
            "parameter_count": parameter_count,
            "raw_records_shared": raw_records_shared,
            "payload_check": payload_check,
        })


def global_model_label(round_number):
    """Version label of the global model produced by a federated round."""
    round_number = int(round_number)
    return "Initial model" if round_number == 0 else f"Global R{round_number}"


# In round r, clients train starting from the previous round's global model;
# aggregation, saving and evaluation in round r produce/assess Global R{r}.
CLIENT_SIDE_EVENTS = {"CLIENT_TRAINING_COMPLETED", "UPDATE_REJECTED"}


def model_version_for_event(event_type, round_number):
    if event_type == "TRAINING_STARTED":
        return global_model_label(0)
    if round_number is None or round_number == "":
        return None
    offset = 1 if event_type in CLIENT_SIDE_EVENTS else 0
    return global_model_label(int(round_number) - offset)


def log_audit_event(event_type, round_number=None, model_version=None, details=""):
    _ensure_log(AUDIT_LOG_PATH, AUDIT_LOG_FIELDS)

    if model_version is None:
        model_version = model_version_for_event(event_type, round_number)

    with open(AUDIT_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_LOG_FIELDS)
        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": RUN_ID,
            "event_type": event_type,
            "round": round_number if round_number is not None else "",
            "model_version": model_version if model_version is not None else "",
            "details": details,
        })
