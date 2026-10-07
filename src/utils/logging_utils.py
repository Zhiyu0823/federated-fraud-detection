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

from config.config import COMMUNICATION_LOG_PATH, AUDIT_LOG_PATH

COMMUNICATION_LOG_FIELDS = [
    "timestamp",
    "round",
    "client_id",
    "event_type",
    "model_version",
    "payload_type",
    "parameter_count",
    "raw_records_shared",
]

AUDIT_LOG_FIELDS = [
    "timestamp",
    "event_type",
    "round",
    "model_version",
    "details",
]


def _ensure_log(path, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if not os.path.exists(path):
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
    raw_records_shared=False,
):
    _ensure_log(COMMUNICATION_LOG_PATH, COMMUNICATION_LOG_FIELDS)

    with open(COMMUNICATION_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COMMUNICATION_LOG_FIELDS)
        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "round": round_number,
            "client_id": client_id,
            "event_type": event_type,
            "model_version": model_version,
            "payload_type": payload_type,
            "parameter_count": parameter_count,
            "raw_records_shared": raw_records_shared,
        })


def log_audit_event(event_type, round_number=None, model_version=None, details=""):
    _ensure_log(AUDIT_LOG_PATH, AUDIT_LOG_FIELDS)

    with open(AUDIT_LOG_PATH, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=AUDIT_LOG_FIELDS)
        writer.writerow({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "round": round_number if round_number is not None else "",
            "model_version": model_version if model_version is not None else "",
            "details": details,
        })
