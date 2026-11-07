"""
Builds the shared scaler without pooling any bank's data.

Each bank computes local_feature_statistics() on its own training
partition (count, per-feature mean, per-feature M2). The coordinator
validates each bank's message (payload type "scaler_statistics",
src/federated/payload_validation.py), logs it in the communication log,
combines only those aggregates into the global StandardScaler and saves
it to SHARED_SCALER_PATH; the per-bank aggregates it received are written
to SCALER_STATISTICS_PATH as a record of exactly what was shared.

Count, mean and M2 carry the same information as count, sum and sum of
squares (sum = n * mean, sum of squares = M2 + n * mean^2), but the
variance from sum of squares (sum_sq / n - mean^2) loses precision by
cancellation and does not reproduce StandardScaler.fit to the last bit;
M2 does. The exchange runs in one process here; it is not sent over the
Flower/TLS channel.

Runs for whichever partition set the environment selects (official,
or FL_SCENARIO / EXP_SEED), e.g.:
    python -m src.preprocessing.federated_scaler
    EXP_SEED=43 FL_SCENARIO=non_iid_label python -m src.preprocessing.federated_scaler

--verify additionally fits the pooled reference scaler on train.csv and
prints the largest difference (only meaningful when the banks together
hold all of train.csv, i.e. IID / quantity / feature partitions).
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_NAMES,
    BANK_TRAIN_PATHS,
    FEATURE_COLUMNS,
    RUN_ID,
    SCALER_STATISTICS_PATH,
    SHARED_SCALER_PATH,
    TRAIN_PATH,
)
from src.federated.payload_validation import validate_scaler_statistics_payload
from src.preprocessing.preprocessing import (
    fit_scaler,
    local_feature_statistics,
    save_scaler,
    scaler_from_statistics,
)
from src.utils.logging_utils import log_communication_event


def bank_statistics(bank_name):
    """Runs inside one bank: reads only that bank's own partition."""
    return local_feature_statistics(pd.read_csv(BANK_TRAIN_PATHS[bank_name]))


def receive_statistics(bank_name, statistics):
    """Coordinator side: validate and log one bank's message; a rejected message stops the build."""
    reason = validate_scaler_statistics_payload(statistics)
    log_communication_event(
        round_number="",
        client_id=bank_name,
        event_type="SCALER_STATISTICS_SENT" if reason is None else "SCALER_STATISTICS_REJECTED",
        model_version="shared scaler",
        payload_type="scaler_statistics",
        parameter_count=1 + 2 * len(FEATURE_COLUMNS) if reason is None else 0,
        raw_records_shared=False if reason is None else "not accepted",
        payload_check="PASS" if reason is None else f"REJECTED: {str(reason).replace(',', ';')}",
    )
    if reason is not None:
        raise ValueError(f"scaler statistics from {bank_name} rejected: {reason}")
    return statistics


def build_federated_scaler():
    received = {bank: receive_statistics(bank, bank_statistics(bank)) for bank in BANK_NAMES}
    scaler = scaler_from_statistics([received[bank] for bank in BANK_NAMES])
    save_scaler(scaler, SHARED_SCALER_PATH)

    os.makedirs(os.path.dirname(SCALER_STATISTICS_PATH), exist_ok=True)
    with open(SCALER_STATISTICS_PATH, "w") as f:
        json.dump({
            "run_id": RUN_ID,
            "features": FEATURE_COLUMNS,
            "shared_fields": ["count", "mean", "m2"],
            "per_bank": received,
        }, f, indent=2)

    return scaler, received


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    scaler, received = build_federated_scaler()
    rows = sum(part["count"] for part in received.values())
    print(f"Federated scaler from {len(received)} banks ({rows} rows) saved to {SHARED_SCALER_PATH}")

    if args.verify:
        reference = fit_scaler(pd.read_csv(TRAIN_PATH))
        mean_diff = float(np.max(np.abs(reference.mean_ - scaler.mean_)))
        scale_diff = float(np.max(np.abs(reference.scale_ - scaler.scale_)))
        print(f"Max |mean difference| vs pooled fit:  {mean_diff:.3e}")
        print(f"Max |scale difference| vs pooled fit: {scale_diff:.3e}")


if __name__ == "__main__":
    main()
