"""
Builds the shared scaler without pooling any bank's data.

Each bank computes local_feature_statistics() on its own training
partition (count, per-feature mean, per-feature M2). The coordinator
combines only those aggregates into the global StandardScaler and saves
it to SHARED_SCALER_PATH; the per-bank aggregates it received are written
to SCALER_STATISTICS_PATH as a record of exactly what was shared.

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
from src.preprocessing.preprocessing import (
    fit_scaler,
    local_feature_statistics,
    save_scaler,
    scaler_from_statistics,
)


def bank_statistics(bank_name):
    """Runs inside one bank: reads only that bank's own partition."""
    return local_feature_statistics(pd.read_csv(BANK_TRAIN_PATHS[bank_name]))


def build_federated_scaler():
    received = {bank: bank_statistics(bank) for bank in BANK_NAMES}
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
