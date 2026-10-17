"""
Coordination step for CLASS_WEIGHT_MODE="global".

Each bank reports only two numbers - its legitimate and fraud label
counts. The coordinator sums them, derives one federation-wide dampened
class weight, and publishes it to GLOBAL_CLASS_WEIGHT_PATH. Clients in
global mode read that published weight; no client ever opens another
bank's training file.

Run before a global-weight federated run, with the same environment:
    FL_SCENARIO=non_iid_label FL_RUN_TAG=globalweight \
        python -m src.federated.class_weight_coordination
"""

import json
import os
import sys

import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import BANK_NAMES, BANK_TRAIN_PATHS, GLOBAL_CLASS_WEIGHT_PATH, RUN_ID, TARGET_COLUMN
from src.utils.imbalance import dampened_class_weight_from_counts


def bank_label_counts(bank_name):
    """Runs inside one bank: only aggregate label counts leave it."""
    labels = pd.read_csv(BANK_TRAIN_PATHS[bank_name], usecols=[TARGET_COLUMN])[TARGET_COLUMN]
    fraud = int((labels == 1).sum())
    return {"legitimate": int(len(labels) - fraud), "fraud": fraud}


def publish_global_class_weight():
    received = {bank: bank_label_counts(bank) for bank in BANK_NAMES}
    legitimate = sum(c["legitimate"] for c in received.values())
    fraud = sum(c["fraud"] for c in received.values())
    weight = dampened_class_weight_from_counts(legitimate, fraud)

    os.makedirs(os.path.dirname(GLOBAL_CLASS_WEIGHT_PATH), exist_ok=True)
    with open(GLOBAL_CLASS_WEIGHT_PATH, "w") as f:
        json.dump({
            "run_id": RUN_ID,
            "received_counts": received,
            "total": {"legitimate": legitimate, "fraud": fraud},
            "class_weight": {str(k): v for k, v in weight.items()},
        }, f, indent=2)
    return weight


def load_global_class_weight():
    """Client side: the published federation-wide weight."""
    with open(GLOBAL_CLASS_WEIGHT_PATH) as f:
        published = json.load(f)
    return {int(k): float(v) for k, v in published["class_weight"].items()}


if __name__ == "__main__":
    weight = publish_global_class_weight()
    print(f"Global class weight {weight} published to {GLOBAL_CLASS_WEIGHT_PATH}")
