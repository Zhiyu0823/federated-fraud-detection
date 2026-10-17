"""
The training module of the model family selected by MODEL_FAMILY, so the
Local / Centralized / Federated scripts run one controlled procedure for
either family (src/models/sgd_training.py or src/models/mlp_training.py).
"""

import os
import sys

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import FAMILY_LABEL, MODEL_FAMILY

if MODEL_FAMILY == "mlp":
    from src.models import mlp_training as trainer
else:
    from src.models import sgd_training as trainer

# File-name prefixes and display labels, e.g. local_sgd_results.csv /
# "Local SGD (pooled baseline)" or local_mlp_results.csv / "Local MLP ...".
LOCAL_PREFIX = f"local_{MODEL_FAMILY}"
CENTRALIZED_PREFIX = f"centralized_{MODEL_FAMILY}"
LOCAL_POOLED_LABEL = f"Local {FAMILY_LABEL} (pooled baseline)"


def local_label(bank_name):
    return f"{bank_name} Local {FAMILY_LABEL}"


CENTRALIZED_LABEL = f"Centralized {FAMILY_LABEL}"
FEDERATED_LABEL = f"Federated {FAMILY_LABEL}"

__all__ = ["trainer", "LOCAL_PREFIX", "CENTRALIZED_PREFIX", "LOCAL_POOLED_LABEL",
           "local_label", "CENTRALIZED_LABEL", "FEDERATED_LABEL"]
