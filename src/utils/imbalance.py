"""
Shared class-imbalance handling (step 9 of the restart plan).

Plain class_weight="balanced" is too aggressive for this dataset's
~1:600 fraud ratio: it pushes almost every predicted probability
toward 1.0, which breaks probability calibration (even though ranking,
i.e. ROC-AUC, stays fine). A sqrt-dampened balanced weight keeps the
same *method* everywhere (so the comparison stays controlled/fair)
while producing usable probabilities.

Every SGD model (local, centralized, federated) must build its
class_weight using this function on ITS OWN training labels, so each
model corrects for its own local imbalance severity - this matters
especially under PARTITION_MODE="non_iid", where banks have different
fraud rates.
"""

import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def compute_dampened_class_weight(y_train):
    classes = np.array([0, 1])

    balanced = compute_class_weight(
        "balanced", classes=classes, y=y_train,
    )

    ratio = balanced[1] / balanced[0]

    return {
        0: 1.0,
        1: float(np.sqrt(ratio)),
    }


def dampened_class_weight_from_counts(legitimate_count, fraud_count):
    """
    Same weight as compute_dampened_class_weight, from label counts alone
    ("balanced" weights are n / (2 * n_class), so their ratio is
    n_legitimate / n_fraud). Lets a federation-wide weight be built from
    per-bank counts without any bank sharing its labels.
    """
    return {
        0: 1.0,
        1: float(np.sqrt(legitimate_count / fraud_count)),
    }
