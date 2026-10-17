"""
Small, predetermined hyperparameter search for the controlled SGD models,
on VALIDATION data only.

Grid (fixed in advance, 6 configurations):
  learning_rate="constant", eta0 in {0.01, 0.001}, alpha in {1e-4, 1e-3}
  learning_rate="optimal" (eta0 unused),          alpha in {1e-4, 1e-3}
Each configuration trains Centralized SGD with the shared procedure
(sgd_training.py: up to MAX_EPOCHS, best validation epoch) and is scored
by its best validation CHECKPOINT_SELECTION_METRIC. The winner is copied
by hand into SGD_BASE_PARAMS in config/config.py, and then used by Local,
Centralized and Federated SGD alike.

Limitations, disclosed in the report: tuning on the centralized model
may slightly favour it; the same validation set also selects epochs/rounds
and thresholds, so the grid is kept deliberately small. The common test
set is never read here.

Writes FL_RESULTS_DIR/tuning/sgd_grid.csv.
    python -m src.models.tune_sgd
"""

import os
import sys

import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    CHECKPOINT_SELECTION_METRIC,
    FL_RESULTS_DIR,
    RANDOM_STATE,
    SHARED_SCALER_PATH,
    TRAIN_PATH,
    VALIDATION_PATH,
)
from src.models.sgd_training import CENTRALIZED_STREAM, train_with_validation
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import save_results
from src.utils.imbalance import compute_dampened_class_weight

BASE = dict(loss="log_loss", penalty="l2", random_state=RANDOM_STATE)
GRID = [
    {**BASE, "learning_rate": "constant", "eta0": eta0, "alpha": alpha}
    for eta0 in (0.01, 0.001) for alpha in (1e-4, 1e-3)
] + [
    {**BASE, "learning_rate": "optimal", "alpha": alpha}
    for alpha in (1e-4, 1e-3)
]


def main():
    scaler = load_scaler(SHARED_SCALER_PATH)
    X_train, y_train = transform(pd.read_csv(TRAIN_PATH), scaler)
    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    class_weight = compute_dampened_class_weight(y_train)

    rows = []
    for params in GRID:
        _, best_epoch, history = train_with_validation(
            class_weight, X_train, y_train, X_val, y_val,
            stream=CENTRALIZED_STREAM, params=params,
        )
        best = history[best_epoch - 1]
        rows.append({
            "learning_rate": params["learning_rate"],
            "eta0": params.get("eta0", "n/a"),
            "alpha": params["alpha"],
            "best_epoch": best_epoch,
            f"validation {CHECKPOINT_SELECTION_METRIC}": best[CHECKPOINT_SELECTION_METRIC],
            "validation ROC-AUC": best["ROC-AUC"],
            "validation loss": best["Loss"],
        })
        print(rows[-1], flush=True)

    grid = pd.DataFrame(rows).sort_values(f"validation {CHECKPOINT_SELECTION_METRIC}", ascending=False)
    save_results(grid.to_dict(orient="records"), os.path.join(FL_RESULTS_DIR, "tuning", "sgd_grid.csv"))
    print("\nValidation grid (best first)")
    print(grid.to_string(index=False))


if __name__ == "__main__":
    main()
