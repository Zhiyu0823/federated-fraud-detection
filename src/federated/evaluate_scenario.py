"""
Final evaluation of a federated scenario run.

Same procedure as the official evaluation (federated_evaluation.py): the
best round is selected on validation, thresholds are chosen on
validation, then the model is scored once on the common test split.
Writes only to the scenario's own results folder. The model registry is
never touched, so scenario runs cannot change official versions.

Run with the scenario selected, for example:
    FL_SCENARIO=non_iid_label python -m src.federated.evaluate_scenario
"""

import json
import os
import sys

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import FL_SCENARIO, FL_RESULTS_DIR
from src.federated.federated_evaluation import select_and_evaluate
from src.models.model_family import FEDERATED_LABEL


def main():
    result = select_and_evaluate(f"{FEDERATED_LABEL} ({FL_SCENARIO})")
    row = result["official"]

    with open(os.path.join(FL_RESULTS_DIR, "federated_final_metrics.json"), "w") as f:
        json.dump({k: (float(v) if isinstance(v, (int, float)) else v) for k, v in row.items()}, f, indent=2)

    print(
        f"{FL_SCENARIO}: round {result['selected_round']}, threshold {row['Threshold']}, "
        f"F1 {row['F1-score']}, FPR {row['False Positive Rate']}, "
        f"ROC-AUC {row['ROC-AUC']}, PR-AUC {row['PR-AUC']}"
    )


if __name__ == "__main__":
    main()
