"""
Official federated evaluation. Selects the best round's global model on
VALIDATION_PATH, chooses its thresholds on validation only, then scores
it once on COMMON_TEST_PATH (see federated_evaluation.py). This is the
number that counts for Objective 2.
"""

import argparse
import os
import sys

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import NUM_ROUNDS, RUN_ID
from src.utils.logging_utils import log_audit_event
from src.federated.federated_evaluation import select_and_evaluate
from src.utils.model_registry import load_index, register_training_run, update_best_pointer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--description",
        default="",
        help="Short note on what was deliberately changed for this run "
             "(only recorded if this run creates a NEW version).",
    )
    args = parser.parse_args()

    result = select_and_evaluate("Federated SGD Logistic Regression (final)")
    row = result["official"]
    selected_round = result["selected_round"]

    print(f"Selected round (on validation): {selected_round} of {result['rounds_available']}")
    print(f"Selected threshold (on validation): {row['Threshold']}")
    print(f"Official F1 (on common test): {row['F1-score']}")
    print(f"Official FPR (on common test): {row['False Positive Rate']}")
    print(f"Matched-recall FPR (on common test): {result['matched']['False Positive Rate']}")

    version, is_new = register_training_run(
        result["model"], row, description=args.description,
        selected_round=selected_round,
    )
    update_best_pointer()

    details = (
        f"official_F1={row['F1-score']}, official_FPR={row['False Positive Rate']}, "
        f"threshold={row['Threshold']}, selected_round={selected_round}, evaluated_on=common_test"
    )
    if RUN_ID:
        details += f", run_id={RUN_ID}"
    if not is_new:
        # The registry records whether this rerun reproduced the version's F1.
        record = next(v for v in load_index()["versions"] if v["version"] == version)
        within = record["rerun_history"][-1].get("within_tolerance")
        details += f", check={'PASS' if within else 'FAIL'}"

    log_audit_event(
        "MODEL_REGISTERED" if is_new else "REPRODUCIBILITY_CHECK",
        round_number=NUM_ROUNDS,
        model_version=f"Federated SGD {version}",
        details=details,
    )

    print(f"\nRegistered as version {version} (new version: {is_new})")


if __name__ == "__main__":
    main()
