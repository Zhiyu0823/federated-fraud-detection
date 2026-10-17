"""
Per-bank threshold calibration for an already-trained federated model.

SUPERSEDED (evaluation protocol v2): banks now train on their whole
partition, so the "monitor split" below is no longer held out from
training - running this against a v2 model would calibrate on training
rows. Its earlier results (protocol v1) remain valid as recorded; it is
not part of scripts/run_all_experiments.py.

Leakage and non-IID safety (as of protocol v1):
  - Each bank's threshold is chosen ONLY on that bank's own local monitor
    split: the exact same train_test_split(test_size=0.2, stratify=y) done
    inside FraudClient.__init__ on that bank's own training file. This
    holdout never leaves the bank conceptually (it is read directly from
    the bank's own training CSV) and is never used to train the model.
  - common_test.csv is never used to choose a threshold. It is scored
    exactly once per threshold, the same validation-only-selection rule
    used everywhere else in this project.
  - No row overlap is possible between a bank's monitor split and
    common_test by construction: common_test is carved out of the cleaned
    dataset once, before any bank partition exists (see make_splits.py /
    scenario_partitions.py), and every bank file is a subset of the
    training portion only.
  - Because each bank calibrates on its OWN data, this deliberately
    reflects that bank's local (possibly skewed) fraud rate under non-IID
    scenarios - the point of the experiment - rather than hiding it.

Does not retrain the model: loads the already-trained model for the
current FL_SCENARIO / EXP_SEED / FL_RUN_TAG and only computes thresholds.
Run with the same environment as the training run it is calibrating, e.g.:
    FL_SCENARIO=non_iid_label EXP_SEED=42 FL_RUN_TAG=globalweight \\
        python -m src.federated.calibrate_per_bank_thresholds
"""

import os
import sys

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_TRAIN_PATHS,
    BANK_NAMES,
    SHARED_SCALER_PATH,
    COMMON_TEST_PATH,
    RANDOM_STATE,
    FL_MODELS_DIR,
    FL_RESULTS_DIR,
    FL_SCENARIO,
)
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import metrics_from_predictions, select_best_threshold

MODEL_PATH = os.path.join(FL_MODELS_DIR, "federated_global_sgd.pkl")
OUTPUT_PATH = os.path.join(FL_RESULTS_DIR, "per_bank_threshold_results.csv")


def local_monitor_split(bank, scaler):
    df = pd.read_csv(BANK_TRAIN_PATHS[bank])
    X, y = transform(df, scaler)
    # Identical to FraudClient.__init__: this bank's own local-only holdout.
    _, X_monitor, _, y_monitor = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y,
    )
    return X_monitor, y_monitor


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Train this scenario/seed/run-tag first."
        )

    os.makedirs(FL_RESULTS_DIR, exist_ok=True)
    model = joblib.load(MODEL_PATH)
    scaler = load_scaler(SHARED_SCALER_PATH)

    X_test, y_test = transform(pd.read_csv(COMMON_TEST_PATH), scaler)

    rows = []
    thresholds = {}
    for bank in BANK_NAMES:
        X_monitor, y_monitor = local_monitor_split(bank, scaler)
        threshold = select_best_threshold(y_monitor, model.predict_proba(X_monitor)[:, 1])
        thresholds[bank] = threshold

        row = metrics_from_predictions(
            y_test,
            model.predict_proba(X_test)[:, 1],
            threshold,
            model_name=f"{bank} local threshold ({FL_SCENARIO})",
        )
        row["bank"] = bank
        row["threshold_source"] = "bank's own local holdout (never common_test)"
        rows.append(row)

    spread = round(max(thresholds.values()) - min(thresholds.values()), 4)
    for row in rows:
        row["threshold_spread_across_banks"] = spread

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_PATH, index=False)

    print(f"Per-bank thresholds ({FL_SCENARIO}): {thresholds}  spread={spread}")
    print(results[["bank", "Threshold", "F1-score", "Precision", "Recall", "False Positive Rate"]].to_string(index=False))
    print(f"Saved {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
