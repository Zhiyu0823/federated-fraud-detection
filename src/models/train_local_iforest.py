"""
Local (per-bank) Isolation Forest anomaly detector - training (POST-HOC DESIGN
CHANGE; pre-registered plan: results/anomaly_local_if/PLAN.md).

For every scenario and seed, one Isolation Forest per bank, fitted on that
bank's own training file only, with the unchanged IF settings and the same
shared scaler as the central IF. The file is read with usecols=FEATURE_COLUMNS,
so the Class column never reaches this code. Each bank also sets its
alert-budget cutoff from its own training scores. Nothing is sent to the
server or another bank. The central IF is only read, to set its own
alert-budget cutoff from its training data (train.csv, features only).

    python -m src.models.train_local_iforest
"""

import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config import config as cfg
from src.experiments.anomaly_ae_experiment import ISOLATION_FOREST_PATH, SHORT, sha256
from src.models.anomaly import build_pipeline
from src.preprocessing.preprocessing import load_scaler

LOCAL_IF_DIR = os.path.join(cfg.MODELS_DIR, "anomaly", "local_if")
MANIFEST_PATH = os.path.join(LOCAL_IF_DIR, "manifest.json")
PLAN_PATH = os.path.join("results", "anomaly_local_if", "PLAN.md")
# The file the central IF uses (official IID federated scaler).
SCALER_PATH = os.path.join("models", "shared_scaler.pkl")


def bank_train_path(seed, mode, bank):
    return os.path.join("data", "dataset1", "scenarios_multiseed", f"seed_{seed}", mode, f"{bank}_train.csv")


def model_path(seed, mode, bank):
    return os.path.join(LOCAL_IF_DIR, SHORT[mode], f"seed_{seed}", f"{bank}_iforest.pkl")


def load_features(path):
    """Feature columns only: the label column is never read."""
    return pd.read_csv(path, usecols=cfg.FEATURE_COLUMNS)[cfg.FEATURE_COLUMNS]


def anomaly_scores(model, features):
    """Higher = more unusual; the default rule flags score > 0 (decision_function < 0)."""
    return -model.decision_function(features)


def budget_cutoff(training_scores, rate=cfg.AE_TARGET_FLAG_RATE):
    """Cutoff flagging the share `rate` of the detector's own training rows (flag: score > cutoff)."""
    return float(np.quantile(training_scores, 1 - rate))


def train_bank(path, scaler, seed):
    features = load_features(path)
    model = build_pipeline(scaler, random_state=seed).fit(features)
    scores = anomaly_scores(model, features)
    return model, {"training_rows": int(len(features)),
                   "default_training_flag_rate": float(np.mean(scores > 0)),
                   "budget_cutoff": budget_cutoff(scores)}


def main():
    scaler = load_scaler(SCALER_PATH)
    run_id = datetime.now(timezone.utc).strftime("local_if_train_%Y%m%dT%H%M%SZ")
    entries = []
    for seed in cfg.MULTI_SEEDS:
        for mode in cfg.SCENARIO_MODES:
            for bank in cfg.BANK_NAMES:
                path = bank_train_path(seed, mode, bank)
                model, info = train_bank(path, scaler, seed)
                out = model_path(seed, mode, bank)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                joblib.dump(model, out)
                entries.append({"scenario": SHORT[mode], "mode": mode, "seed": seed, "bank": bank,
                                "random_state": seed, "training_file": path.replace("\\", "/"),
                                "training_file_sha256": sha256(path), "model": out.replace("\\", "/"),
                                "model_sha256": sha256(out), **info})
                print(f"seed {seed} {SHORT[mode]:8s} {bank}: {info['training_rows']} rows, "
                      f"default flag rate {info['default_training_flag_rate']:.4f}, "
                      f"budget cutoff {info['budget_cutoff']:.4f}", flush=True)

    central = joblib.load(ISOLATION_FOREST_PATH)
    central_scores = anomaly_scores(central, load_features(cfg.TRAIN_PATH))
    manifest = {
        "run_id": run_id, "finished": datetime.now(timezone.utc).isoformat(),
        "status": "POST-HOC DESIGN CHANGE - the deployed anomaly detector was a central Isolation Forest "
                  "trained on pooled data; per-bank Isolation Forests were added afterwards "
                  "(results/anomaly_local_if/PLAN.md)",
        "plan": PLAN_PATH, "plan_sha256": sha256(PLAN_PATH),
        "settings": {**{k: v for k, v in cfg.ISOLATION_FOREST_PARAMS.items() if k != "random_state"},
                     "random_state": "run seed", "scaler": SCALER_PATH, "scaler_sha256": sha256(SCALER_PATH),
                     "alert_budget": cfg.AE_TARGET_FLAG_RATE},
        "labels": "never read: every training file is loaded with usecols=FEATURE_COLUMNS",
        "central_if": {"model": ISOLATION_FOREST_PATH, "model_sha256": sha256(ISOLATION_FOREST_PATH),
                       "training_file": cfg.TRAIN_PATH, "training_rows": int(len(central_scores)),
                       "default_training_flag_rate": float(np.mean(central_scores > 0)),
                       "budget_cutoff": budget_cutoff(central_scores)},
        "models": entries,
    }
    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"{len(entries)} models; central IF budget cutoff {manifest['central_if']['budget_cutoff']:.4f}; "
          f"manifest {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
