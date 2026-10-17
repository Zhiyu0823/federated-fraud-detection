"""
Meaningful model versioning for the federated SGD model.

A "version" identifies a distinct TRAINING CONFIGURATION (algorithm,
hyperparameters, class-weight method, random seed, number of clients,
number of rounds, partition mode, preprocessing version) - not a
training round, and not a training run. Re-running training with an
unchanged configuration matches the existing version instead of
creating new files; it only appends a "rerun" entry (used to verify
reproducibility, since a fixed RANDOM_STATE should give the same
result every time). A new version is created only when the
configuration actually changes.

Round-by-round progress during one run belongs in
results/federated_results.csv, not in the model registry.

Files:
  models/federated_global_sgd_v{N}.joblib          - the model for version N
  models/federated_global_sgd_v{N}_metadata.json    - its metadata (kept in sync)
  models/federated_global_sgd_best.joblib           - copy of the current best version
  models/federated_global_sgd_best_metadata.json    - its metadata
  models/registry/version_index.json                - full experiment history/index
"""

import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone

import joblib

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    MODELS_DIR,
    MODEL_REGISTRY_DIR,
    VERSION_INDEX_PATH,
    SGD_BASE_PARAMS,
    CLASS_WEIGHT_METHOD,
    RANDOM_STATE,
    NUM_CLIENTS,
    NUM_ROUNDS,
    PARTITION_MODE,
    PREPROCESSING_VERSION,
    REPRODUCIBILITY_F1_TOLERANCE,
    EVALUATION_PROTOCOL_VERSION,
    CHECKPOINT_SELECTION_METRIC,
    RUN_ID,
)


def build_config_snapshot():
    """
    Everything that defines "which model this is". If any of this
    changes between runs, it is a different version.
    """
    return {
        "algorithm": "SGDClassifier",
        "hyperparameters": SGD_BASE_PARAMS,
        "class_weight_method": CLASS_WEIGHT_METHOD,
        "random_state": RANDOM_STATE,
        "num_clients": NUM_CLIENTS,
        "num_rounds": NUM_ROUNDS,
        "partition_mode": PARTITION_MODE,
        "preprocessing_version": PREPROCESSING_VERSION,
        "evaluation_protocol": EVALUATION_PROTOCOL_VERSION,
        "round_selection": f"best validation {CHECKPOINT_SELECTION_METRIC}",
    }


def _protocol(record):
    # Versions registered before the protocol was recorded used v1.
    return record.get("evaluation_protocol", "v1")


def compute_config_fingerprint(config_snapshot):
    canonical = json.dumps(config_snapshot, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def load_index():
    if not os.path.exists(VERSION_INDEX_PATH):
        return {"versions": [], "selected_best_version": None}

    with open(VERSION_INDEX_PATH) as f:
        return json.load(f)


def save_index(index):
    os.makedirs(MODEL_REGISTRY_DIR, exist_ok=True)

    with open(VERSION_INDEX_PATH, "w") as f:
        json.dump(index, f, indent=2)


def _next_version_number(index):
    existing = [
        int(v["version"].lstrip("v")) for v in index["versions"]
    ]
    return max(existing, default=0) + 1


def _metadata_path(version):
    return os.path.join(
        MODELS_DIR, f"federated_global_sgd_{version}_metadata.json"
    )


def _model_path(version):
    return os.path.join(
        MODELS_DIR, f"federated_global_sgd_{version}.joblib"
    )


def _write_metadata_file(record):
    with open(_metadata_path(record["version"]), "w") as f:
        json.dump(record, f, indent=2)


def register_training_run(model, metrics, description="", selected_round=None):
    """
    Call once, after a training run finishes AND the model has been
    officially evaluated (threshold chosen on validation, scored on
    common_test - see evaluate_federated_final.py). `metrics` must be
    the row produced by that evaluation (Threshold, F1-score, False
    Positive Rate, ROC-AUC, PR-AUC).

    Returns (version, is_new):
      is_new=True  -> a new version was created (config changed)
      is_new=False -> matched an existing version (rerun, no new files)
    """

    config_snapshot = build_config_snapshot()
    fingerprint = compute_config_fingerprint(config_snapshot)

    index = load_index()
    timestamp = datetime.now(timezone.utc).isoformat()

    matching = next(
        (v for v in index["versions"] if v["config_fingerprint"] == fingerprint),
        None,
    )

    rerun_entry = {
        "timestamp": timestamp,
        "run_id": RUN_ID or None,
        "selected_round": selected_round,
        "f1_score": metrics["F1-score"],
        "false_positive_rate": metrics["False Positive Rate"],
    }

    if matching is not None:
        f1_diff = abs(matching["f1_score"] - metrics["F1-score"])
        within_tolerance = f1_diff <= REPRODUCIBILITY_F1_TOLERANCE
        rerun_entry["within_tolerance"] = within_tolerance

        matching.setdefault("rerun_history", []).append(rerun_entry)

        if not within_tolerance:
            print(
                f"WARNING: rerun of {matching['version']} produced F1="
                f"{metrics['F1-score']} vs recorded {matching['f1_score']} "
                f"(diff {f1_diff:.4f} > tolerance {REPRODUCIBILITY_F1_TOLERANCE}). "
                "Same configuration + fixed RANDOM_STATE should reproduce - "
                "investigate non-determinism (e.g. unseeded shuffling)."
            )
        else:
            print(
                f"Configuration matches existing {matching['version']} "
                "(reproducible). No new version created."
            )

        save_index(index)
        _write_metadata_file(matching)

        return matching["version"], False

    version_number = _next_version_number(index)
    version = f"v{version_number}"

    joblib.dump(model, _model_path(version))

    record = {
        "version": version,
        "config_fingerprint": fingerprint,
        **config_snapshot,
        "threshold": metrics["Threshold"],
        # v1 thresholds were probabilities; v2 SGD thresholds are log-odds.
        "threshold_scale": metrics.get("Score", "probability"),
        "threshold_probability": metrics.get("Threshold (probability)", metrics["Threshold"]),
        "selected_round": selected_round,
        "f1_score": metrics["F1-score"],
        "false_positive_rate": metrics["False Positive Rate"],
        "roc_auc": metrics.get("ROC-AUC"),
        "pr_auc": metrics.get("PR-AUC"),
        "training_timestamp": timestamp,
        "description": description,
        "model_path": _model_path(version),
        "rerun_history": [rerun_entry],
    }

    index["versions"].append(record)
    save_index(index)
    _write_metadata_file(record)

    print(f"Created new model version {version} (configuration changed).")

    return version, True


def update_best_pointer():
    """
    Copies whichever registered version has the highest F1 (tie-break:
    lower FPR) to federated_global_sgd_best.{joblib,metadata.json} and
    records it in the index as `selected_best_version`. Only versions
    evaluated under the current EVALUATION_PROTOCOL_VERSION compete:
    scores from an older protocol are not comparable.
    """

    index = load_index()

    candidates = [v for v in index["versions"] if _protocol(v) == EVALUATION_PROTOCOL_VERSION]
    if not candidates:
        print(f"No versions registered under evaluation protocol {EVALUATION_PROTOCOL_VERSION} yet.")
        return None

    best = max(
        candidates,
        key=lambda v: (v["f1_score"], -v["false_positive_rate"]),
    )

    shutil.copy(
        _model_path(best["version"]),
        os.path.join(MODELS_DIR, "federated_global_sgd_best.joblib"),
    )

    with open(
        os.path.join(MODELS_DIR, "federated_global_sgd_best_metadata.json"), "w",
    ) as f:
        json.dump(best, f, indent=2)

    index["selected_best_version"] = best["version"]
    save_index(index)

    print(
        f"Selected best model: {best['version']} "
        f"(F1={best['f1_score']}, FPR={best['false_positive_rate']})"
    )

    return best["version"]
