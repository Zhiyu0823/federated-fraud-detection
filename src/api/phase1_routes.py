"""
Read-only endpoints that feed the React dashboard (Phase 1).

Every value comes from files produced by the training/evaluation
pipeline - nothing is invented here. Raw transaction rows are never
returned except in the batch prediction response, which the caller
explicitly uploaded.
"""

import datetime
import json
import os
import sys
from functools import lru_cache
from typing import Annotated

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Query, UploadFile
from fastapi.responses import JSONResponse, Response

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    DATASET,
    DATASET_NAME,
    FEATURE_COLUMNS,
    FEATURE_ROLES,
    TARGET_COLUMN,
    CLEANED_DATA_PATH,
    COMMON_TEST_PATH,
    RAW_DATA_PATH,
    BANK_TRAIN_PATHS,
    RESULTS_DIR,
    MODELS_DIR,
    LOGS_DIR,
    SHARED_SCALER_PATH,
    NUM_CLIENTS,
    NUM_ROUNDS,
    RANDOM_STATE,
    PARTITION_MODE,
    SGD_BASE_PARAMS,
    CLASS_WEIGHT_METHOD,
    PREPROCESSING_VERSION,
    FEDERATED_MONITOR_THRESHOLD,
    USE_TLS,
    TLS_CA_CERT_PATH,
    TLS_SERVER_CERT_PATH,
    TLS_SERVER_KEY_PATH,
    VERSION_INDEX_PATH,
    COMMUNICATION_LOG_PATH,
    AUDIT_LOG_PATH,
    OBJECTIVE_VALIDATION_PATH,
    BANK_NAMES,
)
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.client_auth import CLIENT_KEYS_PATH
from src.utils.logging_utils import model_version_for_event

APP_VERSION = "1.0.0-phase1"


def _join(labels):
    """"Time, V1–V28 and Amount"."""
    return labels[0] if len(labels) == 1 else f"{', '.join(labels[:-1])} and {labels[-1]}"


# Input features described from DATASET (config/config.py).
FEATURE_LABELS = _join([group["label"] for group in DATASET["feature_groups"]])
PLAIN_FEATURE_LABELS = [g["label"] for g in DATASET["feature_groups"] if not g["anonymised"]]
ANONYMISED_FEATURE_LABELS = [g["label"] for g in DATASET["feature_groups"] if g["anonymised"]]
FEDERATED_MODEL_PATH = os.path.join(MODELS_DIR, "federated_global_sgd.pkl")
ISOLATION_FOREST_PATH = os.path.join(MODELS_DIR, "isolation_forest.pkl")
ISOLATION_FOREST_PREDICTIONS = os.path.join(RESULTS_DIR, "isolation_forest_predictions.csv")
# Written by src/experiments/anomaly_ae_experiment.py (post-hoc design change,
# results/anomaly_ae/PLAN.md): which anomaly detector the deployment rule chose.
DEPLOYED_DETECTOR_PATH = os.path.join(MODELS_DIR, "anomaly", "deployed_detector.json")
COMPARISON_PATH = os.path.join(RESULTS_DIR, "final_model_comparison_v2.csv")
TLS_EVIDENCE_PATH = os.path.join(LOGS_DIR, "tls_security_evidence.txt")
AUTH_EVIDENCE_PATH = os.path.join(LOGS_DIR, "auth_rejection_evidence.txt")
MAX_RETURNED_ROWS = 1000
MAX_UPLOAD_MB = 200
# Review order: fraud + anomaly, fraud only, anomaly only, neither.
REVIEW_PRIORITIES = ["Highest", "High", "Medium", "Normal"]
ID_COLUMN = "transaction_id"
COMMUNICATION_RESULTS = {
    "MODEL_UPDATE_SENT": "Verified",
    "EVALUATION_METRICS_SENT": "Received",
}

router = APIRouter()


def _clean_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _nan_to_none(records):
    return [
        {key: _clean_value(value) for key, value in row.items()}
        for row in records
    ]


def _read_csv_or_none(path):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def _raw_dataset_summary():
    raw = pd.read_csv(RAW_DATA_PATH)
    cleaned = pd.read_csv(CLEANED_DATA_PATH)

    fraud = int((cleaned[TARGET_COLUMN] == 1).sum())
    legit = int((cleaned[TARGET_COLUMN] == 0).sum())
    duplicates = raw[raw.duplicated()]

    return {
        "dataset": DATASET_NAME,
        "raw_rows": int(len(raw)),
        "cleaned_rows": int(len(cleaned)),
        "feature_count": len(FEATURE_COLUMNS),
        "fraud_count": fraud,
        "legitimate_count": legit,
        "fraud_percentage": round(fraud / len(cleaned) * 100, 4),
        "missing_values": int(raw.isnull().sum().sum()),
        "duplicate_rows": int(len(duplicates)),
        # Data-quality detail: how much the duplicate removal changed the data.
        "duplicate_fraud_rows": int((duplicates[TARGET_COLUMN] == 1).sum()),
        "raw_fraud_count": int((raw[TARGET_COLUMN] == 1).sum()),
        "numeric_features": bool(all(pd.api.types.is_numeric_dtype(cleaned[c]) for c in FEATURE_COLUMNS)),
    }


@router.get("/dataset/summary")
def dataset_summary():
    return {"success": True, **_raw_dataset_summary()}


@router.get("/dataset/schema")
def dataset_schema():
    """The input features as configured (DATASET in config/config.py), for the dashboard's descriptions."""
    return {
        "success": True,
        "dataset": DATASET_NAME,
        "summary": DATASET.get("summary"),
        "target_column": TARGET_COLUMN,
        "feature_count": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "feature_labels": FEATURE_LABELS,
        "anonymised": bool(ANONYMISED_FEATURE_LABELS),
        "anonymised_labels": ANONYMISED_FEATURE_LABELS,
        "groups": [{key: group[key] for key in ("label", "role", "anonymised", "description")}
                   | {"column_count": len(group["columns"])} for group in DATASET["feature_groups"]],
        "transforms": DATASET["transforms"],
    }


@lru_cache(maxsize=1)
def _partition_stats():
    stats = {}
    total = 0

    for bank in BANK_NAMES:
        df = pd.read_csv(BANK_TRAIN_PATHS[bank])
        fraud = int((df[TARGET_COLUMN] == 1).sum())
        rows = int(len(df))
        total += rows
        stats[bank] = {
            "records": rows,
            "fraud_records": fraud,
            "legitimate_records": rows - fraud,
            "fraud_percentage": round(fraud / rows * 100, 4) if rows else 0.0,
        }

    for bank in stats:
        stats[bank]["share_of_training_data"] = round(
            stats[bank]["records"] / total * 100, 2
        )

    return stats


@router.get("/institutions")
def institutions():
    return {
        "success": True,
        "partition_mode": PARTITION_MODE,
        "institutions": _partition_stats(),
        "raw_data_location": "Each institution keeps its own partition locally.",
    }


@router.get("/comparison")
def comparison():
    df = _read_csv_or_none(COMPARISON_PATH)
    if df is None:
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Comparison results not found."},
        )

    rows = _nan_to_none(df.to_dict(orient="records"))
    for row in rows:
        row["track"] = "Benchmark (Random Forest)" if "RF" in row["Model"] else "Controlled (SGD)"

    return {"success": True, "models": rows}


@router.get("/experiment/validation")
def experiment_validation():
    df = _read_csv_or_none(OBJECTIVE_VALIDATION_PATH)
    if df is None:
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Experiment validation has not been run yet."},
        )

    record = _nan_to_none(df.to_dict(orient="records"))[0]

    return {
        "success": True,
        "integrity_checks": _integrity_checks(),
        "objectives": record,
        "note": "Each check is recomputed from the files on disk when this page is requested.",
    }


def _sha256(path):
    import hashlib

    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _check(name, run):
    try:
        passed, detail = run()
    except Exception as error:  # a missing file is a failed check, not a crash
        passed, detail = False, f"could not run: {error}"
    return {"check": name, "pass": bool(passed), "detail": detail}


def _integrity_checks():
    """
    Runtime fairness and integrity checks of the official result: recomputed
    from the files on disk, so stale or mismatched artifacts show up.
    """
    from config.config import SCALER_STATISTICS_PATH, VALIDATION_PATH
    from src.preprocessing.preprocessing import scaler_from_statistics
    from src.utils.evaluation import fraud_scores, metrics_from_predictions, select_best_threshold
    from src.utils.model_registry import build_config_snapshot, compute_config_fingerprint

    manifest_path = os.path.join(RESULTS_DIR, "run_manifest.json")
    final_path = os.path.join(RESULTS_DIR, "federated_final_results.csv")

    def registry_record():
        with open(VERSION_INDEX_PATH) as f:
            index = json.load(f)
        return next(v for v in index["versions"] if v["version"] == index["selected_best_version"])

    def same_test_set():
        with open(manifest_path) as f:
            recorded = json.load(f)["data_sha256"][COMMON_TEST_PATH]
        return _sha256(COMMON_TEST_PATH) == recorded, "common_test.csv matches the hash recorded by the official run"

    def scaler_from_bank_statistics():
        with open(SCALER_STATISTICS_PATH) as f:
            stats = json.load(f)
        rebuilt = scaler_from_statistics(list(stats["per_bank"].values()))
        scaler = _load_artifact(SHARED_SCALER_PATH)
        same = np.allclose(rebuilt.mean_, scaler.mean_) and np.allclose(rebuilt.scale_, scaler.scale_)
        return same, f"shared scaler equals the one rebuilt from {len(stats['per_bank'])} banks' aggregate statistics"

    def threshold_from_validation():
        scaler = _load_artifact(SHARED_SCALER_PATH)
        model = _load_artifact(FEDERATED_MODEL_PATH)
        X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
        recomputed = select_best_threshold(y_val, fraud_scores(model, X_val))
        stored = float(pd.read_csv(final_path).iloc[0]["Threshold"])
        return np.isclose(recomputed, stored), f"threshold re-derived on validation.csv: {recomputed:.6f} (stored {stored:.6f})"

    def result_reproduces():
        scaler = _load_artifact(SHARED_SCALER_PATH)
        model = _load_artifact(FEDERATED_MODEL_PATH)
        X_test, y_test = transform(_common_test_set(), scaler)
        stored = pd.read_csv(final_path).iloc[0]
        row = metrics_from_predictions(y_test, fraud_scores(model, X_test), float(stored["Threshold"]))
        same = all(int(row[k]) == int(stored[k]) for k in ("TP", "FP", "TN", "FN"))
        return same, f"Deployed model on the test set: TP {row['TP']}, FP {row['FP']} (stored TP {int(stored['TP'])}, FP {int(stored['FP'])})"

    def deployed_is_registered():
        record = registry_record()
        same = _sha256(FEDERATED_MODEL_PATH) == _sha256(record["model_path"].replace("\\", os.sep))
        return same, f"prediction model file is byte-identical to registry {record['version']}"

    def configuration_unchanged():
        record = registry_record()
        current = compute_config_fingerprint(build_config_snapshot())
        return current == record["config_fingerprint"], (
            f"current configuration fingerprint {current} vs registered {record['config_fingerprint']}"
        )

    def same_classifier():
        federated = _load_artifact(FEDERATED_MODEL_PATH)
        centralized = _load_artifact(os.path.join(MODELS_DIR, "centralized_sgd.pkl"))
        keys = ("loss", "penalty", "alpha", "learning_rate", "eta0")
        fp, cp = federated.get_params(), centralized.get_params()
        same = type(federated) is type(centralized) and all(fp[k] == cp[k] for k in keys)
        names = [k.replace("_", " ") for k in keys]
        return same, (f"{type(federated).__name__} with identical {', '.join(names[:-1])} and {names[-1]} "
                      "for federated and centralized models")

    return [
        _check("Same test dataset", same_test_set),
        _check("Same preprocessing", scaler_from_bank_statistics),
        _check("Consistent classifier configuration", same_classifier),
        _check("Threshold selected using validation data only", threshold_from_validation),
        _check("Reported metrics reproduced", result_reproduces),
        _check("Deployed model matches registered version", deployed_is_registered),
        _check("Configuration unchanged since registration", configuration_unchanged),
    ]


@router.get("/privacy/summary")
def privacy_summary():
    log = _read_csv_or_none(COMMUNICATION_LOG_PATH)
    if log is None or log.empty:
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Communication log is empty or missing."},
        )

    raw_shared = int(log["raw_records_shared"].astype(str).str.lower().eq("true").sum())
    param_events = log[log["payload_type"] == "model_parameters"]

    return {
        "success": True,
        "total_communication_events": int(len(log)),
        "federated_rounds": int(log["round"].nunique()),
        "participating_institutions": sorted(log["client_id"].dropna().unique().tolist()),
        "payload_types": sorted(log["payload_type"].dropna().unique().tolist()),
        "model_parameter_count": int(param_events["parameter_count"].max()) if not param_events.empty else 0,
        "raw_records_transmitted": raw_shared,
        "privacy_validation_status": "PASS" if raw_shared == 0 else "FAIL",
    }


@router.get("/communication-log")
def communication_log(limit: int = 200):
    log = _read_csv_or_none(COMMUNICATION_LOG_PATH)
    if log is None:
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Communication log not found."},
        )

    log = log.tail(limit).iloc[::-1]
    rows = _nan_to_none(log.to_dict(orient="records"))
    for row in rows:
        rejected = str(row["event_type"]).endswith("_REJECTED")
        row["raw_records_shared"] = str(row["raw_records_shared"]).lower() == "true"
        # Logs written before payload validation existed have no payload_check.
        row.setdefault("payload_check", None)
        if rejected:
            # Discarded before aggregation; the reason is in payload_check.
            row["result"] = "Rejected"
        elif row["raw_records_shared"]:
            row["result"] = "Privacy violation"
        else:
            # Updates are logged only after the server has validated the
            # payload and the client's HMAC tag and accepted them.
            row["result"] = COMMUNICATION_RESULTS.get(row["event_type"], "Logged")

    return {"success": True, "events": rows}


AUDIT_DETAIL_LABELS = {
    # Round-level evaluation uses a fixed monitoring threshold on each
    # bank's local holdout - not the official result.
    "F1": "Monitoring F1",
    "FPR": "Monitoring FPR",
    "monitoring_F1": "Monitoring F1",
    "monitoring_FPR": "Monitoring FPR",
    "training_F1": "Training F1 (in-sample)",
    "training_FPR": "Training FPR (in-sample)",
    "official_F1": "Official F1",
    "official_FPR": "Official FPR",
    "examples": "Training records",
    "aggregation": "Aggregation",
    "threshold": "Threshold",
}


def _detail_label(key):
    """Display label for a logged detail key, e.g. "examples" -> "Training records"."""
    if key in AUDIT_DETAIL_LABELS:
        return AUDIT_DETAIL_LABELS[key]
    text = key.replace("_", " ")
    return text[:1].upper() + text[1:]
REGISTRY_EVENT_TYPES = {"MODEL_REGISTERED", "REPRODUCIBILITY_CHECK"}


def _format_detail_value(value):
    return f"{int(value):,}" if value.isdigit() and len(value) > 3 else value


def _final_model_summary(f1, fpr, threshold):
    return f"Official F1: {f1} · FPR: {fpr} · Threshold: {threshold} · Common test"


def _present_audit_event(row):
    """
    Display form of one stored audit row; the log file is not modified.
    Splits the client out of Details, fills the model version from the
    round (Global R{n}), and labels round-level metrics as monitoring.
    """
    event_type = row["event_type"]
    round_number = row.get("round")
    client = None
    raw = {}
    pairs = []
    for part in str(row.get("details") or "").split(","):
        part = part.strip()
        if not part:
            continue
        key, _, value = part.partition("=")
        if key == "client":
            client = value
        elif value:
            raw[key] = value
            pairs.append((key, _format_detail_value(value)))
        else:
            pairs.append((None, part))

    base = {
        "timestamp": row["timestamp"],
        "event_type": event_type,
        "round": round_number,
        "client": client,
        "model_version": row.get("model_version") or model_version_for_event(event_type, round_number),
        "status": None,
        "source": "audit log",
    }

    # Final-model events: compact summary, with the outcome as a badge.
    if event_type in REGISTRY_EVENT_TYPES:
        return {
            **base,
            "details": _final_model_summary(raw.get("official_F1"), raw.get("official_FPR"), raw.get("threshold")),
            "status": raw.get("check", "PASS") if event_type == "REPRODUCIBILITY_CHECK" else "Registered",
        }

    # Rows logged before these fields were recorded get the same context
    # the server now writes (aggregation strategy, monitoring threshold).
    keys = {k for k, _ in pairs}
    if event_type == "MODEL_AGGREGATED" and not pairs:
        pairs.append(("aggregation", "FedAvg"))
    if event_type == "GLOBAL_MODEL_SAVED" and not pairs:
        pairs.append(("file", os.path.basename(FEDERATED_MODEL_PATH)))
    if event_type == "MODEL_EVALUATED" and "threshold" not in keys:
        pairs.append(("threshold", str(FEDERATED_MONITOR_THRESHOLD)))

    details = " · ".join(f"{_detail_label(k)}: {v}" if k else v for k, v in pairs)
    return {**base, "details": details or None}


def _registry_audit_events(since):
    """
    Final-model registration events taken from the model registry, for logs
    written before evaluate_federated_final.py recorded them itself. Only
    entries from the logged training session onward are included.
    """
    if not os.path.exists(VERSION_INDEX_PATH):
        return []
    with open(VERSION_INDEX_PATH) as f:
        index = json.load(f)

    events = []
    for version in index.get("versions", []):
        for position, run in enumerate(version.get("rerun_history", [])):
            if since and run["timestamp"] < since:
                continue
            if position == 0:
                status = "Registered"
            else:
                status = "PASS" if run.get("within_tolerance") else "FAIL"
            events.append({
                "timestamp": run["timestamp"],
                "event_type": "MODEL_REGISTERED" if position == 0 else "REPRODUCIBILITY_CHECK",
                "round": NUM_ROUNDS,
                "client": None,
                "model_version": f"Federated SGD {version['version']}",
                "details": _final_model_summary(
                    run["f1_score"], run["false_positive_rate"], version.get("threshold"),
                ),
                "status": status,
                "source": "model registry",
            })
    return events


@router.get("/audit-log")
def audit_log(limit: int = 200):
    log = _read_csv_or_none(AUDIT_LOG_PATH)
    if log is None:
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Audit log not found."},
        )

    records = _nan_to_none(log.to_dict(orient="records"))
    events = [_present_audit_event(row) for row in records]
    if not any(e["event_type"] in REGISTRY_EVENT_TYPES for e in events):
        since = min((e["timestamp"] for e in events), default=None)
        events.extend(_registry_audit_events(since))

    events.sort(key=lambda e: e["timestamp"], reverse=True)
    return {"success": True, "events": events[:limit]}


# Threshold rule of each evaluation protocol (the registry stores the protocol,
# not the rule): v2 picks the F1-optimal log-odds threshold on validation.
THRESHOLD_SELECTION_BY_PROTOCOL = {"v2": "F1-optimal on validation"}


@router.get("/model-versions")
def model_versions():
    if not os.path.exists(VERSION_INDEX_PATH):
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "No model versions registered yet."},
        )

    with open(VERSION_INDEX_PATH) as f:
        index = json.load(f)

    selected = index.get("selected_best_version")
    versions = []
    for record in index["versions"]:
        versions.append({
            "version": record["version"],
            "training_date": record["training_timestamp"],
            "algorithm": record["algorithm"],
            "num_clients": record["num_clients"],
            "federated_rounds": record["num_rounds"],
            "f1_score": record["f1_score"],
            "false_positive_rate": record["false_positive_rate"],
            "roc_auc": record.get("roc_auc"),
            "threshold": record["threshold"],
            "description": record.get("description", ""),
            "status": "Active" if record["version"] == selected else "Candidate",
            "configuration": {
                "learning_rate": record.get("hyperparameters", {}).get("eta0"),
                "regularisation": record.get("hyperparameters", {}).get("alpha"),
                "loss": record.get("hyperparameters", {}).get("loss"),
                "class_weight_method": record.get("class_weight_method"),
                "checkpoint_selection": record.get("round_selection"),
                "selected_round": record.get("selected_round"),
                "evaluation_protocol": record.get("evaluation_protocol"),
                "threshold_selection": THRESHOLD_SELECTION_BY_PROTOCOL.get(record.get("evaluation_protocol")),
            },
        })

    return {"success": True, "selected_version": selected, "versions": versions}


def _bank_label(bank):
    return f"Bank {bank[-1].upper()}"


# The institution whose transactions are scored (and, for the local
# Isolation Forest, whose own model scores them).
BankQuery = Annotated[str, Query(pattern="^(bank_a|bank_b|bank_c)$")]


def _deployment_pointer():
    try:
        with open(DEPLOYED_DETECTOR_PATH) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def active_anomaly_detector(bank=BANK_NAMES[0]):
    """
    The anomaly detector the dashboard and predictions use for `bank`'s
    transactions: the detector the pre-registered deployment rule selected,
    if its files exist; otherwise the central Isolation Forest (central
    baseline). The local Isolation Forest scores each bank's transactions
    with that bank's own model.
    """
    deployed = _deployment_pointer() or {}
    bank_slice = (deployed.get("bank_slices") or {}).get(bank)
    common = {"bank": bank, "run_id": deployed.get("run_id"), "decision": deployed.get("decision")}
    if (deployed.get("active") == "federated_ae"
            and os.path.exists(deployed.get("model", "")) and os.path.exists(deployed.get("predictions", ""))):
        return {
            "kind": "federated_ae", "name": deployed["detector"], "training": deployed["training"],
            "partition": deployed.get("partition"), "score": "reconstruction error (mean squared)",
            "threshold": deployed["threshold"], "threshold_method": deployed["threshold_method"],
            "alert_budget": deployed["target_flag_rate"], "model": deployed["model"],
            "predictions": deployed["predictions"], "post_hoc_design_change": True, "model_bank": None, **common,
        }
    local_model = ((deployed.get("bank_models") or {}).get(bank) or {}).get("model")
    if deployed.get("active") == "local_if" and local_model and os.path.exists(local_model):
        return {
            "kind": "local_if", "name": "Isolation Forest (local)",
            "training": f"Trained locally at {_bank_label(bank)} on its own training data only; no data or model shared",
            "partition": f"{_bank_label(bank)}'s training data, {deployed['partition']}",
            "score": "negative isolation score", "threshold": deployed["threshold"],
            "threshold_method": deployed["threshold_method"], "alert_budget": None, "model": local_model,
            "predictions": bank_slice, "post_hoc_design_change": True, "model_bank": bank, **common,
        }
    return {
        "kind": "central_if", "name": "Isolation Forest (central baseline)",
        "training": "Central: trained on the pooled training data of all banks",
        "partition": "pooled train.csv", "score": "negative isolation score",
        "threshold": 0.0, "threshold_method": "Isolation Forest built-in rule (decision function < 0)",
        "alert_budget": None, "model": ISOLATION_FOREST_PATH,
        "predictions": bank_slice if bank_slice and os.path.exists(bank_slice) else ISOLATION_FOREST_PREDICTIONS,
        "post_hoc_design_change": False, "model_bank": None, **common,
    }


def _input_width(artifact):
    """Number of input features a saved model or scaler was fitted on (None if it does not record one)."""
    if hasattr(artifact, "steps"):  # pipeline: the estimator at the end
        artifact = artifact.steps[-1][1]
    artifact = getattr(artifact, "model", artifact)  # autoencoder detector wraps its network
    return getattr(artifact, "n_features_in_", None)


def model_feature_mismatches():
    """
    Deployed model files whose number of input features differs from
    FEATURE_COLUMNS (config/config.py). Files that do not exist are skipped;
    their absence is reported elsewhere.
    """
    deployed = _deployment_pointer() or {}
    files = [("federated model", FEDERATED_MODEL_PATH), ("shared scaler", SHARED_SCALER_PATH),
             ("central Isolation Forest", ISOLATION_FOREST_PATH)]
    files += [(f"local Isolation Forest ({bank})", entry.get("model"))
              for bank, entry in (deployed.get("bank_models") or {}).items()]
    if deployed.get("active") == "federated_ae":
        files.append(("federated autoencoder", deployed.get("model")))
    problems = []
    for label, path in files:
        if not path or not os.path.exists(path):
            continue
        width = _input_width(_load_artifact(path))
        if width is not None and width != len(FEATURE_COLUMNS):
            problems.append(f"{label} ({path}) was fitted on {width} features, the configuration defines {len(FEATURE_COLUMNS)}")
    return problems


def _detector_summary(detector):
    return {k: detector[k] for k in ("kind", "name", "training", "partition", "score", "threshold",
                                     "threshold_method", "alert_budget", "run_id", "post_hoc_design_change",
                                     "bank", "model_bank")}


def _anomaly_comparison(detector, bank):
    """Deployed detector vs the other Isolation Forest on `bank`'s test slice (from the evaluation run)."""
    metrics = ((_deployment_pointer() or {}).get("bank_comparison") or {}).get(bank)
    if not metrics:
        return None
    deployed = "Local IF" if detector["kind"] == "local_if" else "Central IF"
    names = {"Local IF": f"Isolation Forest, trained locally at {_bank_label(bank)}",
             "Central IF": "Isolation Forest, central baseline"}
    rows = []
    for name in sorted(metrics, key=lambda n: n != deployed):
        role = "deployed" if name == deployed else "central baseline" if name == "Central IF" else "evaluated, not deployed"
        rows.append({"detector": names[name], "role": role,
                     **{k: _json_number(v) if isinstance(v, float) else v for k, v in metrics[name].items()}})
    return rows


@router.get("/anomaly/detector")
def anomaly_detector(bank: BankQuery = BANK_NAMES[0]):
    return {"success": True, **_detector_summary(active_anomaly_detector(bank))}


@router.get("/anomaly/scores")
def anomaly_scores(bank: BankQuery = BANK_NAMES[0]):
    detector = active_anomaly_detector(bank)
    df = _read_csv_or_none(detector["predictions"])
    if df is None:
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Anomaly predictions not found."},
        )

    if "Local IF Score" in df.columns:
        # The bank's held-out test slice, scored by both Isolation Forests in the evaluation run.
        scores = df["Local IF Score" if detector["kind"] == "local_if" else "Central IF Score"]
        flags = scores > detector["threshold"]
        scope = f"{_bank_label(bank)}'s held-out test transactions (official IID partition, seed 42)"
    else:
        scores, flags, scope = df["Anomaly Score"], df["Anomaly Prediction"] == 1, "the common test set"

    return {
        "success": True,
        "detector": _detector_summary(detector),
        "default_threshold": detector["threshold"],
        "transactions": int(len(df)),
        "rows_scope": scope,
        "scores": [round(float(s), 6) for s in scores],
        "actual_fraud": [int(c) for c in df["Actual Class"]],
        "default_anomaly_count": int(flags.sum()),
        "comparison": _anomaly_comparison(detector, bank),
        "note": "Anomaly flags indicate unusual behaviour and do not confirm fraud.",
    }


@router.get("/explain/linear")
def explain_linear():
    if not os.path.exists(FEDERATED_MODEL_PATH):
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Federated model not found."},
        )

    model = _load_artifact(FEDERATED_MODEL_PATH)
    coefficients = model.coef_.ravel()

    # Directions describe the model's effect on the log-odds, not a causal
    # business-risk claim. Ranked by magnitude; the sign is preserved.
    features = [
        {
            "feature": name,
            "coefficient": round(float(value), 6),
            "direction": "Toward fraud" if value > 0 else "Toward legitimate",
        }
        for name, value in zip(FEATURE_COLUMNS, coefficients)
    ]
    features.sort(key=lambda row: abs(row["coefficient"]), reverse=True)

    return {
        "success": True,
        "model": f"Federated SGD Logistic Regression {_selected_model_version()}",
        "intercept": round(float(model.intercept_[0]), 6),
        "features": features,
        "caveat": (
            f"{_join(PLAIN_FEATURE_LABELS)} retain their original dataset meaning, while "
            f"{_join(ANONYMISED_FEATURE_LABELS)} are anonymised features with limited business-level "
            "interpretability. The model can therefore be explained in terms of feature influence and "
            "prediction contribution, but the anonymised features cannot be assigned direct business meaning."
            if ANONYMISED_FEATURE_LABELS else
            "Every input feature keeps its original dataset meaning."
        ),
    }


def _secure_aggregation_state():
    from src.api.evaluation_routes import secure_aggregation_state

    return secure_aggregation_state()


@router.get("/security/status")
def security_status():
    certificates = {
        "ca_certificate": os.path.exists(TLS_CA_CERT_PATH),
        "server_certificate": os.path.exists(TLS_SERVER_CERT_PATH),
        "server_key": os.path.exists(TLS_SERVER_KEY_PATH),
    }

    evidence = None
    if os.path.exists(TLS_EVIDENCE_PATH):
        with open(TLS_EVIDENCE_PATH, encoding="utf-8") as f:
            evidence = f.read()

    # Client-update authentication (src/utils/client_auth.py): banks attach a
    # per-client HMAC-SHA256 tag to each update; the server verifies it before
    # aggregating. Reported as implemented only if the key file exists.
    # The evidence file states the total ("... UPDATE_REJECTED: 20") and
    # then lists a few sample audit lines.
    secure = _secure_aggregation_state()
    rejected_updates = 0
    if os.path.exists(AUTH_EVIDENCE_PATH):
        with open(AUTH_EVIDENCE_PATH, encoding="utf-8") as f:
            for line in f:
                if "UPDATE_REJECTED:" in line:
                    rejected_updates = int(line.rsplit(":", 1)[1])
                    break

    return {
        "success": True,
        "tls_enabled": bool(USE_TLS),
        "certificates": certificates,
        "unauthorised_connection_test": (
            {"result": "Rejected as expected", "evidence": "Insecure connection refused · tls_security_evidence.txt"}
            if evidence and "REJECTED" in evidence
            else {"result": "Not recorded", "evidence": None}
        ),
        "client_authentication": "Implemented" if os.path.exists(CLIENT_KEYS_PATH) else "Keys missing",
        # HMAC is a message authentication code over a shared secret, not a
        # digital signature.
        "client_authentication_method": "Per-client HMAC-SHA256 message authentication",
        "client_authentication_method_detail": "Per-client shared secret key; the MAC is bound to the round and the model parameters.",
        "client_authentication_test": (
            {
                "result": "Rejected as expected",
                "evidence": f"{rejected_updates} wrong-key updates refused · auth_rejection_evidence.txt",
            }
            if rejected_updates
            else {"result": "Not recorded", "evidence": None}
        ),
        "future_privacy_enhancements": {
            "secure_aggregation": secure["label"],
            "secure_aggregation_detail": secure["detail"],
            "secure_aggregation_enabled_official_run": secure["enabled_official_run"],
            "differential_privacy": (
                "Evaluated, not enabled" if os.path.isdir(os.path.join(RESULTS_DIR, "dp")) else "Not implemented"
            ),
        },
    }


@router.get("/system/info")
def system_info():
    model_last_loaded = None
    if os.path.exists(FEDERATED_MODEL_PATH):
        mtime = os.path.getmtime(FEDERATED_MODEL_PATH)
        model_last_loaded = datetime.datetime.fromtimestamp(mtime, datetime.timezone.utc).isoformat()

    best = None
    if os.path.exists(VERSION_INDEX_PATH):
        with open(VERSION_INDEX_PATH) as f:
            best = json.load(f).get("selected_best_version")

    return {
        "success": True,
        "application_version": APP_VERSION,
        "current_dataset": DATASET_NAME,
        "number_of_federated_clients": NUM_CLIENTS,
        "current_model_version": best,
        "last_model_load": model_last_loaded,
        # Exact configuration identifier, for reproducibility (the Training page shows a readable name).
        "class_weight_method": CLASS_WEIGHT_METHOD,
    }


@router.get("/training/config")
def training_config():
    return {
        "success": True,
        "algorithm": "SGDClassifier (logistic regression)",
        "random_seed": RANDOM_STATE,
        "federated_rounds": NUM_ROUNDS,
        "number_of_clients": NUM_CLIENTS,
        "partition_mode": PARTITION_MODE,
        "hyperparameters": SGD_BASE_PARAMS,
        "class_weight_method": CLASS_WEIGHT_METHOD,
        "preprocessing_version": PREPROCESSING_VERSION,
        "monitor_threshold": FEDERATED_MONITOR_THRESHOLD,
        "official_threshold_policy": "Selected on validation data, scored once on common test data",
    }


# ============================================================
# Prediction (batch upload + single test-set demonstration)
# ============================================================

def _decision_threshold():
    """
    (threshold on the model's log-odds, probability equivalent for display).
    Protocol v2 results store the threshold in log-odds ("Score" column),
    because predicted probabilities saturate at 1.0; v1 results stored a
    probability, converted here.
    """
    path = os.path.join(RESULTS_DIR, "federated_final_results.csv")
    if not os.path.exists(path):
        return 0.0, 0.5
    row = pd.read_csv(path).iloc[0]
    if row.get("Score") == "log-odds":
        return float(row["Threshold"]), float(row["Threshold (probability)"])
    probability = float(row["Threshold"])
    log_odds = float(np.log(probability / (1 - probability))) if probability < 1 else np.inf
    return log_odds, probability


@lru_cache(maxsize=8)
def _load_cached(path, modified):
    return joblib.load(path)


def _load_artifact(path):
    """
    joblib file loaded once per version on disk: cached by (path, modification
    time), so requests reuse it but a retrained model is picked up at once.
    """
    return _load_cached(path, os.path.getmtime(path))


def _json_number(value):
    return round(float(value), 6) if np.isfinite(value) else None


def _selected_model_version():
    try:
        with open(VERSION_INDEX_PATH) as f:
            return json.load(f).get("selected_best_version") or "(unversioned)"
    except (OSError, ValueError):
        return "(unversioned)"


def _models_missing_response():
    if not os.path.exists(FEDERATED_MODEL_PATH) or not os.path.exists(ISOLATION_FOREST_PATH):
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Model files are missing."},
        )
    return None


def _score_features(features, bank=BANK_NAMES[0]):
    """
    Score raw Dataset 1 features (FEATURE_COLUMNS only) with the final
    federated model and the anomaly detector active for `bank`. `X` is the
    exact engineered + scaled representation the federated model receives,
    returned so per-feature contributions can be computed on it.
    """
    scaler = _load_artifact(SHARED_SCALER_PATH)
    X, _ = transform(features.assign(**{TARGET_COLUMN: 0}), scaler)

    federated = _load_artifact(FEDERATED_MODEL_PATH)
    probabilities = federated.predict_proba(X)[:, 1]
    # Decisions and ranking use the log-odds: probabilities of the most
    # suspicious transactions are all exactly 1.0 in floating point.
    log_odds = federated.decision_function(X)
    threshold_log_odds, threshold = _decision_threshold()

    # Every anomaly detector file carries its own preprocessing, so it takes
    # the raw features. The local Isolation Forest is the bank's own model.
    detector = active_anomaly_detector(bank)
    if detector["kind"] == "federated_ae":
        autoencoder = _load_artifact(detector["model"])
        anomaly_scores = autoencoder.score(features)
        is_anomaly = anomaly_scores > autoencoder.threshold
    else:
        isolation = _load_artifact(detector["model"])
        is_anomaly = isolation.predict(features) == -1
        anomaly_scores = -isolation.decision_function(features)

    is_fraud = log_odds >= threshold_log_odds

    # Review priority combines the two independent signals for an analyst:
    # the federated (supervised) decision outranks the anomaly flag.
    priority_rank = np.select(
        [is_fraud & is_anomaly, is_fraud, is_anomaly], [0, 1, 2], default=3,
    )

    return {
        "X": X,
        "model": federated,
        "probabilities": probabilities,
        "log_odds": log_odds,
        "threshold": threshold,
        "threshold_log_odds": threshold_log_odds,
        "is_fraud": is_fraud,
        "is_anomaly": is_anomaly,
        "anomaly_scores": anomaly_scores,
        "anomaly_detector": _detector_summary(detector),
        "priority_rank": priority_rank,
    }


EXPLAINED_FEATURES = 5


def _explain_row(scored, index, raw_values):
    """
    Linear explanation of row `index` of a `_score_features` result. For the
    logistic model, log-odds = intercept + sum_j coefficient_j * x_j, where x
    is the exact engineered + scaled input the model received (not the raw
    values). Each term is that feature's contribution to THIS transaction:
    positive raises its fraud log-odds, negative lowers it. `raw_values` holds
    the row's raw FEATURE_COLUMNS values, for display only.
    """
    model = scored["model"]
    model_input = scored["X"][index].astype(np.float64)
    coefficients = model.coef_.ravel().astype(np.float64)
    contributions = coefficients * model_input
    intercept = float(model.intercept_[0])

    top = np.argsort(-np.abs(contributions), kind="stable")[:EXPLAINED_FEATURES]
    return {
        "intercept": round(intercept, 6),
        "log_odds": round(intercept + float(contributions.sum()), 6),
        "feature_count": len(FEATURE_COLUMNS),
        "top_features": [
            {
                "feature": FEATURE_COLUMNS[j],
                "raw_value": round(float(raw_values[j]), 6),
                "model_input": round(float(model_input[j]), 6),
                "coefficient": round(float(coefficients[j]), 6),
                "contribution": round(float(contributions[j]), 6),
                "direction": "Toward fraud" if contributions[j] > 0 else "Toward legitimate",
            }
            for j in top
        ],
        # Everything outside the top features, so intercept + top features +
        # this sum adds up exactly to log_odds.
        "other_features_contribution": round(float(contributions.sum() - contributions[top].sum()), 6),
        "other_feature_count": len(FEATURE_COLUMNS) - len(top),
    }


def _read_upload(file):
    """Returns (DataFrame, None) or (None, error JSONResponse)."""
    if file.size is not None and file.size > MAX_UPLOAD_MB * 1024 * 1024:
        return None, _upload_error("File too large", f"File is larger than the {MAX_UPLOAD_MB} MB upload limit.", status=413)

    try:
        df = pd.read_csv(file.file)
    except pd.errors.EmptyDataError:
        return None, _upload_error("Empty file", "The uploaded file is empty.")
    except Exception as error:
        return None, _upload_error("Unreadable CSV", "The file could not be read as a CSV.", f"Unreadable CSV: {error}")

    if df.empty:
        return None, _upload_error("Empty file", "The uploaded file has no rows.")

    return df, None


# Column names that suggest an ordinary (raw) transaction export rather than
# the anonymised feature space the model accepts. Matched as whole words in
# the lower-cased column name (e.g. "merchant", "trans_category", "oldbalanceOrg").
RAW_FIELD_HINTS = (
    "merchant", "category", "city", "state", "zip", "street", "country", "balance", "type",
    "name", "gender", "job", "dob", "lat", "long", "card", "cc_num", "trans_date", "unix_time",
    "step", "amt", "isfraud",
)
MAX_ROWS_LISTED = 5
TEMPLATE_HINT = 'Use "Download template" on this page for the exact column order.'
SCHEMA_HINT = 'See "Input requirements" below the upload box.'


def _upload_error(title, summary, detail=None, status=422):
    """Validation error shown inside the upload card: a specific title, a
    one-line summary, and (optionally) the full detail behind a toggle."""
    return JSONResponse(
        status_code=status,
        content={"success": False, "error": detail or summary, "error_title": title, "error_summary": summary},
    )


def _column_list(columns, limit=3):
    shown = ", ".join(map(str, columns[:limit]))
    return shown + (f" and {len(columns) - limit} more" if len(columns) > limit else "")


def _row_numbers(mask):
    """1-based data-row numbers (row 1 = first row under the header) of the first rows flagged."""
    rows = [int(i) + 1 for i in np.flatnonzero(np.asarray(mask))[:MAX_ROWS_LISTED]]
    more = int(np.asarray(mask).sum()) - len(rows)
    return ", ".join(map(str, rows)) + (f" and {more} more" if more > 0 else "")


def _looks_like_raw_field(column):
    import re

    words = set(re.split(r"[^a-z]+", str(column).lower()))
    lowered = str(column).lower()
    return any(hint in words or (len(hint) > 4 and hint in lowered) for hint in RAW_FIELD_HINTS)


def _validate_upload(df, mode):
    """
    Returns None if the upload can be scored, else (title, summary, detail):
    a specific heading, one short line, and the full actionable message
    (what is wrong, where - columns / row numbers - and what to do about it).
    """
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raw_like = [c for c in df.columns if c not in FEATURE_COLUMNS and _looks_like_raw_field(c)]
        missing_text = ", ".join(missing[:8]) + (f" and {len(missing) - 8} more" if len(missing) > 8 else "")
        if raw_like:
            return (
                "Unsupported transaction format",
                f"The file contains raw transaction fields; the model only accepts {FEATURE_LABELS}.",
                f"This file looks like raw transaction data (columns such as {', '.join(map(str, raw_like[:5]))}). "
                f"Raw transaction fields are not supported: the model only accepts {FEATURE_LABELS}, "
                f"the input features of {DATASET_NAME}. "
                f"Missing required columns: {missing_text}. {SCHEMA_HINT}",
            )
        noun = "column" if len(missing) == 1 else "columns"
        return (
            f"Missing required {noun}",
            f"Missing: {_column_list(missing)}.",
            f"Missing required columns: {missing_text}. {TEMPLATE_HINT}",
        )

    features = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    bad = [c for c in FEATURE_COLUMNS if features[c].isna().any()]
    if bad:
        details = "; ".join(f"{c} (rows {_row_numbers(features[c].isna())})" for c in bad[:5])
        extra = f"; {len(bad) - 5} more columns" if len(bad) > 5 else ""
        return (
            "Invalid feature values",
            f"Blank or non-numeric values in {_column_list(bad)}.",
            f"Non-numeric or blank values in {details}{extra}. Every feature value must be a number; "
            "fix or remove these rows and upload again. Row 1 is the first row under the header.",
        )

    if mode == "evaluation":
        if TARGET_COLUMN not in df.columns:
            return (
                f"Missing {TARGET_COLUMN} column",
                f"Evaluation Mode needs a {TARGET_COLUMN} column (0 = legitimate, 1 = fraud).",
                f"Evaluation Mode needs a {TARGET_COLUMN} column (0 = legitimate, 1 = fraud). Add it, or switch to "
                f"Prediction Mode to score unlabelled transactions. {TEMPLATE_HINT}",
            )
        labels = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
        invalid = ~labels.isin([0, 1])
        if invalid.any():
            return (
                f"Invalid {TARGET_COLUMN} values",
                f"{TARGET_COLUMN} must be 0 (legitimate) or 1 (fraud) in every row.",
                f"The {TARGET_COLUMN} column must be 0 (legitimate) or 1 (fraud) in every row; "
                f"invalid or blank in rows {_row_numbers(invalid)}. Row 1 is the first row under the header.",
            )
    return None


@router.get("/predict/template")
def predict_template(mode: str = Query("prediction", pattern="^(prediction|evaluation)$")):
    """
    Header-only CSV in the column order the model expects: optional
    transaction_id, then the model features, then Class in Evaluation Mode.
    """
    columns = [ID_COLUMN, *FEATURE_COLUMNS] + ([TARGET_COLUMN] if mode == "evaluation" else [])
    return Response(
        content=",".join(columns) + "\n",
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="blank_template_{mode}.csv"'},
    )


def _transaction_ids(df):
    """Uses the optional transaction_id column for display; blanks fall back to a generated ID."""
    generated = [f"TXN-{index + 1:06d}" for index in range(len(df))]
    if ID_COLUMN not in df.columns:
        return generated
    return [
        generated[index] if pd.isna(value) or str(value).strip() == "" else str(value).strip()
        for index, value in enumerate(df[ID_COLUMN])
    ]


def _label(is_fraud):
    return "Fraudulent" if is_fraud else "Legitimate"


def _outcome(actual, predicted):
    """Confusion-matrix outcome; fraud is the positive class."""
    if actual:
        return "True Positive" if predicted else "False Negative"
    return "False Positive" if predicted else "True Negative"


@router.post("/predict/batch")
async def predict_batch(
    file: UploadFile = File(...),
    format: str = Query("json", pattern="^(json|csv)$"),
    mode: str = Query("prediction", pattern="^(prediction|evaluation)$"),
    bank: BankQuery = BANK_NAMES[0],
):
    """
    Accepted columns: FEATURE_COLUMNS (required), plus optional
    transaction_id (display/tracking only) and Class (labels).
    Only FEATURE_COLUMNS ever reach the models; any other column is ignored.

    mode=prediction: Class is ignored entirely, as in live use where the
                     outcome is not yet known - no labels are returned.
    mode=evaluation: Class is required and compared with the predictions.
    bank: the institution scoring the file; the local Isolation Forest uses
          that bank's own model.
    format=csv returns every scored row as a downloadable CSV.
    """
    missing_models = _models_missing_response()
    if missing_models:
        return missing_models

    df, error_response = _read_upload(file)
    if error_response:
        return error_response

    problem = _validate_upload(df, mode)
    if problem:
        return _upload_error(*problem)

    features = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    actual = pd.to_numeric(df[TARGET_COLUMN]).astype(int).values if mode == "evaluation" else None

    try:
        scored = _score_features(features, bank)
    except Exception as error:
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": f"Scoring failed: {error}"},
        )

    probabilities = scored["probabilities"]
    threshold = scored["threshold"]
    is_fraud = scored["is_fraud"]
    is_anomaly = scored["is_anomaly"]
    anomaly_scores = scored["anomaly_scores"]
    priority_rank = scored["priority_rank"]
    ids = _transaction_ids(df)

    if format == "csv":
        output = pd.DataFrame({
            "transaction_id": ids,
            "actual_class": [_label(a) for a in actual] if actual is not None else "",
            "predicted_class": [_label(f) for f in is_fraud],
            "fraud_probability": np.round(probabilities, 6),
            "decision_threshold": threshold,
            "anomaly_score": np.round(anomaly_scores, 6),
            "anomaly_flag": is_anomaly,
            "anomaly_model": f"{scored['anomaly_detector']['name']} · scored as {_bank_label(bank)}",
            "review_priority": [REVIEW_PRIORITIES[r] for r in priority_rank],
            "prediction_correct": (actual == is_fraud) if actual is not None else "",
            "outcome": [_outcome(a, f) for a, f in zip(actual, is_fraud)] if actual is not None else "",
        })
        # Prediction Mode has no known outcomes, so it has no label columns.
        if actual is None:
            output = output.drop(columns=["actual_class", "prediction_correct", "outcome"])
        return Response(
            # utf-8-sig adds a BOM so Excel reads "·" correctly.
            content=output.to_csv(index=False, float_format="%.6f").encode("utf-8-sig"),
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="prediction_results.csv"'},
        )

    # Every row is scored, but a large upload (e.g. the full 284k-row
    # dataset) would produce a ~40 MB response the browser cannot render.
    # Return the summary over all rows plus only the highest-priority rows.
    if len(df) > MAX_RETURNED_ROWS:
        order = np.lexsort((-scored["log_odds"], priority_rank))[:MAX_RETURNED_ROWS]
    else:
        order = np.arange(len(df))

    # Raw inputs and the linear explanation of each returned row, for the
    # investigation drawer; computed from the same scoring pass.
    raw = features.to_numpy(dtype=np.float64)
    results = []
    for index in order:
        row = {
            "transaction_id": ids[index],
            "predicted_class": _label(is_fraud[index]),
            "fraud_probability": round(float(probabilities[index]), 6),
            "log_odds": round(float(scored["log_odds"][index]), 6),
            "anomaly_score": round(float(anomaly_scores[index]), 6),
            "anomaly_flag": bool(is_anomaly[index]),
            "review_priority": REVIEW_PRIORITIES[priority_rank[index]],
            "features": {name: round(float(value), 6) for name, value in zip(FEATURE_COLUMNS, raw[index])},
            "explanation": _explain_row(scored, index, raw[index]),
        }
        if actual is not None:
            row["actual_class"] = _label(actual[index])
            row["prediction_correct"] = bool(actual[index] == is_fraud[index])
            row["outcome"] = _outcome(actual[index], is_fraud[index])
        results.append(row)

    evaluation = None
    if actual is not None:
        evaluation = {
            "correct": int((actual == is_fraud).sum()),
            "actual_fraud": int(actual.sum()),
            "fraud_caught": int((is_fraud & (actual == 1)).sum()),
            "false_alarms": int((is_fraud & (actual == 0)).sum()),
        }

    return {
        "success": True,
        "mode": mode,
        "model_version": f"Federated SGD {_selected_model_version()}",
        "scored_as": bank,
        "anomaly_detector": scored["anomaly_detector"],
        "threshold": threshold,
        "threshold_log_odds": _json_number(scored["threshold_log_odds"]),
        "rows_scored": len(df),
        "fraud_count": int(is_fraud.sum()),
        "anomaly_count": int(is_anomaly.sum()),
        "fraud_and_anomaly_count": int((is_fraud & is_anomaly).sum()),
        "rows_returned": len(results),
        "truncated": len(df) > MAX_RETURNED_ROWS,
        "evaluation": evaluation,
        "results": results,
    }


@lru_cache(maxsize=1)
def _common_test_set():
    return pd.read_csv(COMMON_TEST_PATH)


@router.get("/predict/test-transaction")
def predict_test_transaction(
    kind: str = Query("random", pattern="^(random|fraud|legitimate)$"),
    bank: BankQuery = BANK_NAMES[0],
):
    """
    Test-set demonstration: picks one real row from the held-out common
    test set, scores it, and explains the federated model's decision.

    Explanation: for logistic regression, log-odds = intercept + sum of
    coefficient_j * x_j, where x is the exact engineered + scaled input
    the model receives (not the raw values). Each term is that feature's
    contribution; positive pushes toward fraud, negative toward legitimate.
    """
    missing_models = _models_missing_response()
    if missing_models:
        return missing_models
    if not os.path.exists(COMMON_TEST_PATH):
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Common test set not found. Run src/preprocessing/make_splits.py first."},
        )

    test = _common_test_set()
    if kind == "fraud":
        pool = test.index[test[TARGET_COLUMN] == 1]
    elif kind == "legitimate":
        pool = test.index[test[TARGET_COLUMN] == 0]
    else:
        pool = test.index

    index = int(np.random.default_rng().choice(pool))
    row = test.loc[[index]]

    try:
        scored = _score_features(row[FEATURE_COLUMNS], bank)
    except Exception as error:
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": f"Scoring failed: {error}"},
        )

    explanation = _explain_row(scored, 0, row[FEATURE_COLUMNS].to_numpy(dtype=np.float64)[0])

    actual = int(row.iloc[0][TARGET_COLUMN])
    is_fraud = bool(scored["is_fraud"][0])

    return {
        "success": True,
        "mode": "test_set_demonstration",
        "transaction_id": f"TEST-{index + 1:06d}",
        # Shown only when the configured dataset has time / amount columns.
        "amount": float(row.iloc[0][FEATURE_ROLES["amount"]]) if "amount" in FEATURE_ROLES else None,
        "elapsed_seconds": float(row.iloc[0][FEATURE_ROLES["time"]]) if "time" in FEATURE_ROLES else None,
        "actual_class": _label(actual),
        "predicted_class": _label(is_fraud),
        "prediction_correct": actual == int(is_fraud),
        "outcome": _outcome(actual, is_fraud),
        "fraud_probability": round(float(scored["probabilities"][0]), 6),
        "threshold": scored["threshold"],
        "threshold_log_odds": _json_number(scored["threshold_log_odds"]),
        "anomaly_flag": bool(scored["is_anomaly"][0]),
        "anomaly_score": round(float(scored["anomaly_scores"][0]), 6),
        "scored_as": bank,
        "anomaly_detector": scored["anomaly_detector"],
        "review_priority": REVIEW_PRIORITIES[scored["priority_rank"][0]],
        "model_version": f"Federated SGD {_selected_model_version()}",
        "explanation": explanation,
    }
