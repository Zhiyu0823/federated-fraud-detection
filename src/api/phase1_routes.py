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

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    CLEANED_DATA_PATH,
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

APP_VERSION = "1.0.0-phase1"
DATASET_NAME = "Dataset 1 - PCA-based credit card fraud dataset"
FEDERATED_MODEL_PATH = os.path.join(MODELS_DIR, "federated_global_sgd.pkl")
ISOLATION_FOREST_PATH = os.path.join(MODELS_DIR, "isolation_forest.pkl")
ISOLATION_FOREST_PREDICTIONS = os.path.join(RESULTS_DIR, "isolation_forest_predictions.csv")
COMPARISON_PATH = os.path.join(RESULTS_DIR, "final_model_comparison_v2.csv")
TLS_EVIDENCE_PATH = os.path.join(LOGS_DIR, "tls_security_evidence.txt")
MAX_RETURNED_ROWS = 1000
MAX_UPLOAD_MB = 200
REVIEW_PRIORITIES = ["Critical", "High", "Medium", "Normal"]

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

    return {
        "dataset": DATASET_NAME,
        "raw_rows": int(len(raw)),
        "cleaned_rows": int(len(cleaned)),
        "feature_count": len(FEATURE_COLUMNS),
        "fraud_count": fraud,
        "legitimate_count": legit,
        "fraud_percentage": round(fraud / len(cleaned) * 100, 4),
        "missing_values": int(raw.isnull().sum().sum()),
        "duplicate_rows": int(raw.duplicated().sum()),
    }


@router.get("/dataset/summary")
def dataset_summary():
    return {"success": True, **_raw_dataset_summary()}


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
            content={"success": False, "error": "Objective validation has not been run yet."},
        )

    record = _nan_to_none(df.to_dict(orient="records"))[0]

    design_checks = [
        {"check": "Same test dataset", "source": "common_test.csv used by all models", "status": "design"},
        {"check": "Same preprocessing", "source": f"shared scaler, preprocessing {PREPROCESSING_VERSION}", "status": "design"},
        {"check": "Same evaluation function", "source": "src/utils/evaluation.py", "status": "design"},
        {"check": "Same controlled classifier", "source": "SGDClassifier for local, centralized, federated", "status": "design"},
        {"check": "Fixed random seed", "source": f"RANDOM_STATE = {RANDOM_STATE}", "status": "design"},
        {"check": "Threshold chosen on validation data only", "source": "select_best_threshold(validation.csv)", "status": "design"},
    ]

    return {
        "success": True,
        "design_checks": design_checks,
        "objectives": record,
        "note": "Design checks describe how the pipeline is built; they are not computed at runtime.",
    }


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
        row["result"] = "PASS" if str(row["raw_records_shared"]).lower() == "false" else "FAIL"

    return {"success": True, "events": rows}


@router.get("/audit-log")
def audit_log(limit: int = 200):
    log = _read_csv_or_none(AUDIT_LOG_PATH)
    if log is None:
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Audit log not found."},
        )

    log = log.tail(limit).iloc[::-1]
    return {"success": True, "events": _nan_to_none(log.to_dict(orient="records"))}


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
            "status": "Final" if record["version"] == selected else "Candidate",
        })

    return {"success": True, "selected_version": selected, "versions": versions}


@router.get("/anomaly/scores")
def anomaly_scores():
    df = _read_csv_or_none(ISOLATION_FOREST_PREDICTIONS)
    if df is None:
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Anomaly predictions not found."},
        )

    return {
        "success": True,
        "transactions": int(len(df)),
        "scores": [round(float(s), 6) for s in df["Anomaly Score"]],
        "actual_fraud": [int(c) for c in df["Actual Class"]],
        "default_anomaly_count": int(df["Anomaly Prediction"].sum()),
        "note": "Anomaly does not necessarily mean confirmed fraud.",
    }


@router.get("/explain/linear")
def explain_linear():
    if not os.path.exists(FEDERATED_MODEL_PATH):
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Federated model not found."},
        )

    model = joblib.load(FEDERATED_MODEL_PATH)
    coefficients = model.coef_.ravel()

    features = [
        {
            "feature": name,
            "coefficient": round(float(value), 6),
            "direction": "increases fraud risk" if value > 0 else "decreases fraud risk",
        }
        for name, value in zip(FEATURE_COLUMNS, coefficients)
    ]
    features.sort(key=lambda row: abs(row["coefficient"]), reverse=True)

    return {
        "success": True,
        "model": "Federated SGD Logistic Regression",
        "features": features,
        "caveat": (
            "V1-V28 are anonymised PCA-transformed features with limited business "
            "interpretability. Coefficients are on standardised features."
        ),
    }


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

    return {
        "success": True,
        "tls_enabled": bool(USE_TLS),
        "certificates": certificates,
        "unauthorised_connection_test": (
            "Recorded: insecure connection rejected (see tls_security_evidence.txt)"
            if evidence and "REJECTED" in evidence
            else "No recorded test result"
        ),
        "client_authentication": "Not implemented",
        "future_privacy_enhancements": {
            "secure_aggregation": "Not implemented",
            "differential_privacy": "Not implemented",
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


@router.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    if not os.path.exists(FEDERATED_MODEL_PATH) or not os.path.exists(ISOLATION_FOREST_PATH):
        return JSONResponse(
            status_code=503,
            content={"success": False, "error": "Model files are missing."},
        )

    if file.size is not None and file.size > MAX_UPLOAD_MB * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content={"success": False, "error": f"File is larger than the {MAX_UPLOAD_MB} MB upload limit."},
        )

    try:
        df = pd.read_csv(file.file)
    except pd.errors.EmptyDataError:
        return JSONResponse(status_code=422, content={"success": False, "error": "The uploaded file is empty."})
    except Exception as error:
        return JSONResponse(status_code=422, content={"success": False, "error": f"Unreadable CSV: {error}"})

    if df.empty:
        return JSONResponse(status_code=422, content={"success": False, "error": "The uploaded file has no rows."})

    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        return JSONResponse(
            status_code=422,
            content={"success": False, "error": f"Missing required columns: {missing}"},
        )

    features = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    bad_columns = [c for c in FEATURE_COLUMNS if features[c].isna().any()]
    if bad_columns:
        return JSONResponse(
            status_code=422,
            content={"success": False, "error": f"Non-numeric or missing values in: {bad_columns}"},
        )

    try:
        scaler = load_scaler(SHARED_SCALER_PATH)
        X, _ = transform(features.assign(**{TARGET_COLUMN: 0}), scaler)

        federated = joblib.load(FEDERATED_MODEL_PATH)
        probabilities = federated.predict_proba(X)[:, 1]

        threshold = 0.5
        if os.path.exists(os.path.join(RESULTS_DIR, "federated_final_results.csv")):
            threshold = float(pd.read_csv(os.path.join(RESULTS_DIR, "federated_final_results.csv")).iloc[0]["Threshold"])

        isolation = joblib.load(ISOLATION_FOREST_PATH)
        raw_predictions = isolation.predict(features)
        anomaly_scores = -isolation.decision_function(features)
    except Exception as error:
        return JSONResponse(
            status_code=500,
            content={"success": False, "error": f"Scoring failed: {error}"},
        )

    is_fraud = probabilities >= threshold
    is_anomaly = raw_predictions == -1

    # Review priority combines the two independent signals for an analyst:
    # the federated (supervised) decision outranks the anomaly flag.
    priority_rank = np.select(
        [is_fraud & is_anomaly, is_fraud, is_anomaly], [0, 1, 2], default=3,
    )

    # Evaluation mode: only when the upload carries a valid 0/1 label
    # column (e.g. held-out test data). Real prediction inputs have no label.
    actual = None
    if TARGET_COLUMN in df.columns:
        labels = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
        if labels.isin([0, 1]).all():
            actual = labels.astype(int).values

    # Every row is scored, but a large upload (e.g. the full 284k-row
    # dataset) would produce a ~40 MB response the browser cannot render.
    # Return the summary over all rows plus only the highest-priority rows.
    if len(df) > MAX_RETURNED_ROWS:
        order = np.lexsort((-probabilities, priority_rank))[:MAX_RETURNED_ROWS]
    else:
        order = np.arange(len(df))

    results = []
    for index in order:
        row = {
            "transaction_id": f"TXN-{index + 1:06d}",
            "predicted_class": "Fraudulent" if is_fraud[index] else "Legitimate",
            "fraud_probability": round(float(probabilities[index]), 6),
            "anomaly_score": round(float(anomaly_scores[index]), 6),
            "anomaly_flag": bool(is_anomaly[index]),
            "review_priority": REVIEW_PRIORITIES[priority_rank[index]],
        }
        if actual is not None:
            row["actual_class"] = "Fraudulent" if actual[index] else "Legitimate"
            row["prediction_correct"] = bool(actual[index] == is_fraud[index])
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
        "model_version": f"Federated SGD {_selected_model_version()}",
        "anomaly_detector": "Isolation Forest",
        "threshold": threshold,
        "rows_scored": len(df),
        "fraud_count": int(is_fraud.sum()),
        "anomaly_count": int(is_anomaly.sum()),
        "fraud_and_anomaly_count": int((is_fraud & is_anomaly).sum()),
        "rows_returned": len(results),
        "truncated": len(df) > MAX_RETURNED_ROWS,
        "evaluation": evaluation,
        "results": results,
    }


def _selected_model_version():
    try:
        with open(VERSION_INDEX_PATH) as f:
            return json.load(f).get("selected_best_version") or "(unversioned)"
    except (OSError, ValueError):
        return "(unversioned)"
