"""
FastAPI layer (steps 23-25) exposing the trained models and FL
history behind a small, consistent API, so a future frontend (React
or otherwise) talks to the backend through structured HTTP responses
instead of reading pickles/CSVs directly (NFR-10).

Run with:
    venv/Scripts/python.exe -m uvicorn src.api.main:app --reload
"""

import os
import sys

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_NAMES,
    MODELS_DIR,
    RESULTS_DIR,
    SHARED_SCALER_PATH,
    FEATURE_COLUMNS,
)
from src.preprocessing.preprocessing import load_scaler, engineer_features
from src.api.schemas import TransactionInput

app = FastAPI(title="Credit Card Fraud Detection API")

from src.api.phase1_routes import BankQuery, model_feature_mismatches, router as phase1_router  # noqa: E402

# Fail fast: a model fitted on a different feature list than config/config.py
# would score silently wrong inputs.
_mismatches = model_feature_mismatches()
if _mismatches:
    raise RuntimeError("Model files do not match the configured features (DATASET in config/config.py): "
                       + "; ".join(_mismatches))

app.include_router(phase1_router)

from src.api.scenario_routes import router as scenario_router  # noqa: E402

app.include_router(scenario_router)

from src.api.monitoring_routes import router as monitoring_router  # noqa: E402

app.include_router(monitoring_router)

from src.api.evaluation_routes import router as evaluation_router  # noqa: E402

app.include_router(evaluation_router)

FEDERATED_MODEL_PATH = os.path.join(MODELS_DIR, "federated_global_sgd.pkl")
ISOLATION_FOREST_PATH = os.path.join(MODELS_DIR, "isolation_forest.pkl")
FEDERATED_FINAL_RESULTS_PATH = os.path.join(
    RESULTS_DIR, "federated_final_results.csv"
)


# ============================================================
# Error handling (step 25) - every error comes back as
# {"success": false, "error": "..."} instead of a raw traceback.
# ============================================================

@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    missing_or_invalid = [
        f"{'.'.join(str(p) for p in err['loc'] if p != 'body')}: {err['msg']}"
        for err in exc.errors()
    ]

    return JSONResponse(
        status_code=422,
        content={
            "success": False,
            "error": "Invalid request: " + "; ".join(missing_or_invalid),
        },
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": "Internal error: " + str(exc)},
    )


def _load_model_safely(path, label):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{label} model file not found at {path}")

    from src.api.phase1_routes import _load_artifact

    try:
        return _load_artifact(path)
    except Exception as error:
        raise RuntimeError(
            f"{label} model file at {path} is corrupted or unreadable: {error}"
        )


def _get_federated_threshold():
    """(log-odds threshold used for the decision, probability for display)."""
    from src.api.phase1_routes import _decision_threshold

    return _decision_threshold()


# ============================================================
# Endpoints
# ============================================================

@app.get("/health")
def health():
    from src.api.phase1_routes import active_anomaly_detector

    # One detector per bank when the local Isolation Forest is deployed.
    detectors = [active_anomaly_detector(bank) for bank in BANK_NAMES]
    detector = detectors[0]
    checks = {
        "federated_model": os.path.exists(FEDERATED_MODEL_PATH),
        "isolation_forest_model": os.path.exists(ISOLATION_FOREST_PATH),
        "anomaly_detector_model": all(os.path.exists(d["model"]) for d in detectors),
        "shared_scaler": os.path.exists(SHARED_SCALER_PATH),
    }

    all_ok = all(checks.values())

    return {
        "success": True,
        "status": "ok" if all_ok else "degraded",
        "components": checks,
        "anomaly_detector": detector["name"],
    }


@app.get("/model/metrics")
def model_metrics():
    try:
        federated = pd.read_csv(FEDERATED_FINAL_RESULTS_PATH).iloc[0].to_dict()
    except FileNotFoundError:
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "error": "Federated results not found - run evaluate_federated_final.py first.",
            },
        )

    objective_path = os.path.join(RESULTS_DIR, "objective_validation.csv")
    objective = None
    if os.path.exists(objective_path):
        objective = pd.read_csv(objective_path).iloc[0].to_dict()

    return {
        "success": True,
        "federated": federated,
        "objective_validation": objective,
    }


@app.get("/federated/history")
def federated_history():
    history_path = os.path.join(RESULTS_DIR, "federated_results.csv")

    if not os.path.exists(history_path):
        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "error": "No federated training history found yet.",
            },
        )

    history = pd.read_csv(history_path)
    return {"success": True, "rounds": history.to_dict(orient="records")}


@app.post("/predict")
def predict(transaction: TransactionInput):
    model = _load_model_safely(FEDERATED_MODEL_PATH, "Federated")
    scaler = _load_model_safely(SHARED_SCALER_PATH, "Shared scaler")

    row = pd.DataFrame([transaction.dict()])[FEATURE_COLUMNS]
    engineered = engineer_features(row)
    X = scaler.transform(engineered[FEATURE_COLUMNS]).astype("float32")

    fraud_probability = float(model.predict_proba(X)[:, 1][0])
    threshold_log_odds, threshold = _get_federated_threshold()
    prediction = int(float(model.decision_function(X)[0]) >= threshold_log_odds)

    return {
        "success": True,
        "prediction": prediction,
        "fraud_probability": round(fraud_probability, 6),
        "threshold_used": threshold,
        "model_version": "federated_global_sgd",
    }


@app.post("/anomaly")
def anomaly(transaction: TransactionInput, bank: BankQuery = BANK_NAMES[0]):
    from src.api.phase1_routes import _detector_summary, active_anomaly_detector

    detector = active_anomaly_detector(bank)
    row = pd.DataFrame([transaction.dict()])[FEATURE_COLUMNS]

    if detector["kind"] == "federated_ae":
        model = _load_model_safely(detector["model"], "Federated autoencoder")
        anomaly_score = float(model.score(row)[0])
        is_anomaly = anomaly_score > model.threshold
    else:
        model = _load_model_safely(detector["model"], detector["name"])
        is_anomaly = model.predict(row)[0] == -1
        anomaly_score = float(-model.decision_function(row)[0])

    return {
        "success": True,
        "is_anomaly": bool(is_anomaly),
        "anomaly_score": round(anomaly_score, 6),
        "model_version": {"federated_ae": "federated_autoencoder", "local_if": "local_isolation_forest"}.get(
            detector["kind"], "isolation_forest"),
        "scored_as": bank,
        "detector": _detector_summary(detector),
    }
