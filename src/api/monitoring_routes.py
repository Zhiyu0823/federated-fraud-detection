"""
Operational add-ons that READ the active models and stored results; nothing
here trains, selects or writes anything.

/predict/threshold-impact
    What-if view of the fraud decision threshold on the common held-out test
    set, from the stored official test scores (results/test_scores/
    federated.npz, the active model's log-odds). The official threshold stays
    the validation-selected one; the test set only illustrates trade-offs
    after evaluation and is never used to choose a threshold.

/monitoring/drift
    Prototype drift monitoring (offline simulation): one institution's
    held-out evaluation batch from an existing scenario partition (seed 42)
    against the active model's training reference (official IID partition,
    seed 42), compared with the Population Stability Index on the transaction
    amount, the federated fraud score and the institution's anomaly score.
    Labels are never used. Not part of the official model comparison.
"""

import os
from functools import lru_cache
from typing import Annotated

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from config.config import (
    BANK_NAMES,
    BANK_TRAIN_PATHS,
    COMMON_TEST_PATH,
    FEATURE_COLUMNS,
    FEATURE_ROLES,
    RESULTS_DIR,
    TARGET_COLUMN,
)
from src.api.phase1_routes import (
    FEDERATED_MODEL_PATH,
    ID_COLUMN,
    SHARED_SCALER_PATH,
    BankQuery,
    _bank_label,
    _decision_threshold,
    _detector_summary,
    _load_artifact,
    active_anomaly_detector,
)
from src.experiments.heldout_partitions import heldout_dir
from src.preprocessing.preprocessing import transform

router = APIRouter()

# ------------------------------------------------------------
# Threshold impact simulator
# ------------------------------------------------------------

TEST_SCORES_PATH = os.path.join(RESULTS_DIR, "test_scores", "federated.npz")
# Simulated thresholds on the probability scale, in steps of 0.001.
GRID = np.round(np.arange(10, 991) / 1000, 3)


@lru_cache(maxsize=2)
def _stored_test_scores(modified):
    """(log-odds, labels) of the common test set; `modified` keys the cache to the file version."""
    stored = np.load(TEST_SCORES_PATH, allow_pickle=False)
    # Historical field name: "prob" holds the active model's log-odds
    # (decision_function), not probabilities. Kept for artifact compatibility.
    scores = stored["prob"].astype(np.float64)
    labels = pd.read_csv(COMMON_TEST_PATH, usecols=[TARGET_COLUMN])[TARGET_COLUMN].to_numpy(dtype=int)
    if len(scores) != len(labels):
        raise ValueError(f"{TEST_SCORES_PATH} has {len(scores)} scores, the test set {len(labels)} rows")
    return scores, labels


def _counts_at(sorted_fraud, sorted_legit, log_odds_thresholds):
    """Confusion counts for a fraud decision of log-odds >= threshold (the API's rule)."""
    t = np.atleast_1d(log_odds_thresholds)
    tp = len(sorted_fraud) - np.searchsorted(sorted_fraud, t, side="left")
    fp = len(sorted_legit) - np.searchsorted(sorted_legit, t, side="left")
    return tp, fp, len(sorted_fraud) - tp, len(sorted_legit) - fp


@router.get("/predict/threshold-impact")
def threshold_impact():
    if not os.path.exists(TEST_SCORES_PATH) or not os.path.exists(COMMON_TEST_PATH):
        return JSONResponse(status_code=503, content={"success": False, "error": "Stored test scores not found."})

    scores, labels = _stored_test_scores(os.path.getmtime(TEST_SCORES_PATH))
    sorted_fraud = np.sort(scores[labels == 1])
    sorted_legit = np.sort(scores[labels == 0])

    official_log_odds, official_probability = _decision_threshold()
    tp, fp, fn, tn = (int(v[0]) for v in _counts_at(sorted_fraud, sorted_legit, official_log_odds))

    # Probability p is applied as log-odds >= logit(p): the same decision, but
    # exact where predicted probabilities saturate at 1.0.
    grid_tp, grid_fp, grid_fn, grid_tn = _counts_at(sorted_fraud, sorted_legit, np.log(GRID / (1 - GRID)))
    return {
        "success": True,
        "scope": "Common held-out test set",
        "transactions": int(len(labels)),
        "frauds": int(labels.sum()),
        "official": {
            "probability": official_probability, "log_odds": official_log_odds,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        },
        "grid": {
            "probability": GRID.tolist(),
            "tp": grid_tp.tolist(), "fp": grid_fp.tolist(), "fn": grid_fn.tolist(), "tn": grid_tn.tolist(),
        },
        "note": ("Simulation only: the official threshold is the validation-selected one. "
                 "Test labels illustrate trade-offs after evaluation and never select a threshold."),
    }


# ------------------------------------------------------------
# Prototype drift monitoring
# ------------------------------------------------------------

DRIFT_SEED = 42
DRIFT_SCENARIOS = {
    "iid": ("iid", "IID held-out test"),
    "quantity": ("non_iid_quantity", "Quantity skew"),
    "label": ("non_iid_label", "Label skew"),
    "feature": ("non_iid_feature", "Feature skew"),
    "combined": ("non_iid_combined", "Combined skew"),
}
ScenarioQuery = Annotated[str, Query(pattern=f"^({'|'.join(DRIFT_SCENARIOS)})$")]

PSI_BINS = 10
PSI_FLOOR = 1e-4  # empty-bin proportion, so the log stays finite
PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def psi(reference, comparison, bins=PSI_BINS):
    """
    Population Stability Index with bins at the reference deciles (duplicate
    edges merged, outer bins open-ended):
    PSI = sum over bins of (c - r) * ln(c / r), with r, c the reference and
    comparison proportions.
    """
    reference = np.asarray(reference, dtype=np.float64)
    comparison = np.asarray(comparison, dtype=np.float64)
    inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.concatenate(([-np.inf], inner, [np.inf]))
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(comparison, edges)[0] / len(comparison)
    r, c = np.maximum(r, PSI_FLOOR), np.maximum(c, PSI_FLOOR)
    return float(np.sum((c - r) * np.log(c / r)))


def psi_status(value):
    if value < PSI_MODERATE:
        return "Stable"
    return "Moderate shift" if value < PSI_SIGNIFICANT else "Significant shift"


def _fraud_log_odds(features):
    X, _ = transform(features.assign(**{TARGET_COLUMN: 0}), _load_artifact(SHARED_SCALER_PATH))
    return _load_artifact(FEDERATED_MODEL_PATH).decision_function(X)


def _anomaly_scores(features, detector):
    if detector["kind"] == "federated_ae":
        return _load_artifact(detector["model"]).score(features)
    return -_load_artifact(detector["model"]).decision_function(features)


@lru_cache(maxsize=1)
def _reference_features():
    """The active federated model's training data: every bank's official IID partition (seed 42)."""
    return pd.concat([pd.read_csv(BANK_TRAIN_PATHS[b])[FEATURE_COLUMNS] for b in BANK_NAMES], ignore_index=True)


@lru_cache(maxsize=1)
def _reference_fraud_scores():
    return _fraud_log_odds(_reference_features())


@lru_cache(maxsize=4)
def _reference_anomaly_scores(bank):
    """The bank's local detector on its own training data (pooled data for a central detector)."""
    detector = active_anomaly_detector(bank)
    features = (pd.read_csv(BANK_TRAIN_PATHS[bank])[FEATURE_COLUMNS] if detector["kind"] == "local_if"
                else _reference_features())
    return _anomaly_scores(features, detector), detector["kind"]


def _schema_health(df):
    present = [c for c in FEATURE_COLUMNS if c in df.columns]
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    numeric = df[present].apply(pd.to_numeric, errors="coerce")
    non_numeric = [c for c in present if (numeric[c].isna() & df[c].notna()).any()]
    missing_values = int(df[present].isna().sum().sum())
    extra = [c for c in df.columns if c not in FEATURE_COLUMNS and c not in (TARGET_COLUMN, ID_COLUMN)]
    valid = not missing and not non_numeric and missing_values == 0 and not extra
    return {
        "status": "Valid" if valid else "Attention required",
        "required_present": f"{len(present)}/{len(FEATURE_COLUMNS)}",
        "numeric_types_valid": not non_numeric,
        "non_numeric_columns": non_numeric,
        "missing_columns": missing,
        "missing_values": missing_values,
        "unexpected_fields": extra,
    }


@lru_cache(maxsize=16)
def _drift(bank, scenario):
    mode, label = DRIFT_SCENARIOS[scenario]
    path = os.path.join(heldout_dir(DRIFT_SEED, mode), f"{bank}_test.csv")
    batch = pd.read_csv(path)
    schema = _schema_health(batch)
    # Labels never reach the drift metrics: only the model features are used.
    features = batch[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    detector = active_anomaly_detector(bank)
    reference_anomaly, kind = _reference_anomaly_scores(bank)
    amount = FEATURE_ROLES.get("amount")

    def indicator(key, title, reference, comparison, reference_text):
        value = psi(reference, comparison)
        return {"key": key, "label": title, "psi": round(value, 4), "status": psi_status(value),
                "reference": reference_text}

    reference_pooled = "All institutions' training data · IID baseline · seed 42"
    indicators = []
    if amount:
        indicators.append(indicator("amount", "Transaction amount", _reference_features()[amount], features[amount],
                                    reference_pooled))
    indicators.append(indicator("fraud_score", "Fraud-score distribution", _reference_fraud_scores(),
                                _fraud_log_odds(features), f"{reference_pooled} · federated log-odds"))
    indicators.append(indicator(
        "anomaly_score", "Anomaly-score distribution", reference_anomaly, _anomaly_scores(features, detector),
        f"{_bank_label(bank)}'s training data · IID baseline · seed 42" if kind == "local_if" else reference_pooled,
    ))
    return {
        "comparison": {"scenario": scenario, "label": label, "institution": bank, "seed": DRIFT_SEED, "rows": int(len(batch)),
                       "description": f"{label} · {_bank_label(bank)} held-out evaluation batch (seed {DRIFT_SEED})"},
        "indicators": indicators,
        "schema": schema,
        "anomaly_detector": _detector_summary(detector),
    }


@router.get("/monitoring/drift")
def data_drift(bank: BankQuery = BANK_NAMES[0], scenario: ScenarioQuery = "iid"):
    mode, _ = DRIFT_SCENARIOS[scenario]
    if not os.path.exists(os.path.join(heldout_dir(DRIFT_SEED, mode), f"{bank}_test.csv")):
        return JSONResponse(status_code=503, content={"success": False, "error": "Evaluation partition not found."})
    return {
        "success": True,
        "label": "Prototype drift monitoring",
        "method": "Offline drift simulation using existing evaluation partitions.",
        "reference": "IID baseline · seed 42",
        "metric": "Population Stability Index",
        "bins": PSI_BINS,
        "thresholds": {"moderate": PSI_MODERATE, "significant": PSI_SIGNIFICANT},
        "scenarios": [{"key": k, "label": v[1]} for k, v in DRIFT_SCENARIOS.items()],
        **_drift(bank, scenario),
    }
