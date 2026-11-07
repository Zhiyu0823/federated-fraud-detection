"""
Isolation Forest anomaly detector on the shared Dataset 1 pipeline.

The saved model is a single pipeline that applies the same feature
engineering and shared scaler used by every other model, so the API
can pass raw transaction features straight to it. It is trained on the
training portion only and evaluated on the common test set.
"""

import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    TRAIN_PATH,
    COMMON_TEST_PATH,
    ISOLATION_FOREST_PARAMS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    RESULTS_DIR,
    MODELS_DIR,
    SHARED_SCALER_PATH,
)
from src.preprocessing.preprocessing import engineer_features, load_scaler

ISOLATION_FOREST_MODEL_PATH = os.path.join(MODELS_DIR, "isolation_forest.pkl")
RESULTS_PATH = os.path.join(RESULTS_DIR, "isolation_forest_results.csv")
PREDICTIONS_PATH = os.path.join(RESULTS_DIR, "isolation_forest_predictions.csv")


class SharedPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, scaler):
        self.scaler = scaler

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        engineered = engineer_features(pd.DataFrame(X)[FEATURE_COLUMNS])
        return self.scaler.transform(engineered[FEATURE_COLUMNS])


def build_pipeline(scaler, random_state=None):
    """`random_state` overrides the config seed (the per-bank models of every seed)."""
    params = dict(ISOLATION_FOREST_PARAMS)
    if random_state is not None:
        params["random_state"] = random_state
    return Pipeline(steps=[
        ("preprocess", SharedPreprocessor(scaler)),
        ("isolation_forest", IsolationForest(**params)),
    ])


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    scaler = load_scaler(SHARED_SCALER_PATH)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(COMMON_TEST_PATH)

    X_train = train[FEATURE_COLUMNS]
    X_test = test[FEATURE_COLUMNS]
    y_test = test[TARGET_COLUMN].astype(int).values

    model = build_pipeline(scaler)
    model.fit(X_train)
    joblib.dump(model, ISOLATION_FOREST_MODEL_PATH)

    raw_prediction = model.predict(X_test)
    anomaly_prediction = np.where(raw_prediction == -1, 1, 0)
    anomaly_score = -model.decision_function(X_test)

    tn = int(((anomaly_prediction == 0) & (y_test == 0)).sum())
    fp = int(((anomaly_prediction == 1) & (y_test == 0)).sum())
    fn = int(((anomaly_prediction == 0) & (y_test == 1)).sum())
    tp = int(((anomaly_prediction == 1) & (y_test == 1)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    accuracy = (tp + tn) / len(y_test)

    from sklearn.metrics import average_precision_score, roc_auc_score

    results = pd.DataFrame([{
        "Model": "Isolation Forest",
        "Learning Type": "Unsupervised Anomaly Detection",
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-score": round(f1, 4),
        "ROC-AUC": round(float(roc_auc_score(y_test, anomaly_score)), 4),
        "PR-AUC": round(float(average_precision_score(y_test, anomaly_score)), 4),
        "Specificity": round(tn / (tn + fp), 4) if (tn + fp) else 0.0,
        "False Positive Rate": round(fpr, 4),
        "False Negative Rate": round(fn / (fn + tp), 4) if (fn + tp) else 0.0,
        "True Negative": tn,
        "False Positive": fp,
        "False Negative": fn,
        "True Positive": tp,
        "Actual Fraud Count": int(y_test.sum()),
        "Predicted Anomaly Count": int(anomaly_prediction.sum()),
    }])
    results.to_csv(RESULTS_PATH, index=False)

    predictions = test[FEATURE_COLUMNS].copy()
    predictions["Actual Class"] = y_test
    predictions["Anomaly Score"] = anomaly_score
    predictions["Anomaly Prediction"] = anomaly_prediction
    predictions["Anomaly Label"] = np.where(anomaly_prediction == 1, "Anomaly", "Normal")
    predictions.sort_values(by="Anomaly Score", ascending=False).to_csv(PREDICTIONS_PATH, index=False)

    print(results.to_string(index=False))
    print(f"Saved {ISOLATION_FOREST_MODEL_PATH}, {RESULTS_PATH}, {PREDICTIONS_PATH}")

