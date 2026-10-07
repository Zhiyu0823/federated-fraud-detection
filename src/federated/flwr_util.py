import sys
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import confusion_matrix, log_loss

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import SGD_BASE_PARAMS, FEATURE_COLUMNS
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import metrics_from_confusion_counts

NUMBER_OF_FEATURES = len(FEATURE_COLUMNS)


def load_bank_data(file_path, scaler):
    df = pd.read_csv(file_path)
    return transform(df, scaler)


def create_model(class_weight):
    return SGDClassifier(**SGD_BASE_PARAMS, class_weight=class_weight)


def initialize_model(model, n_features=NUMBER_OF_FEATURES):
    dummy_X = np.zeros((2, n_features), dtype=np.float32)
    dummy_y = np.array([0, 1], dtype=np.int64)

    model.partial_fit(dummy_X, dummy_y, classes=np.array([0, 1]))

    return model


def get_model_parameters(model):
    return [
        model.coef_.copy(),
        model.intercept_.copy(),
    ]


def set_model_parameters(model, parameters):
    # Features are float32, and sklearn's SGD requires coef_ to match
    # the feature dtype. Parameters can arrive as float64 (e.g. FedAvg
    # output), so coerce them here rather than trusting the wire dtype.
    model.coef_ = np.asarray(parameters[0], dtype=np.float32).copy()
    model.intercept_ = np.asarray(parameters[1], dtype=np.float64).copy()

    return model


def evaluate_model(model, X, y, threshold):
    """
    Returns (loss, metrics). `metrics` always includes raw TP/TN/FP/FN
    counts so the server can pool them correctly across clients
    (never average pre-computed F1/precision/recall across clients).
    """

    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()

    loss = float(log_loss(y, y_prob, labels=[0, 1]))

    metrics = metrics_from_confusion_counts(tp=tp, tn=tn, fp=fp, fn=fn)
    metrics["loss"] = loss

    return loss, metrics
