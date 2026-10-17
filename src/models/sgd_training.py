"""
Shared SGD training procedure for the controlled Local / Centralized /
Federated comparison.

All three paradigms:
  - start from the same neutral initial parameters,
  - make exactly one pass over their full training data per epoch
    (federated: per round), in an order shuffled from a seed that
    depends only on (RANDOM_STATE, data stream, epoch) - so Bank A's
    local epoch e and its federated round e see the same order,
  - train for at most MAX_EPOCHS epochs / NUM_ROUNDS rounds,
  - and keep the epoch/round with the best validation
    CHECKPOINT_SELECTION_METRIC (threshold-independent).

What still differs is the training paradigm itself: who sees which data,
and FedAvg averaging between passes.
"""

import copy
import os
import sys

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_NAMES,
    CHECKPOINT_SELECTION_METRIC,
    FEATURE_COLUMNS,
    MAX_EPOCHS,
    RANDOM_STATE,
    SGD_BASE_PARAMS,
)
from src.utils.evaluation import fraud_scores

CLASSES = np.array([0, 1])
NUMBER_OF_FEATURES = len(FEATURE_COLUMNS)

# Shuffle-seed streams: one per bank (shared by its local and federated
# training), one for the pooled centralized data.
CENTRALIZED_STREAM = len(BANK_NAMES)


def bank_stream(bank_name):
    return BANK_NAMES.index(bank_name)


def _dummy_fit(model, n_features):
    dummy_x = np.zeros((2, n_features), dtype=np.float32)
    dummy_y = np.array([0, 1], dtype=np.int64)
    model.partial_fit(dummy_x, dummy_y, classes=CLASSES)
    return model


def neutral_initial_parameters(n_features=NUMBER_OF_FEATURES, params=None):
    """
    The single starting point for every SGD model. Built without a class
    weight, so it does not depend on any bank's fraud rate.
    """
    seed_model = _dummy_fit(SGDClassifier(**(params or SGD_BASE_PARAMS)), n_features)
    return get_model_parameters(seed_model)


def get_model_parameters(model):
    return [model.coef_.copy(), model.intercept_.copy()]


def set_model_parameters(model, parameters):
    # Features are float32, and sklearn's SGD requires coef_ to match
    # the feature dtype. Parameters can arrive as float64 (e.g. FedAvg
    # output), so coerce them here rather than trusting the wire dtype.
    model.coef_ = np.asarray(parameters[0], dtype=np.float32).copy()
    model.intercept_ = np.asarray(parameters[1], dtype=np.float64).copy()
    return model


def create_initialized_model(class_weight, n_features=NUMBER_OF_FEATURES, params=None):
    """
    SGD model with `class_weight`, ready for partial_fit, holding the
    neutral initial parameters. `params` overrides SGD_BASE_PARAMS
    (hyperparameter search only).
    """
    params = params or SGD_BASE_PARAMS
    model = SGDClassifier(**params, class_weight=class_weight)
    _dummy_fit(model, n_features)
    return set_model_parameters(model, neutral_initial_parameters(n_features, params))


def train_one_epoch(model, X, y, epoch, stream):
    order = np.random.default_rng([RANDOM_STATE, stream, epoch]).permutation(len(y))
    model.partial_fit(X[order], y[order], classes=CLASSES)
    return model


def rebuild_model(parameter_arrays):
    """Server side: an SGD model holding the aggregated coef_/intercept_."""
    if len(parameter_arrays) < 2:
        raise ValueError("Expected at least two parameter arrays: coef_ and intercept_.")

    coefficient_array = np.asarray(parameter_arrays[0], dtype=np.float64)
    intercept_array = np.asarray(parameter_arrays[1], dtype=np.float64)
    if coefficient_array.ndim == 1:
        coefficient_array = coefficient_array.reshape(1, -1)
    if intercept_array.ndim == 0:
        intercept_array = intercept_array.reshape(1)
    if coefficient_array.shape[1] != NUMBER_OF_FEATURES:
        raise ValueError(
            "Federated model feature count does not match the "
            f"expected {NUMBER_OF_FEATURES} features. "
            f"Received shape: {coefficient_array.shape}"
        )

    # Same configuration the banks train with; only coef_/intercept_
    # matter for prediction, but the saved model should describe itself.
    model = _dummy_fit(SGDClassifier(**SGD_BASE_PARAMS), NUMBER_OF_FEATURES)
    model.coef_ = coefficient_array
    model.intercept_ = intercept_array
    model.classes_ = CLASSES
    model.n_features_in_ = NUMBER_OF_FEATURES
    return model


def validation_scores(model, X_val, y_val):
    # Rankings use the log-odds: predict_proba saturates at 1.0 and would
    # turn the most suspicious transactions into ties (evaluation.fraud_scores).
    log_odds = fraud_scores(model, X_val)
    return {
        "PR-AUC": round(float(average_precision_score(y_val, log_odds)), 6),
        "ROC-AUC": round(float(roc_auc_score(y_val, log_odds)), 6),
        "Loss": round(float(log_loss(y_val, model.predict_proba(X_val)[:, 1], labels=[0, 1])), 6),
    }


def select_best_checkpoint(history):
    """
    Index of the best entry by validation CHECKPOINT_SELECTION_METRIC;
    ties go to the earliest epoch/round (less training).
    """
    scores = [row[CHECKPOINT_SELECTION_METRIC] for row in history]
    return int(np.argmax(scores))


def train_with_validation(class_weight, X, y, X_val, y_val, stream, epochs=MAX_EPOCHS, params=None):
    """
    Trains epoch by epoch and keeps the best validation epoch.
    Returns (best_model, best_epoch, history), history being one dict per
    epoch with the validation scores.
    """
    model = create_initialized_model(class_weight, X.shape[1], params)
    snapshots = []
    history = []

    for epoch in range(1, epochs + 1):
        train_one_epoch(model, X, y, epoch, stream)
        history.append({"Epoch": epoch, **validation_scores(model, X_val, y_val)})
        snapshots.append(copy.deepcopy(model))

    best = select_best_checkpoint(history)
    return snapshots[best], history[best]["Epoch"], history
