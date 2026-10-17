"""
Training procedure for the MLP extension (MODEL_FAMILY="mlp").

Same interface and the same controlled rules as src/models/sgd_training.py:
one shared neutral starting point, one pass over the full training data
per epoch/round in the same per-(stream, epoch) shuffled order, at most
MAX_EPOCHS / NUM_ROUNDS, and the epoch/round with the best validation
CHECKPOINT_SELECTION_METRIC is kept. Class imbalance uses the same
sqrt-dampened class weights as SGD, applied as per-row sample weights
(MLPClassifier has no class_weight). Scores for ranking/thresholds are the
output layer's log-odds (evaluation.fraud_scores), for the same saturation
reason as SGD.

Each bank keeps its own Adam optimiser state across rounds (only the
network weights are averaged by FedAvg), exactly as its local-only model
keeps its optimiser state across epochs.
"""

import copy
import os
import sys

import numpy as np
from sklearn.neural_network import MLPClassifier

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import MAX_EPOCHS, MLP_PARAMS, RANDOM_STATE
from src.models.sgd_training import (  # noqa: F401  (shared, family-independent)
    CENTRALIZED_STREAM,
    CLASSES,
    NUMBER_OF_FEATURES,
    bank_stream,
    select_best_checkpoint,
    validation_scores,
)


def _dummy_fit(model, n_features):
    # Initialises the network (weights drawn from MLP_PARAMS random_state);
    # every model takes this identical first step, so the starting point
    # is the same for all paradigms.
    dummy_x = np.zeros((2, n_features), dtype=np.float32)
    dummy_y = np.array([0, 1], dtype=np.int64)
    model.partial_fit(dummy_x, dummy_y, classes=CLASSES)
    return model


def get_model_parameters(model):
    return [w.copy() for w in model.coefs_] + [b.copy() for b in model.intercepts_]


def set_model_parameters(model, parameters):
    layers = len(model.coefs_)
    dtype = model.coefs_[0].dtype
    model.coefs_ = [np.asarray(p, dtype=dtype).copy() for p in parameters[:layers]]
    model.intercepts_ = [np.asarray(p, dtype=dtype).copy() for p in parameters[layers:]]
    return model


def neutral_initial_parameters(n_features=NUMBER_OF_FEATURES, params=None):
    return get_model_parameters(_dummy_fit(MLPClassifier(**(params or MLP_PARAMS)), n_features))


def create_initialized_model(class_weight, n_features=NUMBER_OF_FEATURES, params=None):
    params = params or MLP_PARAMS
    model = _dummy_fit(MLPClassifier(**params), n_features)
    set_model_parameters(model, neutral_initial_parameters(n_features, params))
    model.fraud_class_weight_ = class_weight
    return model


def train_one_epoch(model, X, y, epoch, stream):
    order = np.random.default_rng([RANDOM_STATE, stream, epoch]).permutation(len(y))
    weight = model.fraud_class_weight_
    sample_weight = np.where(y == 1, weight[1], weight[0])
    model.partial_fit(X[order], y[order], classes=CLASSES, sample_weight=sample_weight[order])
    return model


def rebuild_model(parameter_arrays):
    """Server side: an MLP holding the aggregated weights."""
    model = _dummy_fit(MLPClassifier(**MLP_PARAMS), NUMBER_OF_FEATURES)
    return set_model_parameters(model, parameter_arrays)


def train_with_validation(class_weight, X, y, X_val, y_val, stream, epochs=MAX_EPOCHS, params=None):
    model = create_initialized_model(class_weight, X.shape[1], params)
    snapshots = []
    history = []

    for epoch in range(1, epochs + 1):
        train_one_epoch(model, X, y, epoch, stream)
        history.append({"Epoch": epoch, **validation_scores(model, X_val, y_val)})
        snapshots.append(copy.deepcopy(model))

    best = select_best_checkpoint(history)
    return snapshots[best], history[best]["Epoch"], history
