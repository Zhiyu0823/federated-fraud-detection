"""
Autoencoder anomaly detector (post-hoc design change; plan fixed in
results/anomaly_ae/PLAN.md before any AE run).

sklearn MLPRegressor trained to reconstruct its input, n -> 16 -> b -> 16 -> n
(n = len(FEATURE_COLUMNS))
with ReLU hidden layers and a linear output; Adam, fixed learning rate and batch
size (config AE_PARAMS). The anomaly score is the per-transaction mean squared
reconstruction error. It reuses the MLP federated infrastructure: parameters are
the layer weights and biases (mlp_training get/set), one partial_fit pass is one
local epoch, and FedAvg / secure aggregation / signing work on those arrays.

STRICTLY UNSUPERVISED: data are read with FEATURE_COLUMNS only, so the Class
column is never loaded for training, selection or thresholds (load_unlabelled
asserts it), and training rows are not filtered by label.
"""

import copy
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    AE_HIDDEN,
    AE_HISTOGRAM_EDGES,
    AE_MONITOR_SHARE,
    AE_PARAMS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)
from src.models.mlp_training import get_model_parameters, set_model_parameters  # noqa: F401 (re-exported)
from src.preprocessing.preprocessing import engineer_features

BIN_EDGES = np.logspace(np.log10(AE_HISTOGRAM_EDGES[0]), np.log10(AE_HISTOGRAM_EDGES[1]), AE_HISTOGRAM_EDGES[2])
# Bins: [0, e0), [e0, e1), ..., [e_last, inf): one underflow + 1,600 + one overflow.
_HISTOGRAM_BINS = np.concatenate([[0.0], BIN_EDGES, [np.inf]])
_UPPER_EDGES = np.concatenate([BIN_EDGES, [np.inf]])


def load_unlabelled(path, scaler):
    """Engineered, scaled features of one file; the label column is never read."""
    df = pd.read_csv(path, usecols=FEATURE_COLUMNS)
    assert TARGET_COLUMN not in df.columns, "labels must not reach AE training code"
    return scaler.transform(engineer_features(df)[FEATURE_COLUMNS]).astype(np.float32)


def scale_features(df, scaler):
    """Same transformation for any frame (e.g. test rows); only FEATURE_COLUMNS are used."""
    return scaler.transform(engineer_features(df[FEATURE_COLUMNS])[FEATURE_COLUMNS]).astype(np.float32)


def split_monitor(X, seed, stream):
    """Seeded, unlabelled 80% training / 20% monitor split of one bank's rows."""
    order = np.random.default_rng([seed, stream, 7031]).permutation(len(X))
    cut = int(round(len(X) * (1 - AE_MONITOR_SHARE)))
    return X[order[:cut]], X[order[cut:]]


def create_model(bottleneck, seed, n_features=len(FEATURE_COLUMNS)):
    """AE initialised identically for every paradigm (one step on zeros, fixed seed)."""
    model = MLPRegressor(hidden_layer_sizes=(AE_HIDDEN, bottleneck, AE_HIDDEN), random_state=seed, **AE_PARAMS)
    zeros = np.zeros((2, n_features), dtype=np.float32)
    with warnings.catch_warnings():
        # The 2-row initialisation step is smaller than batch_size (clipped, harmless).
        warnings.filterwarnings("ignore", message="Got `batch_size`")
        model.partial_fit(zeros, zeros)
    return model


def neutral_initial_parameters(bottleneck, seed):
    return get_model_parameters(create_model(bottleneck, seed))


def rebuild_model(parameters, bottleneck, seed):
    return set_model_parameters(create_model(bottleneck, seed), parameters)


def train_one_epoch(model, X):
    model.partial_fit(X, X)
    return model


def reconstruction_errors(model, X):
    return ((model.predict(X) - X) ** 2).mean(axis=1)


def train_with_monitor(X_train, X_monitor, bottleneck, seed, epochs):
    """Local / central AE: epoch by epoch, keep the epoch with the lowest monitor MSE."""
    model = create_model(bottleneck, seed)
    best, best_loss, history = None, np.inf, []
    for epoch in range(1, epochs + 1):
        train_one_epoch(model, X_train)
        loss = float(reconstruction_errors(model, X_monitor).mean())
        history.append({"epoch": epoch, "monitor_loss": loss})
        if loss < best_loss:
            best, best_loss, best_epoch = copy.deepcopy(model), loss, epoch
    return best, best_epoch, best_loss, history


def error_histogram(errors):
    """What a bank shares for the threshold: counts on the fixed, pre-agreed bins."""
    counts, _ = np.histogram(np.asarray(errors, dtype=np.float64), bins=_HISTOGRAM_BINS)
    return counts.astype(np.int64)


def threshold_from_histogram(counts, flag_rate):
    """Upper edge of the first bin where the cumulative count reaches (1 - rate) * N."""
    counts = np.asarray(counts)
    target = (1 - flag_rate) * counts.sum()
    index = int(np.searchsorted(np.cumsum(counts), target, side="left"))
    return float(_UPPER_EDGES[min(index, len(_UPPER_EDGES) - 1)])


def histogram_table(bank_counts):
    """The shared counts as a table (one column per bank), for the threshold log."""
    table = pd.DataFrame({"bin_lower": _HISTOGRAM_BINS[:-1], "bin_upper": _HISTOGRAM_BINS[1:]})
    for bank, counts in bank_counts.items():
        table[bank] = counts
    table["total"] = table[list(bank_counts)].sum(axis=1)
    return table


class AutoencoderDetector:
    """
    Deployable detector: the shared feature engineering and scaler, the AE and
    its histogram threshold. Takes raw transaction features like the IF
    pipeline; a transaction is flagged when its reconstruction error > threshold.
    """

    def __init__(self, model, scaler, threshold, info):
        self.model, self.scaler, self.threshold, self.info = model, scaler, float(threshold), dict(info)

    def score(self, df):
        return reconstruction_errors(self.model, scale_features(pd.DataFrame(df), self.scaler))

    def flags(self, df):
        return self.score(df) > self.threshold
