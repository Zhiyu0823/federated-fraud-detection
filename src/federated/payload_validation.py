"""
Server-side validation of everything a bank sends during federated training.

A message is accepted only if it matches the permitted communication
format exactly; anything else is rejected before aggregation and logged.

  Model update (fit):
    parameters   exactly the expected arrays (count, shape), all finite
                 numbers, within MAX_UPDATE_DELTA_NORM of the global model
                 the round started from
    num_examples a positive integer
    metrics      exactly {"client_id", "auth_tag"}; client_id a known bank
  Evaluation report (evaluate):
    metrics      only aggregate fields (confusion counts, rates, loss,
                 client_id), each a single scalar - never a list, array or
                 text that could carry transaction-level values

What this proves: the transmitted payloads conform to the permitted
federated format, so no raw transaction records were sent alongside or
instead of model parameters. What it does not prove: that the parameters
themselves reveal nothing about the training data - that residual risk is
what secure aggregation and differential privacy address.
"""

import os
import sys

import numpy as np

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import BANK_NAMES, MAX_UPDATE_DELTA_NORM

FIT_METRIC_FIELDS = {"client_id", "auth_tag"}
EVALUATE_COUNT_FIELDS = {"TP", "TN", "FP", "FN"}
EVALUATE_RATE_FIELDS = {"Accuracy", "Precision", "Recall", "F1-score", "False Positive Rate", "loss"}
EVALUATE_METRIC_FIELDS = EVALUATE_COUNT_FIELDS | EVALUATE_RATE_FIELDS | {"client_id"}


def _is_number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _check_client_id(metrics):
    client_id = metrics.get("client_id")
    if client_id not in BANK_NAMES:
        return f"unknown client_id {client_id!r}"
    return None


def validate_fit_payload(parameters, num_examples, metrics, expected_shapes, global_parameters, masked=False,
                         size_limit=MAX_UPDATE_DELTA_NORM):
    """
    Returns None if the model update is acceptable, else the reason.
    masked=True (secure aggregation): the arrays are modulo-2^64 masked
    integers, so they must be uint64 and no per-bank size check is possible -
    the server checks the size of the unmasked aggregate instead.
    """
    extra = set(metrics) - FIT_METRIC_FIELDS
    if extra:
        return f"unexpected metric fields {sorted(extra)}"
    if set(metrics) != FIT_METRIC_FIELDS:
        return f"missing metric fields {sorted(FIT_METRIC_FIELDS - set(metrics))}"
    reason = _check_client_id(metrics)
    if reason:
        return reason
    if not isinstance(metrics["auth_tag"], str):
        return "auth_tag is not text"

    if not (isinstance(num_examples, (int, np.integer)) and num_examples > 0):
        return f"invalid num_examples {num_examples!r}"

    if len(parameters) != len(expected_shapes):
        return f"expected {len(expected_shapes)} parameter arrays, received {len(parameters)}"
    for index, (array, shape) in enumerate(zip(parameters, expected_shapes)):
        if tuple(np.shape(array)) != tuple(shape):
            return f"parameter array {index} has shape {tuple(np.shape(array))}, expected {tuple(shape)}"
        if masked:
            if np.asarray(array).dtype != np.uint64:
                return f"parameter array {index} is not a masked (uint64) array"
            continue
        if not np.issubdtype(np.asarray(array).dtype, np.number):
            return f"parameter array {index} is not numeric"
        if not np.all(np.isfinite(array)):
            return f"parameter array {index} contains non-finite values"
    if masked:
        return None

    return check_update_size(parameters, global_parameters, size_limit)


def check_update_size(parameters, global_parameters, limit=MAX_UPDATE_DELTA_NORM):
    """None if the parameters are within `limit` (L2) of the global model."""
    delta = np.sqrt(sum(
        float(((np.asarray(a, dtype=np.float64) - np.asarray(g, dtype=np.float64)) ** 2).sum())
        for a, g in zip(parameters, global_parameters)
    ))
    if delta > limit:
        return f"update norm {delta:.2f} exceeds limit {limit:.4g}"
    return None


AE_EVALUATE_FIELDS = {"client_id", "monitor_loss_sum", "monitor_count"}


def validate_ae_evaluate_payload(num_examples, metrics):
    """
    Autoencoder evaluation report: only the bank's summed reconstruction loss on
    its unlabelled monitor rows and their count - aggregates, never row values.
    """
    extra = set(metrics) - AE_EVALUATE_FIELDS
    if extra:
        return f"unexpected metric fields {sorted(extra)}"
    if set(metrics) != AE_EVALUATE_FIELDS:
        return f"missing metric fields {sorted(AE_EVALUATE_FIELDS - set(metrics))}"
    reason = _check_client_id(metrics)
    if reason:
        return reason
    if not _is_number(metrics["monitor_loss_sum"]) or metrics["monitor_loss_sum"] < 0:
        return "monitor_loss_sum is not a non-negative number"
    count = metrics["monitor_count"]
    if not _is_number(count) or count <= 0 or int(count) != count:
        return "monitor_count is not a positive count"
    if not (isinstance(num_examples, (int, np.integer)) and num_examples > 0):
        return f"invalid num_examples {num_examples!r}"
    return None


def validate_evaluate_payload(num_examples, metrics):
    """Returns None if the evaluation report is acceptable, else the reason."""
    extra = set(metrics) - EVALUATE_METRIC_FIELDS
    if extra:
        return f"unexpected metric fields {sorted(extra)}"
    reason = _check_client_id(metrics)
    if reason:
        return reason
    for field in EVALUATE_METRIC_FIELDS - {"client_id"}:
        if field in metrics and not _is_number(metrics[field]):
            return f"metric {field} is not a single number"
    for field in EVALUATE_COUNT_FIELDS:
        if field in metrics and (metrics[field] < 0 or int(metrics[field]) != metrics[field]):
            return f"metric {field} is not a non-negative count"
    if not (isinstance(num_examples, (int, np.integer)) and num_examples > 0):
        return f"invalid num_examples {num_examples!r}"
    return None
