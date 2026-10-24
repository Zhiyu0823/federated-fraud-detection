"""Unit tests for server-side payload validation (src/federated/payload_validation.py)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.config import MAX_UPDATE_DELTA_NORM
from src.federated.payload_validation import validate_evaluate_payload, validate_fit_payload

SHAPES = [(1, 30), (1,)]
GLOBAL = [np.zeros((1, 30)), np.zeros(1)]


def update(scale=0.01):
    return [np.full((1, 30), scale), np.full(1, scale)]


def fit_metrics(**extra):
    return {"client_id": "bank_a", "auth_tag": "ab" * 32, **extra}


def eval_metrics(**extra):
    return {"client_id": "bank_a", "TP": 10, "TN": 900, "FP": 2, "FN": 3, "Accuracy": 0.99,
            "Precision": 0.83, "Recall": 0.77, "F1-score": 0.8, "False Positive Rate": 0.002,
            "loss": 0.01, **extra}


class FitPayloadTests(unittest.TestCase):
    def check(self, parameters=None, num_examples=1000, metrics=None):
        return validate_fit_payload(
            update() if parameters is None else parameters, num_examples,
            fit_metrics() if metrics is None else metrics, SHAPES, GLOBAL,
        )

    def test_valid_update_is_accepted(self):
        self.assertIsNone(self.check())

    def test_extra_metric_field_is_rejected(self):
        self.assertIn("unexpected metric fields", self.check(metrics=fit_metrics(transaction_amount=149.62)))

    def test_missing_signature_is_rejected(self):
        self.assertIn("missing metric fields", self.check(metrics={"client_id": "bank_a"}))

    def test_unknown_bank_is_rejected(self):
        self.assertIn("unknown client_id", self.check(metrics={"client_id": "bank_x", "auth_tag": "00"}))

    def test_extra_parameter_array_is_rejected(self):
        raw_rows = np.random.default_rng(0).normal(size=(5, 30))
        self.assertIn("parameter arrays", self.check(parameters=update() + [raw_rows]))

    def test_wrong_shape_is_rejected(self):
        self.assertIn("shape", self.check(parameters=[np.zeros((5, 30)), np.zeros(1)]))

    def test_non_finite_values_are_rejected(self):
        bad = update()
        bad[0][0, 0] = np.nan
        self.assertIn("non-finite", self.check(parameters=bad))

    def test_oversized_update_is_rejected(self):
        self.assertIn("exceeds limit", self.check(parameters=update(scale=MAX_UPDATE_DELTA_NORM)))

    def test_invalid_example_count_is_rejected(self):
        self.assertIn("num_examples", self.check(num_examples=0))


class EvaluatePayloadTests(unittest.TestCase):
    def test_aggregate_metrics_are_accepted(self):
        self.assertIsNone(validate_evaluate_payload(1000, eval_metrics()))

    def test_transaction_values_in_text_are_rejected(self):
        self.assertIn("unexpected metric fields",
                      validate_evaluate_payload(1000, eval_metrics(amounts="149.62;2.69;378.66")))

    def test_non_numeric_metric_is_rejected(self):
        self.assertIn("not a single number", validate_evaluate_payload(1000, eval_metrics(TP="10")))

    def test_fractional_count_is_rejected(self):
        self.assertIn("non-negative count", validate_evaluate_payload(1000, eval_metrics(FP=2.5)))


if __name__ == "__main__":
    unittest.main()
