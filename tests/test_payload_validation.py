"""Unit tests for server-side payload validation (src/federated/payload_validation.py)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.config import FEATURE_COLUMNS, MAX_UPDATE_DELTA_NORM

N = len(FEATURE_COLUMNS)  # model input features
from src.federated.payload_validation import (
    validate_evaluate_payload,
    validate_fit_payload,
    validate_scaler_statistics_payload,
)

SHAPES = [(1, N), (1,)]
GLOBAL = [np.zeros((1, N)), np.zeros(1)]


def update(scale=0.01):
    return [np.full((1, N), scale), np.full(1, scale)]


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
        raw_rows = np.random.default_rng(0).normal(size=(5, N))
        self.assertIn("parameter arrays", self.check(parameters=update() + [raw_rows]))

    def test_wrong_shape_is_rejected(self):
        self.assertIn("shape", self.check(parameters=[np.zeros((5, N)), np.zeros(1)]))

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


def scaler_statistics(**changes):
    n = len(FEATURE_COLUMNS)
    return {"count": 1000, "mean": [0.1] * n, "m2": [5.0] * n, **changes}


class ScalerStatisticsPayloadTests(unittest.TestCase):
    def test_summary_statistics_are_accepted(self):
        self.assertIsNone(validate_scaler_statistics_payload(scaler_statistics()))

    def test_row_level_or_extra_content_is_rejected(self):
        self.assertIn("unexpected fields", validate_scaler_statistics_payload(scaler_statistics(rows=[[1.0] * N])))
        self.assertIn("missing fields", validate_scaler_statistics_payload({"count": 1000, "mean": [0.1] * len(FEATURE_COLUMNS)}))
        self.assertIn("exactly", validate_scaler_statistics_payload(scaler_statistics(mean=[0.1] * 2000)))

    def test_invalid_values_are_rejected(self):
        n = len(FEATURE_COLUMNS)
        self.assertIn("invalid count", validate_scaler_statistics_payload(scaler_statistics(count=True)))
        self.assertIn("invalid count", validate_scaler_statistics_payload(scaler_statistics(count=1)))
        self.assertIn("non-finite", validate_scaler_statistics_payload(scaler_statistics(mean=[float("nan")] * n)))
        self.assertIn("negative", validate_scaler_statistics_payload(scaler_statistics(m2=[-1.0] * n)))


class FederatedScalerTests(unittest.TestCase):
    """The scaler build validates and logs each bank's message and reproduces the shared scaler."""

    def test_build_logs_three_validated_messages_and_matches_the_shared_scaler(self):
        import hashlib
        import tempfile
        from unittest import mock

        import joblib
        import pandas as pd

        from src.preprocessing import federated_scaler
        from src.utils import logging_utils

        with tempfile.TemporaryDirectory() as folder:
            scaler_path = os.path.join(folder, "shared_scaler.pkl")
            log_path = os.path.join(folder, "communication_log.csv")
            with mock.patch.object(federated_scaler, "SHARED_SCALER_PATH", scaler_path), \
                    mock.patch.object(federated_scaler, "SCALER_STATISTICS_PATH", os.path.join(folder, "stats.json")), \
                    mock.patch.object(logging_utils, "COMMUNICATION_LOG_PATH", log_path):
                federated_scaler.build_federated_scaler()
            log = pd.read_csv(log_path)
            built = joblib.load(scaler_path)
            with open(scaler_path, "rb") as f:
                built_hash = hashlib.sha256(f.read()).hexdigest()
        official = os.path.join(os.path.dirname(__file__), "..", "models", "shared_scaler.pkl")
        with open(official, "rb") as f:
            official_hash = hashlib.sha256(f.read()).hexdigest()
        saved = joblib.load(official)

        self.assertEqual(list(log["payload_type"]), ["scaler_statistics"] * 3)
        self.assertEqual(sorted(log["client_id"]), ["bank_a", "bank_b", "bank_c"])
        self.assertTrue((log["payload_check"] == "PASS").all())
        self.assertTrue((log["parameter_count"] == 1 + 2 * len(FEATURE_COLUMNS)).all())
        self.assertTrue(log["round"].isna().all())
        np.testing.assert_array_equal(built.mean_, saved.mean_)
        np.testing.assert_array_equal(built.scale_, saved.scale_)
        self.assertEqual(built_hash, official_hash)

    def test_a_rejected_message_stops_the_build(self):
        import tempfile
        from unittest import mock

        from src.preprocessing import federated_scaler
        from src.utils import logging_utils

        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(logging_utils, "COMMUNICATION_LOG_PATH", os.path.join(folder, "log.csv")):
            with self.assertRaises(ValueError):
                federated_scaler.receive_statistics("bank_a", scaler_statistics(rows=[1.0]))


if __name__ == "__main__":
    unittest.main()
