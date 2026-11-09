"""
Operational add-ons (investigation drawer data, threshold simulator, drift
monitoring): they read the active model and stored results and must never
change them.

Run: python -m unittest tests.test_operational_addons
"""

import asyncio
import hashlib
import io
import json
import math
import os
import sys
import unittest

import numpy as np
import pandas as pd
from fastapi import UploadFile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.config import COMMON_TEST_PATH, FEATURE_COLUMNS, TARGET_COLUMN, VERSION_INDEX_PATH  # noqa: E402
from src.api import monitoring_routes as monitoring  # noqa: E402
from src.api import phase1_routes as routes  # noqa: E402

SAMPLE = pd.read_csv(COMMON_TEST_PATH, nrows=12)

# Files the add-ons read; none may change while they run.
PROTECTED = [
    routes.FEDERATED_MODEL_PATH,
    routes.SHARED_SCALER_PATH,
    VERSION_INDEX_PATH,
    monitoring.TEST_SCORES_PATH,
    os.path.join(routes.RESULTS_DIR, "federated_final_results.csv"),
    routes.DEPLOYED_DETECTOR_PATH,
]


def _hashes():
    out = {}
    for path in PROTECTED:
        with open(path, "rb") as f:
            out[path] = hashlib.sha256(f.read()).hexdigest()
    return out


def score(df, mode):
    data = df.to_csv(index=False).encode()
    file = UploadFile(file=io.BytesIO(data), filename="upload.csv", size=len(data))
    return asyncio.run(routes.predict_batch(file=file, format="json", mode=mode, bank="bank_a"))


class DrawerDataTests(unittest.TestCase):
    """Every batch row carries an explanation that reconciles to its own score."""

    def test_explanation_adds_up_to_the_score_and_probability(self):
        body = score(SAMPLE, "evaluation")
        for row in body["results"]:
            e = row["explanation"]
            total = e["intercept"] + sum(f["contribution"] for f in e["top_features"]) + e["other_features_contribution"]
            self.assertAlmostEqual(total, e["log_odds"], delta=1e-5)
            self.assertAlmostEqual(e["log_odds"], row["log_odds"], delta=1e-5)
            self.assertAlmostEqual(1 / (1 + math.exp(-row["log_odds"])), row["fraud_probability"], delta=1e-6)
            fraud = row["log_odds"] >= body["threshold_log_odds"]
            self.assertEqual(row["predicted_class"], "Fraudulent" if fraud else "Legitimate")
            self.assertEqual(list(row["features"]), FEATURE_COLUMNS)

    def test_prediction_mode_rows_carry_no_labels(self):
        body = score(SAMPLE, "prediction")
        for row in body["results"]:
            self.assertNotIn("actual_class", row)
            self.assertNotIn("outcome", row)

    def test_single_transaction_explanation_keeps_its_shape(self):
        demo = routes.predict_test_transaction(kind="fraud", bank="bank_a")
        self.assertEqual(
            set(demo["explanation"]),
            {"intercept", "log_odds", "feature_count", "top_features", "other_features_contribution", "other_feature_count"},
        )


class ThresholdImpactTests(unittest.TestCase):
    def test_official_threshold_reproduces_the_registered_result(self):
        with open(VERSION_INDEX_PATH) as f:
            index = json.load(f)
        record = next(v for v in index["versions"] if v["version"] == index["selected_best_version"])
        o = monitoring.threshold_impact()["official"]
        precision, recall = o["tp"] / (o["tp"] + o["fp"]), o["tp"] / (o["tp"] + o["fn"])
        self.assertEqual(round(2 * precision * recall / (precision + recall), 4), record["f1_score"])
        self.assertEqual(round(o["fp"] / (o["fp"] + o["tn"]), 6), record["false_positive_rate"])
        self.assertAlmostEqual(o["log_odds"], record["threshold"], places=9)

    def test_alerts_never_increase_as_the_threshold_rises(self):
        grid = monitoring.threshold_impact()["grid"]
        alerts = np.array(grid["tp"]) + np.array(grid["fp"])
        self.assertTrue(np.all(np.diff(alerts) <= 0))
        totals = np.array(grid["tp"]) + np.array(grid["fp"]) + np.array(grid["fn"]) + np.array(grid["tn"])
        self.assertTrue(np.all(totals == len(pd.read_csv(COMMON_TEST_PATH, usecols=[TARGET_COLUMN]))))


class DriftTests(unittest.TestCase):
    def test_psi_of_identical_samples_is_zero(self):
        x = np.random.default_rng(0).normal(size=5000)
        self.assertAlmostEqual(monitoring.psi(x, x), 0.0, places=12)

    def test_psi_grows_with_a_shift(self):
        rng = np.random.default_rng(1)
        reference = rng.normal(size=20000)
        self.assertLess(monitoring.psi(reference, rng.normal(0.05, 1, 20000)), monitoring.PSI_MODERATE)
        self.assertGreater(monitoring.psi(reference, rng.normal(1.5, 1, 20000)), monitoring.PSI_SIGNIFICANT)

    def test_iid_batch_is_stable_and_valid(self):
        body = monitoring.data_drift(bank="bank_a", scenario="iid")
        self.assertEqual({i["status"] for i in body["indicators"]}, {"Stable"})
        self.assertEqual(body["schema"]["status"], "Valid")

    def test_feature_skew_moves_the_amount_distribution(self):
        body = monitoring.data_drift(bank="bank_a", scenario="feature")
        amount = next(i for i in body["indicators"] if i["key"] == "amount")
        self.assertEqual(amount["status"], "Significant shift")


class ReadOnlyTests(unittest.TestCase):
    def test_add_ons_change_no_model_result_or_registry_file(self):
        before = _hashes()
        score(SAMPLE, "evaluation")
        monitoring.threshold_impact()
        monitoring._drift.cache_clear()
        monitoring.data_drift(bank="bank_b", scenario="label")
        self.assertEqual(_hashes(), before)


if __name__ == "__main__":
    unittest.main()
