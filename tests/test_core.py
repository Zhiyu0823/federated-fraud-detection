"""Unit tests for the evaluation, preprocessing and authentication building blocks."""

import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.config import FEATURE_COLUMNS, TARGET_COLUMN
from src.preprocessing.preprocessing import fit_scaler, local_feature_statistics, scaler_from_statistics
from src.utils.client_auth import sign_update, verify_update
from src.utils.evaluation import (
    fpr_reduction_percent,
    metrics_from_predictions,
    pool_confusion_counts,
    select_best_threshold,
    select_threshold_for_recall,
)
from src.utils.imbalance import compute_dampened_class_weight, dampened_class_weight_from_counts


def scores(seed=0, n=4000):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.03).astype(int)
    return y, rng.normal(2.0 * y, 1.0)


class ThresholdTests(unittest.TestCase):
    def test_f1_threshold_matches_exhaustive_search(self):
        y, s = scores()
        best = max(np.unique(s), key=lambda t: metrics_from_predictions(y, s, t)["F1-score"])
        chosen = select_best_threshold(y, s)
        self.assertAlmostEqual(metrics_from_predictions(y, s, chosen)["F1-score"],
                               metrics_from_predictions(y, s, best)["F1-score"], places=4)

    def test_threshold_is_not_capped(self):
        y, s = scores()
        s = s + 50  # every score far above any fixed probability list
        self.assertGreater(select_best_threshold(y, s), 45)

    def test_matched_recall_threshold_is_the_highest_meeting_target(self):
        y, s = scores()
        t = select_threshold_for_recall(y, s, 0.75)
        self.assertGreaterEqual(metrics_from_predictions(y, s, t)["Recall"], 0.75)
        higher = np.unique(s[s > t])
        self.assertLess(metrics_from_predictions(y, s, higher.min())["Recall"], 0.75)


class CountTests(unittest.TestCase):
    def test_fpr_reduction_uses_raw_counts(self):
        # 140/169953 vs 12/56651: 74.3% from counts, 75.0% from 4-decimal rates.
        self.assertAlmostEqual(fpr_reduction_percent({"FP": 140, "TN": 169813}, {"FP": 12, "TN": 56639}), 74.29, places=2)

    def test_pooled_baseline_sums_confusion_counts(self):
        rows = [{"TP": 1, "TN": 10, "FP": 1, "FN": 0}, {"TP": 3, "TN": 30, "FP": 2, "FN": 1}]
        pooled = pool_confusion_counts(rows)
        self.assertEqual((pooled["TP"], pooled["FP"], pooled["TN"], pooled["FN"]), (4, 3, 40, 1))

    def test_class_weight_from_counts_equals_label_based(self):
        y = np.array([0] * 997 + [1] * 3)
        self.assertAlmostEqual(compute_dampened_class_weight(y)[1], dampened_class_weight_from_counts(997, 3)[1])


class FederatedScalerTests(unittest.TestCase):
    def test_combined_bank_statistics_equal_pooled_fit(self):
        rng = np.random.default_rng(1)
        df = pd.DataFrame(rng.normal(size=(900, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
        df["Amount"] = rng.exponential(50, 900)
        df["Time"] = rng.uniform(0, 172800, 900)
        df[TARGET_COLUMN] = 0
        banks = [df.iloc[:200], df.iloc[200:650], df.iloc[650:]]
        federated = scaler_from_statistics([local_feature_statistics(b) for b in banks])
        pooled = fit_scaler(df)
        np.testing.assert_allclose(federated.mean_, pooled.mean_, atol=1e-10)
        np.testing.assert_allclose(federated.scale_, pooled.scale_, atol=1e-10)


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.keys = {"bank_a": b"a" * 32, "bank_b": b"b" * 32}
        self.update = [np.ones((1, 30)), np.ones(1)]
        self.tag = sign_update(self.keys["bank_a"], "bank_a", 3, self.update)

    def test_genuine_update_verifies(self):
        self.assertTrue(verify_update(self.keys, "bank_a", 3, self.update, self.tag))

    def test_other_banks_key_fails(self):
        forged = sign_update(self.keys["bank_b"], "bank_a", 3, self.update)
        self.assertFalse(verify_update(self.keys, "bank_a", 3, self.update, forged))

    def test_tampered_parameters_fail(self):
        tampered = [self.update[0] + 1e-6, self.update[1]]
        self.assertFalse(verify_update(self.keys, "bank_a", 3, tampered, self.tag))

    def test_replay_in_another_round_fails(self):
        self.assertFalse(verify_update(self.keys, "bank_a", 4, self.update, self.tag))


if __name__ == "__main__":
    unittest.main()
