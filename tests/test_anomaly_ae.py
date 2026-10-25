"""
Federated autoencoder anomaly detector (post-hoc design change,
results/anomaly_ae/PLAN.md): label isolation, histogram threshold, payload
validation, secure aggregation and the API's choice of detector.

    python -m unittest tests.test_anomaly_ae

The live test (two-round federated AE with and without secure aggregation)
uses port 8080, so it must not run while another federated run is active.
"""

import argparse
import glob
import itertools
import json
import os
import secrets
import shutil
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from unittest import mock

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from config.config import (  # noqa: E402
    AE_TARGET_FLAG_RATE,
    BANK_NAMES,
    BANK_TRAIN_PATHS,
    FEATURE_COLUMNS,
    MAX_UPDATE_DELTA_NORM,
    SHARED_SCALER_PATH,
    TARGET_COLUMN,
)
from src.federated.payload_validation import validate_ae_evaluate_payload, validate_fit_payload  # noqa: E402
from src.models import ae_training as ae  # noqa: E402
from src.preprocessing.preprocessing import load_scaler  # noqa: E402
from src.utils import secure_aggregation as sa  # noqa: E402

EVIDENCE_PATH = os.path.join(ROOT, "results", "anomaly_ae", "secure_aggregation_equivalence.json")


def small_bank_matrix(rows=600, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (rows, len(FEATURE_COLUMNS))).astype(np.float32)


class LabelIsolationTests(unittest.TestCase):
    def test_load_unlabelled_never_reads_the_label(self):
        frame = pd.read_csv(BANK_TRAIN_PATHS["bank_a"], nrows=50)
        self.assertIn(TARGET_COLUMN, frame.columns)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bank.csv")
            frame.to_csv(path, index=False)
            with mock.patch("src.models.ae_training.pd.read_csv", wraps=pd.read_csv) as spy:
                X = ae.load_unlabelled(path, load_scaler(SHARED_SCALER_PATH))
        self.assertEqual(spy.call_count, 1)
        self.assertEqual(list(spy.call_args.kwargs["usecols"]), FEATURE_COLUMNS)
        self.assertNotIn(TARGET_COLUMN, spy.call_args.kwargs["usecols"])
        self.assertEqual(X.shape, (50, len(FEATURE_COLUMNS)))

    def test_bank_client_reads_only_its_own_file(self):
        from src.federated import ae_customer

        reads = []
        real_read_csv = pd.read_csv

        def record(path, *args, **kwargs):
            reads.append((path, kwargs.get("usecols")))
            return real_read_csv(path, *args, nrows=200, **kwargs)

        with mock.patch.object(ae_customer, "AE_BOTTLENECK", 4), \
                mock.patch.object(ae_customer, "load_own_key", return_value=b"k" * 32), \
                mock.patch("src.models.ae_training.pd.read_csv", side_effect=record):
            client = ae_customer.AutoencoderClient("bank_b")
        self.assertEqual([p for p, _ in reads], [BANK_TRAIN_PATHS["bank_b"]])
        self.assertNotIn(TARGET_COLUMN, reads[0][1])
        self.assertEqual(len(client.X_train) + len(client.X_monitor), 200)

    def test_training_rows_are_not_filtered(self):
        # 80/20 split keeps every row: nothing is dropped (e.g. by label).
        X = small_bank_matrix(1001)
        train, monitor = ae.split_monitor(X, 42, 0)
        self.assertEqual(len(train) + len(monitor), 1001)
        self.assertEqual(len({r.tobytes() for r in np.vstack([train, monitor])}), 1001)


class HistogramThresholdTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.errors = {b: rng.lognormal(mean=-0.5 + i * 0.2, sigma=1.0, size=20000 + 5000 * i)
                       for i, b in enumerate(BANK_NAMES)}

    def test_summed_bank_histograms_equal_the_pooled_histogram(self):
        summed = sum(ae.error_histogram(e) for e in self.errors.values())
        pooled = ae.error_histogram(np.concatenate(list(self.errors.values())))
        np.testing.assert_array_equal(summed, pooled)

    def test_threshold_within_one_bin_of_the_pooled_quantile(self):
        pooled = np.concatenate(list(self.errors.values()))
        threshold = ae.threshold_from_histogram(sum(ae.error_histogram(e) for e in self.errors.values()),
                                                AE_TARGET_FLAG_RATE)
        exact = float(np.quantile(pooled, 1 - AE_TARGET_FLAG_RATE))
        bin_of = lambda v: int(np.searchsorted(ae.BIN_EDGES, v, side="right"))  # noqa: E731
        self.assertLessEqual(abs(bin_of(threshold) - bin_of(exact)), 1)
        self.assertGreaterEqual(threshold, exact)
        # Flag rate at most the budget, and short of it by less than one bin's mass.
        rate = float((pooled > threshold).mean())
        self.assertLessEqual(rate, AE_TARGET_FLAG_RATE)
        self.assertGreater(rate, AE_TARGET_FLAG_RATE - 0.005)

    def test_histogram_shares_only_counts_on_fixed_bins(self):
        counts = ae.error_histogram(self.errors["bank_a"])
        self.assertEqual(counts.dtype, np.int64)
        self.assertEqual(len(counts), len(ae.BIN_EDGES) + 1)
        self.assertEqual(int(counts.sum()), len(self.errors["bank_a"]))


class PayloadTests(unittest.TestCase):
    def setUp(self):
        self.global_params = ae.neutral_initial_parameters(4, 42)
        self.shapes = [a.shape for a in self.global_params]
        self.meta = {"client_id": "bank_a", "auth_tag": "00"}

    def test_expected_parameter_count_comes_from_the_model(self):
        self.assertEqual(sum(a.size for a in self.global_params), 1154)
        self.assertEqual(sum(a.size for a in ae.neutral_initial_parameters(8, 42)), 1286)

    def test_real_one_epoch_update_is_accepted(self):
        model = ae.rebuild_model(self.global_params, 4, 42)
        ae.train_one_epoch(model, small_bank_matrix())
        update = ae.get_model_parameters(model)
        self.assertIsNone(validate_fit_payload(update, 600, self.meta, self.shapes, self.global_params))

    def test_wrong_architecture_rejected(self):
        other = ae.neutral_initial_parameters(8, 42)
        self.assertIn("shape", validate_fit_payload(other, 600, self.meta, self.shapes, self.global_params))

    def test_non_finite_and_oversized_updates_rejected(self):
        bad = [a.copy() for a in self.global_params]
        bad[0][0, 0] = np.nan
        self.assertIn("non-finite", validate_fit_payload(bad, 600, self.meta, self.shapes, self.global_params))
        big = [a + 10.0 for a in self.global_params]
        self.assertIn("exceeds limit", validate_fit_payload(big, 600, self.meta, self.shapes, self.global_params))

    def test_evaluation_report_whitelist(self):
        good = {"client_id": "bank_a", "monitor_loss_sum": 120.5, "monitor_count": 7000}
        self.assertIsNone(validate_ae_evaluate_payload(7000, good))
        self.assertIn("unexpected", validate_ae_evaluate_payload(7000, {**good, "errors": "0.1,0.2"}))
        self.assertIn("missing", validate_ae_evaluate_payload(7000, {"client_id": "bank_a", "monitor_count": 7000}))
        self.assertIsNotNone(validate_ae_evaluate_payload(7000, {**good, "monitor_loss_sum": -1.0}))
        self.assertIsNotNone(validate_ae_evaluate_payload(7000, {**good, "monitor_count": 0}))
        self.assertIsNotNone(validate_ae_evaluate_payload(7000, {**good, "client_id": "bank_x"}))


class SecureAggregationTests(unittest.TestCase):
    def test_masked_autoencoder_round_equals_fedavg(self):
        keys = {sa.pair_key(a, b): secrets.token_bytes(32) for a, b in itertools.combinations(BANK_NAMES, 2)}
        own = {bank: {k: v for k, v in keys.items() if bank in k.split("|")} for bank in BANK_NAMES}
        start = ae.neutral_initial_parameters(4, 42)
        counts, updates = {}, {}
        for i, bank in enumerate(BANK_NAMES):
            X = small_bank_matrix(400 + 200 * i, seed=i)
            model = ae.train_one_epoch(ae.rebuild_model(start, 4, 42), X)
            updates[bank], counts[bank] = ae.get_model_parameters(model), len(X)
        masked = []
        for bank in BANK_NAMES:
            clipped, _ = sa.clip_update(updates[bank], start, MAX_UPDATE_DELTA_NORM)
            masked.append(sa.mask_update(bank, BANK_NAMES, clipped, counts[bank], own[bank], 5))
            self.assertIsNone(validate_fit_payload(masked[-1], counts[bank], {"client_id": bank, "auth_tag": "00"},
                                                   [a.shape for a in start], start, masked=True))
        result = sa.unmask_average(masked, sum(counts.values()))
        total = sum(counts.values())
        expected = [sum(updates[b][i] * counts[b] for b in BANK_NAMES) / total for i in range(len(start))]
        error = max(float(np.abs(r - e).max()) for r, e in zip(result, expected))
        self.assertLess(error, 1e-6)

    @unittest.skipUnless(os.environ.get("RUN_LIVE_AE_TEST") == "1", "set RUN_LIVE_AE_TEST=1 (uses port 8080)")
    def test_live_masked_run_gives_the_same_global_autoencoder(self):
        from scripts.run_all_experiments import Runner

        scratch = tempfile.mkdtemp(prefix="ae_sa_")
        try:
            rel = os.path.join("models", "scenarios_multiseed", "seed_42", "iid", "shared_scaler.pkl")
            os.makedirs(os.path.dirname(os.path.join(scratch, rel)), exist_ok=True)
            shutil.copyfile(rel, os.path.join(scratch, rel))
            runner = Runner(argparse.Namespace(output_root=scratch, rounds=2))
            for flag in ("0", "1"):
                runner.federated(f"ae secure aggregation {flag}", runner.env(
                    EXP_SEED=42, FL_SCENARIO="iid", MODEL_FAMILY="ae", AE_BOTTLENECK=4,
                    SECURE_AGGREGATION=flag, FL_RUN_TAG=f"sa{flag}"), "src.federated.ae_server", "src.federated.ae_customer")
            base = os.path.join(scratch, "models", "scenarios_multiseed", "seed_42")
            plain = ae.get_model_parameters(joblib.load(os.path.join(base, "iid_sa0_ae_b4", "checkpoints", "ae_round_02.pkl")))
            masked = ae.get_model_parameters(joblib.load(os.path.join(base, "iid_sa1_ae_b4", "checkpoints", "ae_round_02.pkl")))
            difference = max(float(np.abs(a - b).max()) for a, b in zip(plain, masked))
            log = pd.read_csv(glob.glob(os.path.join(scratch, "logs", "scenarios_multiseed", "seed_42",
                                                     "iid_sa1_ae_b4", "communication_log.csv"))[0])
            accepted = int((log["payload_check"] == "PASS (masked)").sum())
            os.makedirs(os.path.dirname(EVIDENCE_PATH), exist_ok=True)
            with open(EVIDENCE_PATH, "w") as f:
                json.dump({"run": datetime.now(timezone.utc).isoformat(), "rounds": 2, "bottleneck": 4,
                           "max_parameter_difference": difference, "masked_updates_accepted": accepted,
                           "passed": difference < 1e-5 and accepted == 6}, f, indent=2)
            self.assertLess(difference, 1e-5)
            self.assertEqual(accepted, 6)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)


class ApiDetectorTests(unittest.TestCase):
    def setUp(self):
        from src.api import phase1_routes

        self.routes = phase1_routes
        self.folder = tempfile.mkdtemp(prefix="ae_api_")
        self.test = pd.read_csv("data/dataset1/processed/common_test.csv", nrows=300)
        detector = ae.AutoencoderDetector(ae.create_model(4, 42), load_scaler(SHARED_SCALER_PATH), 1.5,
                                          {"detector": "Federated autoencoder"})
        model_path = os.path.join(self.folder, "federated_autoencoder.pkl")
        joblib.dump(detector, model_path)
        score = detector.score(self.test)
        predictions_path = os.path.join(self.folder, "deployed_predictions.csv")
        pd.DataFrame({"Actual Class": self.test[TARGET_COLUMN], "Anomaly Score": score,
                      "Anomaly Prediction": (score > 1.5).astype(int)}).to_csv(predictions_path, index=False)
        self.pointer = os.path.join(self.folder, "deployed_detector.json")
        with open(self.pointer, "w") as f:
            json.dump({"active": "federated_ae", "detector": "Federated autoencoder", "training": "Federated (test)",
                       "partition": "official IID partition (seed 42)", "threshold": 1.5,
                       "threshold_method": "summed bank error histograms at the alert budget",
                       "target_flag_rate": AE_TARGET_FLAG_RATE, "model": model_path,
                       "predictions": predictions_path, "run_id": "test"}, f)
        self.expected_flags = int((score > 1.5).sum())

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_deployed_autoencoder_is_used_with_its_threshold(self):
        with mock.patch.object(self.routes, "DEPLOYED_DETECTOR_PATH", self.pointer):
            detector = self.routes.active_anomaly_detector()
            self.assertEqual(detector["kind"], "federated_ae")
            response = self.routes.anomaly_scores()
            self.assertEqual(response["detector"]["name"], "Federated autoencoder")
            self.assertEqual(response["default_threshold"], 1.5)
            self.assertEqual(response["default_anomaly_count"], self.expected_flags)
            self.assertEqual(self.routes.anomaly_detector()["alert_budget"], AE_TARGET_FLAG_RATE)
            scored = self.routes._score_features(self.test[FEATURE_COLUMNS])
        self.assertEqual(scored["anomaly_detector"]["kind"], "federated_ae")
        self.assertEqual(int(scored["is_anomaly"].sum()), self.expected_flags)

    def test_falls_back_to_the_isolation_forest_baseline(self):
        missing = os.path.join(self.folder, "absent.json")
        with mock.patch.object(self.routes, "DEPLOYED_DETECTOR_PATH", missing):
            detector = self.routes.active_anomaly_detector()
            self.assertEqual(detector["kind"], "central_if")
            self.assertIn("central baseline", detector["name"])
        with open(self.pointer) as f:
            pointer = json.load(f)
        pointer["active"] = "central_if"
        with open(self.pointer, "w") as f:
            json.dump(pointer, f)
        with mock.patch.object(self.routes, "DEPLOYED_DETECTOR_PATH", self.pointer):
            self.assertEqual(self.routes.active_anomaly_detector()["kind"], "central_if")


if __name__ == "__main__":
    unittest.main()
