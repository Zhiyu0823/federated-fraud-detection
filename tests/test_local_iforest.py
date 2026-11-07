"""
Local (per-bank) Isolation Forest anomaly detector (post-hoc design change,
results/anomaly_local_if/PLAN.md): label isolation, own-bank training,
training-only cutoffs, the API's per-bank model and the deployed detector.

    python -m unittest tests.test_local_iforest
"""

import asyncio
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from fastapi import UploadFile
from sklearn.pipeline import Pipeline

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from config.config import AE_TARGET_FLAG_RATE, BANK_NAMES, COMMON_TEST_PATH, FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402
from src.api import phase1_routes as routes  # noqa: E402
from src.experiments import anomaly_local_if_experiment as experiment  # noqa: E402
from src.experiments.anomaly_ae_experiment import ISOLATION_FOREST_PATH, sha256  # noqa: E402
from src.models import train_local_iforest as lif  # noqa: E402
from src.preprocessing.preprocessing import load_scaler  # noqa: E402

DEPLOY_DIR = os.path.join("data", "dataset1", "scenarios_multiseed", "seed_42", "iid")


def load_manifest():
    with open(lif.MANIFEST_PATH) as f:
        return json.load(f)


def latest_run_dir():
    with open(os.path.join(experiment.OUT_ROOT, "latest.json")) as f:
        return json.load(f)["run_dir"]


class TrainingIsolationTests(unittest.TestCase):
    def test_class_column_never_reaches_training(self):
        frame = pd.read_csv(os.path.join(DEPLOY_DIR, "bank_a_train.csv"), nrows=400)
        self.assertIn(TARGET_COLUMN, frame.columns)
        fitted_columns = []
        real_fit = Pipeline.fit

        def spy_fit(pipeline, X, *args, **kwargs):
            fitted_columns.append(list(X.columns))
            return real_fit(pipeline, X, *args, **kwargs)

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bank_a_train.csv")
            frame.to_csv(path, index=False)
            with mock.patch("src.models.train_local_iforest.pd.read_csv", wraps=pd.read_csv) as read, \
                    mock.patch.object(Pipeline, "fit", spy_fit):
                _, info = lif.train_bank(path, load_scaler(lif.SCALER_PATH), 42)
        self.assertEqual(read.call_count, 1)
        self.assertEqual(read.call_args.args[0], path)
        self.assertEqual(list(read.call_args.kwargs["usecols"]), FEATURE_COLUMNS)
        self.assertEqual(fitted_columns, [FEATURE_COLUMNS])
        self.assertEqual(info["training_rows"], 400)

    def test_every_model_was_trained_on_its_own_bank_file(self):
        manifest = load_manifest()
        self.assertEqual(len(manifest["models"]), 45)
        self.assertEqual({(e["seed"], e["mode"], e["bank"]) for e in manifest["models"]},
                         {(s, m, b) for s in (42, 43, 44) for m in experiment.SHORT for b in BANK_NAMES})
        for entry in manifest["models"]:
            expected = lif.bank_train_path(entry["seed"], entry["mode"], entry["bank"]).replace("\\", "/")
            self.assertEqual(entry["training_file"], expected)
            self.assertEqual(sha256(expected), entry["training_file_sha256"], expected)
            self.assertEqual(sha256(entry["model"]), entry["model_sha256"], entry["model"])
            self.assertEqual(entry["random_state"], entry["seed"])

    def test_deployed_models_saw_exactly_their_bank_rows(self):
        for entry in load_manifest()["models"]:
            if (entry["seed"], entry["mode"]) != (42, "iid"):
                continue
            with open(entry["training_file"]) as f:
                rows = sum(1 for _ in f) - 1
            self.assertEqual(entry["training_rows"], rows)
            self.assertEqual(joblib.load(entry["model"]).named_steps["isolation_forest"].n_features_in_,
                             len(FEATURE_COLUMNS))


class CutoffTests(unittest.TestCase):
    def test_budget_cutoff_is_the_training_score_quantile(self):
        scores = np.random.default_rng(1).normal(size=20000)
        cutoff = lif.budget_cutoff(scores, AE_TARGET_FLAG_RATE)
        self.assertEqual(cutoff, float(np.quantile(scores, 1 - AE_TARGET_FLAG_RATE)))
        self.assertAlmostEqual(float(np.mean(scores > cutoff)), AE_TARGET_FLAG_RATE, delta=1 / len(scores))

    def test_cutoff_comes_from_the_banks_own_training_rows(self):
        frame = pd.read_csv(os.path.join(DEPLOY_DIR, "bank_b_train.csv"), nrows=2000)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "bank_b_train.csv")
            frame.to_csv(path, index=False)
            with mock.patch("src.models.train_local_iforest.pd.read_csv", wraps=pd.read_csv) as read:
                model, info = lif.train_bank(path, load_scaler(lif.SCALER_PATH), 7)
        self.assertEqual([c.args[0] for c in read.call_args_list], [path])
        expected = lif.budget_cutoff(lif.anomaly_scores(model, frame[FEATURE_COLUMNS]))
        self.assertAlmostEqual(info["budget_cutoff"], expected, places=12)

    def test_evaluation_uses_the_cutoffs_stored_at_training_time(self):
        manifest = load_manifest()
        run_dir = latest_run_dir()
        for entry in manifest["models"]:
            with open(os.path.join(run_dir, f"seed_{entry['seed']}", entry["scenario"], "inputs.json")) as f:
                inputs = json.load(f)
            self.assertEqual(inputs["budget_cutoffs"][entry["bank"]], entry["budget_cutoff"])
            self.assertEqual(inputs["budget_cutoffs"]["central_if"], manifest["central_if"]["budget_cutoff"])


def upload(df, bank):
    data = df.to_csv(index=False).encode()
    file = UploadFile(file=io.BytesIO(data), filename="upload.csv", size=len(data))
    return asyncio.run(routes.predict_batch(file=file, format="json", mode="prediction", bank=bank))


class ApiBankModelTests(unittest.TestCase):
    """A temporary deployment with three deliberately different bank models."""

    def setUp(self):
        self.folder = tempfile.mkdtemp(prefix="local_if_api_")
        self.test = pd.read_csv(COMMON_TEST_PATH, nrows=300)
        scaler = load_scaler(lif.SCALER_PATH)
        self.models, models, slices = {}, {}, {}
        for i, bank in enumerate(BANK_NAMES):
            rows = pd.read_csv(os.path.join(DEPLOY_DIR, f"{bank}_train.csv"), nrows=1500, skiprows=range(1, 1 + 4000 * i))
            model = lif.build_pipeline(scaler, random_state=i).fit(rows[FEATURE_COLUMNS])
            path = os.path.join(self.folder, f"{bank}_iforest.pkl")
            joblib.dump(model, path)
            self.models[bank] = model
            models[bank] = {"model": path, "model_sha256": sha256(path), "training_rows": 1500}
            slices[bank] = os.path.join(self.folder, f"{bank}_slice.csv")
            pd.DataFrame({"Actual Class": self.test[TARGET_COLUMN], "Local IF Score": lif.anomaly_scores(model, self.test),
                          "Central IF Score": np.zeros(len(self.test)), "Classifier Flag": 0}).to_csv(slices[bank], index=False)
        metrics = {"pr_auc": 0.1, "roc_auc": 0.9, "critical_precision": None, "flag_rate": 0.04, "recall": 0.8,
                   "false_positive_rate": 0.04, "rows": 300, "frauds": 1}
        self.pointer = os.path.join(self.folder, "deployed_detector.json")
        with open(self.pointer, "w") as f:
            json.dump({"active": "local_if", "run_id": "test", "partition": "official IID partition (seed 42)",
                       "threshold": 0.0, "threshold_method": "built-in", "bank_models": models, "bank_slices": slices,
                       "bank_comparison": {b: {"Local IF": metrics, "Central IF": metrics} for b in BANK_NAMES}}, f)
        self.patch = mock.patch.object(routes, "DEPLOYED_DETECTOR_PATH", self.pointer)
        self.patch.start()

    def tearDown(self):
        self.patch.stop()
        shutil.rmtree(self.folder, ignore_errors=True)

    def test_scoring_uses_the_requested_banks_model(self):
        features = self.test[FEATURE_COLUMNS]
        scores = {}
        for bank in BANK_NAMES:
            scored = routes._score_features(features, bank)
            scores[bank] = scored["anomaly_scores"]
            np.testing.assert_allclose(scores[bank], lif.anomaly_scores(self.models[bank], features))
            np.testing.assert_array_equal(scored["is_anomaly"], self.models[bank].predict(features) == -1)
            self.assertEqual(scored["anomaly_detector"]["kind"], "local_if")
            self.assertEqual(scored["anomaly_detector"]["model_bank"], bank)
        self.assertFalse(np.allclose(scores["bank_a"], scores["bank_b"]))

    def test_endpoints_report_the_bank_and_training(self):
        detector = routes.anomaly_detector(bank="bank_b")
        self.assertEqual(detector["model_bank"], "bank_b")
        self.assertIn("Trained locally at Bank B", detector["training"])
        self.assertIn("no data or model shared", detector["training"])
        demo = routes.predict_test_transaction(kind="random", bank="bank_c")
        self.assertEqual(demo["scored_as"], "bank_c")
        self.assertEqual(demo["anomaly_detector"]["model_bank"], "bank_c")
        body = upload(self.test[FEATURE_COLUMNS].head(20), "bank_b")
        self.assertEqual(body["scored_as"], "bank_b")
        self.assertEqual(body["anomaly_detector"]["model_bank"], "bank_b")

    def test_scores_endpoint_returns_the_banks_slice_and_comparison(self):
        response = routes.anomaly_scores(bank="bank_c")
        expected = lif.anomaly_scores(self.models["bank_c"], self.test)
        np.testing.assert_allclose(response["scores"], np.round(expected, 6), atol=1e-6)
        self.assertEqual(response["detector"]["model_bank"], "bank_c")
        self.assertEqual([r["role"] for r in response["comparison"]], ["deployed", "central baseline"])
        json.dumps(response, allow_nan=False)

    def test_missing_bank_model_falls_back_to_the_central_baseline(self):
        os.remove(os.path.join(self.folder, "bank_a_iforest.pkl"))
        detector = routes.active_anomaly_detector("bank_a")
        self.assertEqual(detector["kind"], "central_if")
        self.assertEqual(detector["model"], ISOLATION_FOREST_PATH)
        self.assertEqual(routes.active_anomaly_detector("bank_b")["kind"], "local_if")


class DeployedDetectorTests(unittest.TestCase):
    def setUp(self):
        with open(routes.DEPLOYED_DETECTOR_PATH) as f:
            self.pointer = json.load(f)
        with open(os.path.join(latest_run_dir(), "run_manifest.json")) as f:
            self.manifest = json.load(f)

    def test_api_uses_the_detector_in_deployed_detector_json(self):
        entries = {e["bank"]: e for e in load_manifest()["models"] if (e["seed"], e["mode"]) == (42, "iid")}
        for bank in BANK_NAMES:
            detector = routes.active_anomaly_detector(bank)
            if self.pointer["active"] == "local_if":
                deployed = self.pointer["bank_models"][bank]
                self.assertEqual(detector["kind"], "local_if")
                self.assertEqual(detector["model"], deployed["model"])
                self.assertEqual(sha256(detector["model"]), deployed["model_sha256"])
                self.assertEqual(deployed["model_sha256"], entries[bank]["model_sha256"])
            else:
                self.assertEqual(detector["kind"], "central_if")
                self.assertEqual(detector["model"], ISOLATION_FOREST_PATH)

    def test_decision_follows_the_pre_registered_rule(self):
        boot = pd.read_csv(os.path.join(latest_run_dir(), "summary", "bootstrap_results.csv"))
        recomputed = json.loads(json.dumps(experiment.deployment_decision(boot, self.manifest["seeds"])))
        self.assertEqual(recomputed, self.pointer["decision"])
        self.assertEqual(self.pointer["run_id"], self.manifest["run_id"])
        self.assertEqual(self.pointer["active"] == "local_if", recomputed["deploy_local_if"])

    def test_autoencoder_note_follows_the_deployment_pointer(self):
        from src.api import evaluation_routes

        note = evaluation_routes.anomaly_detection()["deployment_note"]
        self.assertEqual(note["deployed_kind"], self.pointer["active"])
        self.assertEqual(note["deployed_detector"], self.pointer["detector"])
        self.assertEqual(note["autoencoder_deployed"], self.pointer["previous_evaluation"]["deployed"])
        self.assertGreater(note["non_iid_runs"], 0)

        changed = {**self.pointer, "active": "central_if", "detector": "Isolation Forest (central baseline)"}
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "deployed_detector.json")
            with open(path, "w") as f:
                json.dump(changed, f)
            with mock.patch.object(routes, "DEPLOYED_DETECTOR_PATH", path):
                self.assertEqual(evaluation_routes.anomaly_detection()["deployment_note"]["deployed_kind"], "central_if")
            missing = os.path.join(folder, "absent.json")
            with mock.patch.object(routes, "DEPLOYED_DETECTOR_PATH", missing):
                self.assertIsNone(evaluation_routes.anomaly_detection()["deployment_note"]["autoencoder_deployed"])

    def test_protected_files_unchanged_and_classifier_reproducible(self):
        self.assertTrue(self.manifest["integrity"]["pass"], self.manifest["integrity"]["changed"])
        with open(os.path.join(latest_run_dir(), "reproducibility_check.json")) as f:
            check = json.load(f)
        self.assertTrue(check["passed"], check)
        self.assertEqual(check["protected_files"]["changed"], [])


if __name__ == "__main__":
    unittest.main()
