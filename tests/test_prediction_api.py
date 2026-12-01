"""
API tests for batch-prediction upload validation and the blank template
(src/api/phase1_routes.py). Calls the route functions directly with real
uploads, so no HTTP client package is needed.

    python -m unittest tests.test_prediction_api -v
"""

import asyncio
import io
import json
import os
import sys
import unittest

import joblib
import numpy as np
import pandas as pd
from fastapi import UploadFile
from fastapi.responses import JSONResponse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from config.config import COMMON_TEST_PATH, FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402
from src.api import phase1_routes as routes  # noqa: E402
from src.preprocessing.preprocessing import load_scaler, transform  # noqa: E402

# The exact files the API loads.
FEDERATED_MODEL_PATH = routes.FEDERATED_MODEL_PATH
SHARED_SCALER_PATH = routes.SHARED_SCALER_PATH

SAMPLE = pd.read_csv(COMMON_TEST_PATH, nrows=8)


def upload(df, mode="prediction"):
    """POST a DataFrame as CSV; returns (status_code, body dict)."""
    data = df.to_csv(index=False).encode()
    file = UploadFile(file=io.BytesIO(data), filename="upload.csv", size=len(data))
    response = asyncio.run(routes.predict_batch(file=file, format="json", mode=mode))
    if isinstance(response, JSONResponse):
        return response.status_code, json.loads(response.body)
    return 200, response


class ValidUploadTests(unittest.TestCase):
    def test_prediction_mode_scores_every_row(self):
        status, body = upload(SAMPLE.drop(columns=[TARGET_COLUMN]))
        self.assertEqual(status, 200)
        self.assertEqual(body["rows_scored"], len(SAMPLE))

    def test_evaluation_mode_returns_outcomes(self):
        status, body = upload(SAMPLE, mode="evaluation")
        self.assertEqual(status, 200)
        self.assertEqual(body["evaluation"]["actual_fraud"], int(SAMPLE[TARGET_COLUMN].sum()))

    def test_extra_columns_are_ignored_when_features_are_present(self):
        status, _ = upload(SAMPLE.assign(merchant="shop", transaction_id="T1"))
        self.assertEqual(status, 200)


class MissingColumnTests(unittest.TestCase):
    def test_missing_columns_are_listed_with_template_hint(self):
        status, body = upload(SAMPLE.drop(columns=["V3", "Amount"]))
        self.assertEqual(status, 422)
        self.assertIn("Missing required columns: V3, Amount", body["error"])
        self.assertIn('"Download template"', body["error"])
        self.assertEqual(body["error_title"], "Missing required columns")
        self.assertEqual(body["error_summary"], "Missing: V3, Amount.")

    def test_raw_transaction_fields_are_explained(self):
        raw = pd.DataFrame({
            "trans_date": ["2020-01-01"], "merchant": ["shop"], "category": ["grocery"],
            "amt": [12.5], "city": ["Kuala Lumpur"], "type": ["TRANSFER"],
        })
        status, body = upload(raw)
        self.assertEqual(status, 422)
        self.assertIn("raw transaction data", body["error"])
        self.assertIn("merchant", body["error"])
        self.assertIn("not supported", body["error"])
        self.assertIn('"Input requirements" below the upload box', body["error"])
        self.assertEqual(body["error_title"], "Unsupported transaction format")

    def test_balance_style_columns_count_as_raw(self):
        status, body = upload(pd.DataFrame({"oldbalanceOrg": [1.0], "newbalanceOrig": [0.0], "step": [1]}))
        self.assertEqual(status, 422)
        self.assertIn("raw transaction data", body["error"])


class ValueTests(unittest.TestCase):
    def test_non_numeric_and_blank_values_name_column_and_rows(self):
        df = SAMPLE.copy().astype({"V5": object, "Amount": object})
        df.loc[1, "V5"] = "abc"
        df.loc[3, "V5"] = None
        df.loc[0, "Amount"] = "n/a"
        status, body = upload(df)
        self.assertEqual(status, 422)
        self.assertIn("V5 (rows 2, 4)", body["error"])
        self.assertIn("Amount (rows 1)", body["error"])

    def test_only_first_five_rows_are_listed(self):
        df = SAMPLE.copy().astype({"V7": object})
        df["V7"] = "bad"
        status, body = upload(df)
        self.assertEqual(status, 422)
        self.assertIn(f"V7 (rows 1, 2, 3, 4, 5 and {len(SAMPLE) - 5} more)", body["error"])


class EvaluationLabelTests(unittest.TestCase):
    def test_missing_class_points_to_prediction_mode(self):
        status, body = upload(SAMPLE.drop(columns=[TARGET_COLUMN]), mode="evaluation")
        self.assertEqual(status, 422)
        self.assertIn(f"needs a {TARGET_COLUMN} column", body["error"])
        self.assertIn("Prediction Mode", body["error"])

    def test_invalid_class_values_list_rows(self):
        df = SAMPLE.copy().astype({TARGET_COLUMN: object})
        df.loc[0, TARGET_COLUMN] = 2
        df.loc[2, TARGET_COLUMN] = None
        df.loc[5, TARGET_COLUMN] = "fraud"
        status, body = upload(df, mode="evaluation")
        self.assertEqual(status, 422)
        self.assertIn("rows 1, 3, 6", body["error"])

    def test_class_is_ignored_in_prediction_mode(self):
        df = SAMPLE.copy().astype({TARGET_COLUMN: object})
        df.loc[0, TARGET_COLUMN] = "unknown"
        status, _ = upload(df, mode="prediction")
        self.assertEqual(status, 200)


class TemplateTests(unittest.TestCase):
    def header(self, mode):
        return routes.predict_template(mode=mode).body.decode().strip().split(",")

    def test_prediction_template_matches_model_columns(self):
        self.assertEqual(self.header("prediction"), ["transaction_id", *FEATURE_COLUMNS])

    def test_evaluation_template_adds_class(self):
        self.assertEqual(self.header("evaluation"), ["transaction_id", *FEATURE_COLUMNS, TARGET_COLUMN])

    def test_template_is_header_only(self):
        body = routes.predict_template(mode="prediction").body.decode()
        self.assertEqual(body.count("\n"), 1)


class ExplanationTests(unittest.TestCase):
    """The explanation rows (intercept, features) add up to the model's own score."""

    def test_intercept_plus_all_contributions_is_the_decision_function(self):
        model = joblib.load(FEDERATED_MODEL_PATH)
        X, _ = transform(SAMPLE, load_scaler(SHARED_SCALER_PATH))
        rebuilt = model.intercept_[0] + (X.astype(np.float64) * model.coef_.ravel()).sum(axis=1)
        np.testing.assert_allclose(rebuilt, model.decision_function(X), rtol=0, atol=1e-6)

    def test_demo_rows_sum_to_the_score_of_the_shown_transaction(self):
        model = joblib.load(FEDERATED_MODEL_PATH)
        test = pd.read_csv(COMMON_TEST_PATH)
        for kind in ("fraud", "legitimate", "random"):
            demo = routes.predict_test_transaction(kind=kind, bank="bank_a")
            e = demo["explanation"]
            self.assertEqual(e["intercept"], round(float(model.intercept_[0]), 6))
            rows = e["intercept"] + sum(f["contribution"] for f in e["top_features"]) + e["other_features_contribution"]
            self.assertAlmostEqual(rows, e["log_odds"], delta=1e-5)
            row = test.iloc[[int(demo["transaction_id"].split("-")[1]) - 1]]
            X, _ = transform(row, load_scaler(SHARED_SCALER_PATH))
            self.assertAlmostEqual(e["log_odds"], float(model.decision_function(X)[0]), delta=1e-5)
            self.assertEqual(len(e["top_features"]) + e["other_feature_count"], len(FEATURE_COLUMNS))


class ConfiguredFeatureTests(unittest.TestCase):
    """Features are defined once (DATASET in config/config.py) and checked at startup."""

    def test_schema_endpoint_matches_the_config(self):
        from config.config import DATASET

        schema = routes.dataset_schema()
        self.assertEqual(schema["feature_columns"], FEATURE_COLUMNS)
        self.assertEqual(schema["target_column"], TARGET_COLUMN)
        self.assertEqual(sum(g["column_count"] for g in schema["groups"]), len(FEATURE_COLUMNS))
        self.assertEqual(FEATURE_COLUMNS, [c for g in DATASET["feature_groups"] for c in g["columns"]])

    def test_engineering_applies_the_configured_transforms_in_order(self):
        from config.config import DATASET
        from src.preprocessing.preprocessing import TRANSFORMS, engineer_features

        expected = SAMPLE.copy()
        for step in DATASET["transforms"]:
            expected[step["column"]] = TRANSFORMS[step["op"]](expected[step["column"]], step.get("value"))
        pd.testing.assert_frame_equal(engineer_features(SAMPLE), expected)

    def test_startup_check_flags_a_feature_count_mismatch(self):
        from unittest import mock

        self.assertEqual(routes.model_feature_mismatches(), [])
        with mock.patch.object(routes, "FEATURE_COLUMNS", FEATURE_COLUMNS[:-1]):
            problems = routes.model_feature_mismatches()
        self.assertTrue(any("federated model" in p and str(len(FEATURE_COLUMNS)) in p for p in problems), problems)

    def test_api_refuses_to_start_on_a_mismatch(self):
        import importlib
        from unittest import mock

        import src.api.main as main

        with mock.patch.object(routes, "model_feature_mismatches", return_value=["federated model was fitted on 29 features"]):
            with self.assertRaises(RuntimeError):
                importlib.reload(main)
        importlib.reload(main)


if __name__ == "__main__":
    unittest.main()
