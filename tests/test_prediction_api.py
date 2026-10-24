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

import pandas as pd
from fastapi import UploadFile
from fastapi.responses import JSONResponse

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from config.config import COMMON_TEST_PATH, FEATURE_COLUMNS, TARGET_COLUMN  # noqa: E402
from src.api import phase1_routes as routes  # noqa: E402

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
        self.assertIn("blank template", body["error"])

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
        self.assertIn("schema note", body["error"])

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


if __name__ == "__main__":
    unittest.main()
