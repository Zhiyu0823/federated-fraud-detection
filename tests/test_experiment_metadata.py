"""
Tests for the System & Experiment Metadata section: the objective evaluation is
computed from the result files, is served only by /evaluation/metadata, and
objective wording stays out of every other dashboard page.

    python -m unittest tests.test_experiment_metadata -v
"""

import glob
import os
import re
import sys
import unittest
from unittest import mock

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from src.api import evaluation_routes as routes  # noqa: E402

GRADING_WORDS = re.compile(r"objective|target met|not met|partially achieved|\bfyp\b|target ≥|% target", re.IGNORECASE)


def scenario(f1_ok, fpr_ok, f1=0.8):
    return {"f1_target_all_seeds": f1_ok, "meets_fpr_target": fpr_ok,
            "official": {"federated": {"f1": {"mean": f1}}}}


class ObjectiveRuleTests(unittest.TestCase):
    def test_both_criteria_met(self):
        result = routes._objective_2([scenario(True, True), scenario(True, True)])
        self.assertEqual(result["overall"], "Achieved")

    def test_f1_only_is_partial(self):
        result = routes._objective_2([scenario(True, False, 0.75), scenario(True, True, 0.79)])
        self.assertEqual(result["f1_benchmark"]["status"], "Met")
        self.assertEqual(result["fpr_reference"]["status"], "Not met")
        self.assertEqual(result["fpr_reference"]["scenarios_reached"], 1)
        self.assertEqual(result["f1_benchmark"]["federated_f1_min"], 0.75)
        self.assertEqual(result["overall"], "Partially achieved")

    def test_neither_criterion_met(self):
        self.assertEqual(routes._objective_2([scenario(False, False)])["overall"], "Not achieved")

    def test_missing_payload_results_are_not_reported_as_verified(self):
        with mock.patch.object(routes, "OBJECTIVE_VALIDATION_PATH", "does_not_exist.csv"):
            self.assertEqual(routes._objective_3()["status"], "Not available")


class MetadataEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.noniid = routes.noniid()
        cls.metadata = routes.experiment_metadata()

    def test_objectives_are_not_in_the_overview_payload(self):
        self.assertNotIn("objectives", self.noniid)

    def test_values_follow_the_result_files(self):
        expected = routes._objective_2(self.noniid["scenarios"])
        self.assertEqual(self.metadata["objective_evaluation"]["objective_2"], expected)
        self.assertEqual(self.metadata["protocol"]["seeds"], self.noniid["seeds"])

    def test_run_ids_are_listed(self):
        run_ids = [r["run_id"] for r in self.metadata["protocol"]["run_ids"]]
        self.assertIn(self.noniid["run_id"], run_ids)

    def test_dissertation_note(self):
        self.assertIn("dissertation", self.metadata["note"])


class SecurityIndicatorSourceTests(unittest.TestCase):
    """The fields frontend/src/securityIndicators.js reads must stay in the API."""

    def test_security_status_fields(self):
        from src.api import phase1_routes

        status = phase1_routes.security_status()
        for field in ("tls_enabled", "certificates", "unauthorised_connection_test",
                      "client_authentication", "client_authentication_method", "client_authentication_test"):
            self.assertIn(field, status)
        self.assertIn("result", status["client_authentication_test"])

    def test_privacy_evidence_fields(self):
        evidence = routes.privacy()
        for field in ("raw_records_sent", "raw_records_basis", "payload_validation_logged",
                      "security_tests", "secure_aggregation", "secure_aggregation_in_official_runs"):
            self.assertIn(field, evidence)

    def test_reported_runs_do_not_claim_secure_aggregation(self):
        self.assertFalse(routes.privacy()["secure_aggregation_in_official_runs"])

    def test_secure_aggregation_usage_is_read_from_the_official_log(self):
        # Derived, not asserted: the server logs "PASS (masked)" for masked updates.
        import pandas as pd

        log = pd.read_csv(routes.COMMUNICATION_LOG_PATH)
        masked = bool(log["payload_check"].astype(str).str.contains("masked").any())
        state = routes.secure_aggregation_state()
        self.assertEqual(state["enabled_official_run"], masked)
        self.assertFalse(masked, "the official run is documented as plain FedAvg")
        self.assertEqual(state["label"], "Available (opt-in)")
        self.assertTrue(state["available"] and state["tested"])
        evidence = routes.privacy()
        for field in ("secure_aggregation_available", "secure_aggregation_tested",
                      "secure_aggregation_enabled_official_run", "secure_aggregation_official_run_basis"):
            self.assertIn(field, evidence)
        self.assertEqual(evidence["secure_aggregation_enabled_official_run"], masked)

    def test_privacy_page_reads_secure_aggregation_state_from_the_api(self):
        with open(os.path.join(ROOT, "frontend", "src", "pages", "PrivacySecurity.jsx"), encoding="utf-8") as f:
            page = f.read()
        self.assertIn("secure_aggregation_enabled_official_run", page)
        self.assertNotIn("opt-in)", page.replace("Available (opt-in)", ""))
        self.assertNotIn("signed updates", page)


class FrontendWordingTests(unittest.TestCase):
    def source(self, *parts):
        with open(os.path.join(ROOT, "frontend", "src", *parts), encoding="utf-8") as f:
            return f.read()

    def test_no_objective_wording_anywhere_in_the_dashboard(self):
        # Objective assessment belongs in the report, not the application.
        files = [path for pattern in ("*.jsx", "*.js")
                 for path in glob.glob(os.path.join(ROOT, "frontend", "src", "**", pattern), recursive=True)]
        self.assertGreater(len(files), 0)
        found = []
        for path in files:
            with open(path, encoding="utf-8") as f:
                found += [f"{os.path.basename(path)}: {m}" for m in GRADING_WORDS.findall(f.read())]
        self.assertEqual(found, [])

    def test_overview_uses_operational_wording(self):
        overview = self.source("pages", "Overview.jsx")
        charts = self.source("components", "FprReductionBars.jsx") + self.source("components", "F1DotPlot.jsx")
        # No research thresholds, seed lists or significance markers on the operational page.
        for text in ("benchmark", "reference", "targets", "seeds.join(\", \")}" + ")", "significant", "simulated",
                     "Primary evaluation", "Key takeaway"):
            self.assertNotIn(text, overview, text)
        for text in ("target", "significant", "*\" : \"\""):
            self.assertNotIn(text, charts, text)
        self.assertIn("Performance Summary", overview)
        self.assertIn("highlight", charts)

    def test_overview_security_row_shows_only_active_protections(self):
        indicators = self.source("securityIndicators.js")
        self.assertNotIn("secureAggregation", indicators)
        self.assertIn("Update authentication enabled", indicators)
        self.assertIn("Payload validation active", indicators)

    def test_metadata_section_is_closed_by_default(self):
        component = self.source("components", "ExperimentMetadata.jsx")
        self.assertIn("<details", component)
        self.assertNotRegex(component, r"<details[^>]*\bopen\b")
        self.assertIn("<ExperimentMetadata />", self.source("pages", "AuditLogs.jsx"))

    def test_round_metrics_are_labelled_as_training_telemetry(self):
        self.assertIn('MODEL_EVALUATED: "Training telemetry recorded"', self.source("components", "AuditLogTable.jsx"))

    def test_hmac_is_not_described_as_a_signature(self):
        from src.api import phase1_routes

        status = phase1_routes.security_status()
        text = f"{status['client_authentication_method']} {status['client_authentication_method_detail']}".lower()
        self.assertNotIn("sign", text)
        self.assertIn("hmac-sha256", text)
        self.assertNotIn("Client authentication<", self.source("pages", "PrivacySecurity.jsx"))


if __name__ == "__main__":
    unittest.main()
