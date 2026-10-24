"""
Live negative security tests: a real TLS Flower server, two honest banks
and one misbehaving bank (tests/attack_client.py), for 2 rounds each.

Every run writes to its own folder under logs/security_tests/<stamp>/
(EXPERIMENT_OUTPUT_ROOT), so the official logs are never touched. A summary
of every test - expected behaviour, observed outcome, evidence file - is
written to results/security_test_results.json, which the Privacy &
Security page reads.

    python -m unittest tests.test_security_integration -v
"""

import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from datetime import datetime, timezone

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from scripts.run_all_experiments import _wait_for_port  # noqa: E402

STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
TEST_ROOT = os.path.join(ROOT, "logs", "security_tests", STAMP)
SUMMARY_PATH = os.path.join(ROOT, "results", "security_test_results.json")
ROUNDS = 2
ATTACKER = "bank_c"
RESULTS = []


def _env(folder):
    env = {k: v for k, v in os.environ.items()
           if k not in ("EXP_SEED", "FL_SCENARIO", "FL_RUN_TAG", "CLASS_WEIGHT_MODE", "MODEL_FAMILY", "RUN_ID")}
    env.update({"EXPERIMENT_OUTPUT_ROOT": folder, "FL_NUM_ROUNDS": str(ROUNDS),
                "RUN_ID": f"security_test_{STAMP}", "PYTHONIOENCODING": "utf-8"})
    return env


def _prepare(name):
    folder = os.path.join(TEST_ROOT, name)
    os.makedirs(os.path.join(folder, "models"), exist_ok=True)
    shutil.copy(os.path.join(ROOT, "models", "shared_scaler.pkl"), os.path.join(folder, "models"))
    return folder


def _start(command, folder, log_name):
    log = open(os.path.join(folder, f"{log_name}.log"), "w", encoding="utf-8")
    process = subprocess.Popen([sys.executable, *command], cwd=ROOT, env=_env(folder),
                               stdout=log, stderr=subprocess.STDOUT)
    process.log = log
    return process


def _stop(processes, timeout=300):
    for process in processes:
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
        process.log.close()


def _federated_run(name, mode):
    """Server + honest bank_a/bank_b + attacking bank_c. Returns (folder, audit, comm)."""
    folder = _prepare(name)
    server = _start(["-m", "src.federated.flwr_server"], folder, "server")
    _wait_for_port(server)
    clients = [_start(["-m", "src.federated.flwr_customer", bank], folder, bank) for bank in ("bank_a", "bank_b")]
    clients.append(_start([os.path.join("tests", "attack_client.py"), ATTACKER, mode], folder, f"{ATTACKER}_{mode}"))
    _stop([server] + clients)
    audit = pd.read_csv(os.path.join(folder, "logs", "audit_log.csv"))
    comm = pd.read_csv(os.path.join(folder, "logs", "communication_log.csv"))
    return folder, audit, comm


def _record(name, attack, expected, passed, observed, evidence):
    RESULTS.append({
        "test": name, "attack": attack, "expected": expected, "passed": bool(passed),
        "observed": observed, "evidence": os.path.relpath(evidence, ROOT),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })


class SecurityIntegrationTests(unittest.TestCase):
    def _assert_rejected(self, name, mode, attack, reason_fragment, rejected_event):
        folder, audit, comm = _federated_run(name, mode)
        rejected = audit[(audit["event_type"] == "UPDATE_REJECTED")
                         & audit["details"].str.contains(f"client={ATTACKER}", regex=False)]
        reasons = rejected["details"].str.contains(reason_fragment, regex=False)
        accepted_from_attacker = comm[(comm["client_id"] == ATTACKER)
                                      & (comm["event_type"] == rejected_event.replace("_REJECTED", "_SENT"))]
        honest_accepted = comm[(comm["client_id"] != ATTACKER) & (comm["payload_check"] == "PASS")]
        completed = sorted(int(r) for r in audit.loc[audit["event_type"] == "MODEL_AGGREGATED", "round"].dropna().unique())

        passed = (len(rejected) == ROUNDS and bool(reasons.all()) and accepted_from_attacker.empty
                  and not honest_accepted.empty and completed == list(range(1, ROUNDS + 1)))
        _record(
            name, attack,
            f"every {ATTACKER} payload rejected ({reason_fragment}); training continues with the honest banks",
            passed,
            f"{len(rejected)}/{ROUNDS} rounds rejected, attacker payloads accepted: {len(accepted_from_attacker)}, "
            f"rounds completed: {completed}",
            os.path.join(folder, "logs", "audit_log.csv"),
        )
        self.assertTrue(passed, RESULTS[-1]["observed"])

    def test_wrong_signing_key_is_rejected(self):
        self._assert_rejected("wrong_key", "wrong_key", "Update signed with another key",
                              "signature verification failed", "MODEL_UPDATE_REJECTED")

    def test_transaction_field_in_update_is_rejected(self):
        self._assert_rejected("extra_metric", "extra_metric", "Transaction value added to update metrics",
                              "unexpected metric fields", "MODEL_UPDATE_REJECTED")

    def test_raw_rows_as_extra_array_are_rejected(self):
        self._assert_rejected("extra_array", "extra_array", "Raw transaction rows appended to parameters",
                              "parameter arrays", "MODEL_UPDATE_REJECTED")

    def test_oversized_update_is_rejected(self):
        self._assert_rejected("oversized_update", "oversized_update", "Parameters scaled x1000",
                              "exceeds limit", "MODEL_UPDATE_REJECTED")

    def test_transaction_values_in_evaluation_are_rejected(self):
        self._assert_rejected("leaky_evaluation", "leaky_evaluation", "Transaction amounts in evaluation metrics",
                              "unexpected metric fields", "EVALUATION_METRICS_REJECTED")

    def test_connection_without_tls_is_refused(self):
        folder = _prepare("no_tls")
        server = _start(["-m", "src.federated.flwr_server"], folder, "server")
        _wait_for_port(server)
        attacker = _start([os.path.join("tests", "attack_client.py"), ATTACKER, "no_tls"], folder, f"{ATTACKER}_no_tls")
        started = time.time()
        try:
            attacker.wait(timeout=120)
        except subprocess.TimeoutExpired:
            attacker.kill()
        attacker.log.close()
        server.kill()
        server.log.close()

        audit = pd.read_csv(os.path.join(folder, "logs", "audit_log.csv"))
        trained = audit[audit["event_type"] == "CLIENT_TRAINING_COMPLETED"]
        with open(os.path.join(folder, f"{ATTACKER}_no_tls.log"), encoding="utf-8") as f:
            output = f.read()
        refused = "UNAVAILABLE" in output or attacker.returncode not in (0, None)
        passed = trained.empty and refused
        _record(
            "no_tls", "Plain (non-TLS) connection to the TLS server", "connection refused; no update accepted",
            passed,
            f"client exit code {attacker.returncode} after {time.time() - started:.0f}s, "
            f"transport error reported: {'UNAVAILABLE' in output}, updates accepted: {len(trained)}",
            os.path.join(folder, f"{ATTACKER}_no_tls.log"),
        )
        self.assertTrue(passed, RESULTS[-1]["observed"])


def tearDownModule():
    os.makedirs(os.path.dirname(SUMMARY_PATH), exist_ok=True)
    with open(SUMMARY_PATH, "w") as f:
        json.dump({
            "run": f"security_test_{STAMP}",
            "rounds_per_test": ROUNDS,
            "all_passed": all(r["passed"] for r in RESULTS) and len(RESULTS) > 0,
            "tests": RESULTS,
        }, f, indent=2)


if __name__ == "__main__":
    unittest.main()
