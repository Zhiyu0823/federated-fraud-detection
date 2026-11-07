"""
Secure aggregation tests (src/utils/secure_aggregation.py).

Unit tests check the masking arithmetic; the live test trains the official
configuration for 2 rounds with and without SECURE_AGGREGATION=1 (real TLS
server, three bank processes) and checks that both produce the same global
model. Evidence is written to results/secure_aggregation_test.json, which
the Privacy & Security page reads.

    python -m unittest tests.test_secure_aggregation -v
"""

import itertools
import json
import os
import secrets
import shutil
import subprocess
import sys
import unittest
from datetime import datetime, timezone

import joblib
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from config.config import BANK_NAMES, FEATURE_COLUMNS, MAX_UPDATE_DELTA_NORM  # noqa: E402

N = len(FEATURE_COLUMNS)  # model input features
from scripts.run_all_experiments import _wait_for_port  # noqa: E402
from src.federated.payload_validation import check_update_size, validate_fit_payload  # noqa: E402
from src.utils import secure_aggregation as sa  # noqa: E402

STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
EVIDENCE_PATH = os.path.join(ROOT, "results", "secure_aggregation_test.json")
COUNTS = {"bank_a": 36884, "bank_b": 92210, "bank_c": 55327}
EVIDENCE = {}


def pair_secrets():
    keys = {sa.pair_key(a, b): secrets.token_bytes(32) for a, b in itertools.combinations(BANK_NAMES, 2)}
    return {bank: {k: v for k, v in keys.items() if bank in k.split("|")} for bank in BANK_NAMES}


def updates(seed=0):
    rng = np.random.default_rng(seed)
    return {b: [rng.normal(0, 3, (1, N)), rng.normal(0, 1, (1,))] for b in BANK_NAMES}


def fedavg(ups):
    total = sum(COUNTS.values())
    return [sum(ups[b][i] * COUNTS[b] for b in BANK_NAMES) / total for i in range(2)]


class MaskingTests(unittest.TestCase):
    def setUp(self):
        self.keys = pair_secrets()
        self.ups = updates()

    def masked(self, server_round=3, banks=BANK_NAMES):
        return [sa.mask_update(b, BANK_NAMES, self.ups[b], COUNTS[b], self.keys[b], server_round) for b in banks]

    def test_unmasked_sum_equals_fedavg_weighted_average(self):
        result = sa.unmask_average(self.masked(), sum(COUNTS.values()))
        error = max(float(np.abs(a - r).max()) for a, r in zip(result, fedavg(self.ups)))
        EVIDENCE["unit_max_error_vs_fedavg"] = error
        self.assertLess(error, 1e-9)

    def test_single_masked_update_reveals_nothing_useful(self):
        # Decoded on its own, a masked update is noise on the scale of 2^63 / 2^24,
        # unrelated to the bank's real weighted update.
        alone = sa.decode(self.masked()[0])[0].ravel()
        truth = (self.ups["bank_a"][0] * COUNTS["bank_a"]).ravel()
        self.assertGreater(np.abs(alone).min(), 1e6 * np.abs(truth).max() / 1e6)
        self.assertLess(abs(np.corrcoef(alone, truth)[0, 1]), 0.6)

    def test_missing_bank_leaves_masks_uncancelled(self):
        partial = sa.unmask_average(self.masked(banks=BANK_NAMES[:2]), COUNTS["bank_a"] + COUNTS["bank_b"])
        self.assertGreater(float(np.abs(partial[0]).max()), 1e3)

    def test_masks_change_every_round(self):
        a3 = self.masked(server_round=3)[0][0]
        a4 = sa.mask_update("bank_a", BANK_NAMES, self.ups["bank_a"], COUNTS["bank_a"], self.keys["bank_a"], 4)[0]
        self.assertFalse(np.array_equal(a3, a4))

    def test_masked_payload_validation(self):
        shapes = [(1, N), (1,)]
        meta = {"client_id": "bank_a", "auth_tag": "00"}
        self.assertIsNone(validate_fit_payload(self.masked()[0], 10, meta, shapes, None, masked=True))
        self.assertIn("not a masked", validate_fit_payload(self.ups["bank_a"], 10, meta, shapes, None, masked=True))


class ClippingTests(unittest.TestCase):
    """Bank-side clipping before masking (secure_aggregation.clip_update)."""

    GLOBAL = [np.zeros((1, N)), np.zeros(1)]

    @staticmethod
    def norm(params, reference):
        return float(np.sqrt(sum(((np.asarray(p) - np.asarray(r)) ** 2).sum() for p, r in zip(params, reference))))

    def test_normal_update_is_unchanged(self):
        normal = [np.full((1, N), 0.1), np.full(1, 0.1)]
        out, norm = sa.clip_update(normal, self.GLOBAL, MAX_UPDATE_DELTA_NORM)
        self.assertLess(norm, MAX_UPDATE_DELTA_NORM)
        for a, b in zip(out, normal):
            np.testing.assert_array_equal(a, b)

    def test_oversized_update_is_clipped_to_the_bound(self):
        faulty = [np.full((1, N), 1000.0), np.full(1, 1000.0)]
        out, norm = sa.clip_update(faulty, self.GLOBAL, MAX_UPDATE_DELTA_NORM)
        self.assertGreater(norm, MAX_UPDATE_DELTA_NORM)
        self.assertAlmostEqual(self.norm(out, self.GLOBAL), MAX_UPDATE_DELTA_NORM, places=6)

    def test_clipping_keeps_a_faulty_bank_from_breaking_the_round(self):
        # One bank's update blows up 1000x. Without clipping the unmasked
        # aggregate fails the server's size check and the round is lost; with
        # bank-side clipping the aggregate stays within the bound.
        keys = pair_secrets()
        ups = {b: [np.full((1, N), 0.05), np.full(1, 0.05)] for b in BANK_NAMES}
        ups["bank_b"] = [a * 1000 for a in ups["bank_b"]]
        total = sum(COUNTS.values())

        def aggregate(clip):
            sent = {b: sa.clip_update(u, self.GLOBAL, MAX_UPDATE_DELTA_NORM)[0] if clip else u for b, u in ups.items()}
            masked = [sa.mask_update(b, BANK_NAMES, sent[b], COUNTS[b], keys[b], 2) for b in BANK_NAMES]
            return sa.unmask_average(masked, total)

        self.assertIsNotNone(check_update_size(aggregate(clip=False), self.GLOBAL))
        self.assertIsNone(check_update_size(aggregate(clip=True), self.GLOBAL))


class DiffieHellmanTests(unittest.TestCase):
    """Pair secrets agreed by X25519 + HKDF (no central key file)."""

    def setUp(self):
        from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
        from cryptography.hazmat.primitives import serialization

        self.private = {b: X25519PrivateKey.generate() for b in BANK_NAMES}
        self.public = {b: k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
                       for b, k in self.private.items()}

    def secret(self, own, other, private=None):
        return sa.derive_pair_secret(private or self.private[own], self.public[other], own, other)

    def test_both_sides_of_a_pair_derive_the_same_secret(self):
        for a, b in itertools.combinations(BANK_NAMES, 2):
            self.assertEqual(self.secret(a, b), self.secret(b, a))

    def test_pairs_get_different_secrets(self):
        secrets_ = {self.secret(a, b) for a, b in itertools.combinations(BANK_NAMES, 2)}
        self.assertEqual(len(secrets_), 3)

    def test_third_bank_cannot_derive_another_pairs_secret(self):
        # bank_c holds only its own private key and the public keys: whatever it
        # combines, it cannot reproduce the bank_a|bank_b secret.
        target = self.secret("bank_a", "bank_b")
        attempts = [sa.derive_pair_secret(self.private["bank_c"], self.public[x], "bank_a", "bank_b")
                    for x in ("bank_a", "bank_b")]
        self.assertNotIn(target, attempts)

    def test_masks_from_agreed_secrets_cancel(self):
        own = {b: {sa.pair_key(b, o): self.secret(b, o) for o in BANK_NAMES if o != b} for b in BANK_NAMES}
        ups = updates(1)
        masked = [sa.mask_update(b, BANK_NAMES, ups[b], COUNTS[b], own[b], 7) for b in BANK_NAMES]
        result = sa.unmask_average(masked, sum(COUNTS.values()))
        error = max(float(np.abs(a - r).max()) for a, r in zip(result, fedavg(ups)))
        EVIDENCE["dh_unit_max_error_vs_fedavg"] = error
        self.assertLess(error, 1e-9)

    def test_installed_keys_agree_and_stay_private(self):
        # The deployed key files (scripts/generate_dh_keys.py): each bank derives
        # only its own two pairs, and both ends of every pair agree.
        loaded = {b: sa.load_pairwise_keys(b) for b in BANK_NAMES}
        for bank, keys in loaded.items():
            self.assertEqual(set(keys), {sa.pair_key(bank, o) for o in BANK_NAMES if o != bank})
        for a, b in itertools.combinations(BANK_NAMES, 2):
            self.assertEqual(loaded[a][sa.pair_key(a, b)], loaded[b][sa.pair_key(a, b)])


# ------------------------------------------------------------------
# Live: 2 rounds with and without secure aggregation
# ------------------------------------------------------------------

def _federated_run(folder, secure):
    os.makedirs(os.path.join(folder, "models"), exist_ok=True)
    shutil.copy(os.path.join(ROOT, "models", "shared_scaler.pkl"), os.path.join(folder, "models"))
    env = {k: v for k, v in os.environ.items()
           if k not in ("EXP_SEED", "FL_SCENARIO", "FL_RUN_TAG", "CLASS_WEIGHT_MODE", "MODEL_FAMILY", "FL_STRATEGY", "RUN_ID")}
    env.update({"EXPERIMENT_OUTPUT_ROOT": folder, "FL_NUM_ROUNDS": "2", "PYTHONIOENCODING": "utf-8",
                "SECURE_AGGREGATION": "1" if secure else "0", "RUN_ID": f"secagg_test_{STAMP}"})
    logs = [open(os.path.join(folder, f"{name}.log"), "w", encoding="utf-8") for name in ["server", *BANK_NAMES]]
    server = subprocess.Popen([sys.executable, "-m", "src.federated.flwr_server"], cwd=ROOT, env=env,
                              stdout=logs[0], stderr=subprocess.STDOUT)
    _wait_for_port(server)
    clients = [subprocess.Popen([sys.executable, "-m", "src.federated.flwr_customer", b], cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT) for b, log in zip(BANK_NAMES, logs[1:])]
    for p in [server, *clients]:
        p.wait(timeout=300)
    for log in logs:
        log.close()
    return joblib.load(os.path.join(folder, "models", "checkpoints", "global_round_02.pkl"))


class LiveSecureAggregationTest(unittest.TestCase):
    def test_same_global_model_with_and_without_secure_aggregation(self):
        root = os.path.join(ROOT, "logs", "security_tests", f"secagg_{STAMP}")
        plain = _federated_run(os.path.join(root, "fedavg"), secure=False)
        masked = _federated_run(os.path.join(root, "secure_aggregation"), secure=True)
        difference = max(float(np.abs(plain.coef_ - masked.coef_).max()),
                         float(np.abs(plain.intercept_ - masked.intercept_).max()))
        with open(os.path.join(root, "secure_aggregation", "logs", "communication_log.csv"), encoding="utf-8") as f:
            masked_rows = sum("PASS (masked)" in line for line in f)
        EVIDENCE.update({
            "live_rounds": 2, "live_max_parameter_difference": difference,
            "live_masked_updates_accepted": masked_rows, "evidence_dir": os.path.relpath(root, ROOT),
        })
        self.assertGreater(masked_rows, 0)
        self.assertLess(difference, 1e-6)


def tearDownModule():
    passed = ("live_max_parameter_difference" in EVIDENCE and EVIDENCE["live_max_parameter_difference"] < 1e-6
              and EVIDENCE.get("unit_max_error_vs_fedavg", 1) < 1e-9)
    with open(EVIDENCE_PATH, "w") as f:
        json.dump({"run": f"secagg_test_{STAMP}", "passed": bool(passed), **EVIDENCE,
                   "method": "pairwise masks, fixed-point modulo 2^64, sample-weighted (opt-in SECURE_AGGREGATION=1)",
                   "key_agreement": "X25519 Diffie-Hellman + HKDF-SHA256 per pair; no central key file"},
                  f, indent=2)


if __name__ == "__main__":
    unittest.main()
