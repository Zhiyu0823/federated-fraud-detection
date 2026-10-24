"""
Test-only misbehaving bank client, used by test_security_integration.py.
It trains like a normal client, then tampers with what it sends:

  wrong_key          signs its update with a key that is not its own
  extra_metric       adds a transaction-level field to the update's metrics
  extra_array        appends raw transaction rows as an extra parameter array
  oversized_update   scales its parameters far beyond a normal update
  leaky_evaluation   reports transaction amounts inside its evaluation metrics
  no_tls             connects without the CA certificate (plain connection)

Except for wrong_key, tampered updates are re-signed with the bank's own
key, so it is the payload check - not the signature - that must stop them.

    python tests/attack_client.py bank_c extra_array
"""

import os
import sys

import flwr as fl
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.config import SERVER_ADDRESS, TLS_CA_CERT_PATH
from src.federated.flwr_customer import FraudClient, build_client
from src.utils.client_auth import sign_update

MODES = {"wrong_key", "extra_metric", "extra_array", "oversized_update", "leaky_evaluation", "no_tls"}


class AttackClient(FraudClient):
    mode = None

    def fit(self, parameters, config):
        update, num_examples, metrics = super().fit(parameters, config)
        server_round = int(config.get("server_round", 0))

        if self.mode == "wrong_key":
            metrics["auth_tag"] = sign_update(os.urandom(32), self.bank_name, server_round, update)
            return update, num_examples, metrics
        if self.mode == "extra_metric":
            metrics["transaction_amount"] = float(self.X_train[0, -1])
        elif self.mode == "extra_array":
            update = update + [np.asarray(self.X_train[:5], dtype=np.float64)]
        elif self.mode == "oversized_update":
            update = [array * 1000.0 for array in update]
        else:
            return update, num_examples, metrics

        metrics["auth_tag"] = sign_update(self.key, self.bank_name, server_round, update)
        return update, num_examples, metrics

    def evaluate(self, parameters, config):
        loss, num_examples, metrics = super().evaluate(parameters, config)
        if self.mode == "leaky_evaluation":
            metrics["amounts"] = ";".join(f"{v:.4f}" for v in self.X_train[:5, -1])
        return loss, num_examples, metrics


def main():
    bank_name, mode = sys.argv[1], sys.argv[2]
    if mode not in MODES:
        raise SystemExit(f"Unknown mode {mode!r}; use one of {sorted(MODES)}")

    honest = build_client(bank_name)
    client = AttackClient.__new__(AttackClient)
    client.__dict__.update(honest.__dict__)
    client.mode = mode

    if mode == "no_tls":
        fl.client.start_client(server_address=SERVER_ADDRESS, client=client.to_client(),
                               insecure=True, max_retries=2, max_wait_time=15)
        return

    with open(TLS_CA_CERT_PATH, "rb") as f:
        root_certificates = f.read()
    fl.client.start_client(server_address=SERVER_ADDRESS, client=client.to_client(),
                           root_certificates=root_certificates)


if __name__ == "__main__":
    main()
