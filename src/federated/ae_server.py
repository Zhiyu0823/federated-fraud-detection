"""
Federated autoencoder server (post-hoc design change, results/anomaly_ae/PLAN.md).
Run with MODEL_FAMILY=ae, AE_BOTTLENECK, EXP_SEED and FL_SCENARIO set:

    python -m src.federated.ae_server

FedAvg weighted by sample count over the three banks, the same TLS, HMAC
verification, payload validation (expected shapes taken from the AE itself) and
optional secure aggregation as the classifier server. Every round's global AE
is checkpointed; the banks' pooled monitor reconstruction loss per round is
written to ae_monitor_curve.csv, which selects the round without labels.
"""

import glob
import os
import sys

import flwr as fl
import joblib
import pandas as pd
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    AE_BOTTLENECK,
    AE_MAX_ROUNDS,
    BANK_NAMES,
    FL_CHECKPOINT_DIR,
    FL_RESULTS_DIR,
    NUM_CLIENTS,
    RANDOM_STATE,
    SECURE_AGGREGATION,
    SERVER_ADDRESS,
    TLS_CA_CERT_PATH,
    TLS_SERVER_CERT_PATH,
    TLS_SERVER_KEY_PATH,
    USE_TLS,
)
from src.federated.payload_validation import check_update_size, validate_ae_evaluate_payload, validate_fit_payload
from src.models import ae_training as ae
from src.utils.client_auth import load_client_keys, verify_update
from src.utils.logging_utils import log_audit_event, log_communication_event
from src.utils.secure_aggregation import unmask_average

ROUNDS = int(os.environ.get("FL_NUM_ROUNDS", AE_MAX_ROUNDS))
CURVE_PATH = os.path.join(FL_RESULTS_DIR, "ae_monitor_curve.csv")
CLIENT_KEYS = load_client_keys()


def checkpoint_path(server_round):
    return os.path.join(FL_CHECKPOINT_DIR, f"ae_round_{int(server_round):02d}.pkl")


class FederatedAutoencoderStrategy(fl.server.strategy.FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.global_parameters = parameters_to_ndarrays(kwargs["initial_parameters"])
        self.expected_shapes = [a.shape for a in self.global_parameters]
        self.curve = []
        log_audit_event("TRAINING_STARTED", details=f"model=autoencoder b={AE_BOTTLENECK}, clients={NUM_CLIENTS}, rounds={ROUNDS}")

    def _reject(self, server_round, client_id, event, payload_type, reason):
        reason = str(reason).replace(",", ";")
        log_communication_event(round_number=server_round, client_id=client_id, event_type=event,
                                model_version="in-progress", payload_type=payload_type, parameter_count=0,
                                raw_records_shared="not accepted", payload_check=f"REJECTED: {reason}")
        log_audit_event("UPDATE_REJECTED", round_number=server_round, details=f"client={client_id}, reason={reason}")

    def aggregate_fit(self, server_round, results, failures):
        results = sorted(results, key=lambda item: item[1].metrics.get("client_id", str(item[0].cid)))
        accepted = []
        for proxy, fit_res in results:
            client_id = fit_res.metrics.get("client_id", str(proxy.cid))
            update = parameters_to_ndarrays(fit_res.parameters)
            reason = validate_fit_payload(update, fit_res.num_examples, dict(fit_res.metrics),
                                          self.expected_shapes, self.global_parameters, masked=SECURE_AGGREGATION)
            if reason is None and not verify_update(CLIENT_KEYS, client_id, server_round, update,
                                                    fit_res.metrics.get("auth_tag")):
                reason = "signature verification failed"
            if reason is not None:
                self._reject(server_round, client_id, "MODEL_UPDATE_REJECTED", "model_parameters", reason)
                continue
            accepted.append((proxy, fit_res))
            log_communication_event(round_number=server_round, client_id=client_id, event_type="MODEL_UPDATE_SENT",
                                    model_version="in-progress", payload_type="model_parameters",
                                    parameter_count=int(sum(a.size for a in update)), raw_records_shared=False,
                                    payload_check="PASS (masked)" if SECURE_AGGREGATION else "PASS")
        if not accepted:
            return None

        if SECURE_AGGREGATION:
            if {r.metrics.get("client_id") for _, r in accepted} != set(BANK_NAMES):
                log_audit_event("SECURE_AGGREGATION_SKIPPED", round_number=server_round, details="reason=missing banks")
                return None
            averaged = unmask_average([parameters_to_ndarrays(r.parameters) for _, r in accepted],
                                      sum(r.num_examples for _, r in accepted))
            reason = check_update_size(averaged, self.global_parameters)
            if reason is not None:
                log_audit_event("UPDATE_REJECTED", round_number=server_round,
                                details=f"client=aggregate, reason={reason.replace(',', ';')}")
                return None
            aggregated = (ndarrays_to_parameters(averaged), {})
        else:
            aggregated = super().aggregate_fit(server_round, accepted, failures)
        if aggregated is None:
            return None

        self.global_parameters = parameters_to_ndarrays(aggregated[0])
        joblib.dump(ae.rebuild_model(self.global_parameters, AE_BOTTLENECK, RANDOM_STATE), checkpoint_path(server_round))
        log_audit_event("MODEL_AGGREGATED", round_number=server_round, details=f"model=autoencoder, clients={len(accepted)}")
        return aggregated

    def aggregate_evaluate(self, server_round, results, failures):
        accepted = []
        for proxy, res in sorted(results, key=lambda item: item[1].metrics.get("client_id", "")):
            client_id = res.metrics.get("client_id", str(proxy.cid))
            reason = validate_ae_evaluate_payload(res.num_examples, dict(res.metrics))
            if reason is not None:
                self._reject(server_round, client_id, "EVALUATION_METRICS_REJECTED", "aggregate_metrics", reason)
                continue
            accepted.append(res)
            log_communication_event(round_number=server_round, client_id=client_id, event_type="EVALUATION_METRICS_SENT",
                                    model_version="in-progress", payload_type="aggregate_metrics", parameter_count=0,
                                    raw_records_shared=False, payload_check="PASS")
        if not accepted:
            return None
        total = sum(r.metrics["monitor_count"] for r in accepted)
        pooled = sum(r.metrics["monitor_loss_sum"] for r in accepted) / total
        self.curve.append({"round": server_round, "pooled_monitor_loss": pooled, "monitor_rows": int(total),
                           "banks": len(accepted)})
        pd.DataFrame(self.curve).to_csv(CURVE_PATH, index=False)
        log_audit_event("MODEL_EVALUATED", round_number=server_round,
                        details=f"pooled_monitor_loss={pooled:.6f}, data=unlabelled monitor rows")
        return pooled, {}


if __name__ == "__main__":
    os.makedirs(FL_RESULTS_DIR, exist_ok=True)
    os.makedirs(FL_CHECKPOINT_DIR, exist_ok=True)
    for stale in glob.glob(os.path.join(FL_CHECKPOINT_DIR, "ae_round_*.pkl")):
        os.remove(stale)
    strategy = FederatedAutoencoderStrategy(
        fraction_fit=1.0, fraction_evaluate=1.0, min_fit_clients=NUM_CLIENTS, min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS, on_fit_config_fn=lambda r: {"server_round": r},
        fit_metrics_aggregation_fn=lambda m: {},
        initial_parameters=ndarrays_to_parameters(ae.neutral_initial_parameters(AE_BOTTLENECK, RANDOM_STATE)),
    )
    certificates = None
    if USE_TLS:
        certificates = tuple(open(p, "rb").read() for p in (TLS_CA_CERT_PATH, TLS_SERVER_CERT_PATH, TLS_SERVER_KEY_PATH))
    fl.server.start_server(server_address=SERVER_ADDRESS, config=fl.server.ServerConfig(num_rounds=ROUNDS),
                           strategy=strategy, certificates=certificates)
