import glob
import os
import sys

import flwr as fl
import joblib
import pandas as pd

from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    NUM_CLIENTS,
    NUM_ROUNDS,
    SERVER_ADDRESS,
    FEATURE_COLUMNS,
    FL_RESULTS_DIR,
    FL_MODELS_DIR,
    FL_CHECKPOINT_DIR,
    USE_TLS,
    TLS_SERVER_CERT_PATH,
    TLS_SERVER_KEY_PATH,
    TLS_CA_CERT_PATH,
    FEDERATED_MONITOR_THRESHOLD,
    SECURE_AGGREGATION,
    BANK_NAMES,
    DP_EPSILON,
    DP_DELTA,
    DP_CLIP_NORM,
    MAX_UPDATE_DELTA_NORM,
)
from src.utils.differential_privacy import noise_multiplier_for, validation_limit
from src.utils.evaluation import metrics_from_confusion_counts
from src.utils.logging_utils import log_communication_event, log_audit_event
from src.utils.client_auth import load_client_keys, verify_update
from src.federated.payload_validation import check_update_size, validate_evaluate_payload, validate_fit_payload
from src.utils.secure_aggregation import unmask_average
from src.models.model_family import FEDERATED_LABEL, trainer

CLIENT_KEYS = load_client_keys()

# DP extension: noised updates are legitimately large, so the size check
# allows C + 4 noise standard deviations (it still stops pathological values).
if DP_EPSILON is not None:
    _z = noise_multiplier_for(DP_EPSILON, NUM_ROUNDS, DP_DELTA)
    UPDATE_SIZE_LIMIT = max(MAX_UPDATE_DELTA_NORM, validation_limit(DP_CLIP_NORM, _z, len(FEATURE_COLUMNS) + 1))
else:
    UPDATE_SIZE_LIMIT = MAX_UPDATE_DELTA_NORM


def build_deterministic_initial_parameters():
    """
    Without this, Flower asks an ARBITRARY connected client for its
    parameters to seed round 1 - and which client answers first is a
    network/timing race, not something fixed across runs. Seeding from
    the shared neutral (class_weight-free) parameters removes the race,
    and gives the federated model the same starting point as the Local
    and Centralized baselines of the same family (src/models/model_family.py).
    """

    return ndarrays_to_parameters(trainer.neutral_initial_parameters(NUMBER_OF_FEATURES))

NUMBER_OF_FEATURES = len(FEATURE_COLUMNS)

# In-sample training metrics reported by the banks each round (telemetry).
# The validation curve per round, used for model selection, is written to
# federated_results.csv by the evaluation step from the saved checkpoints.
TRAINING_METRICS_PATH = os.path.join(FL_RESULTS_DIR, "federated_training_metrics.csv")


def checkpoint_path(server_round):
    return os.path.join(FL_CHECKPOINT_DIR, f"global_round_{int(server_round):02d}.pkl")


os.makedirs(FL_RESULTS_DIR, exist_ok=True)
os.makedirs(FL_MODELS_DIR, exist_ok=True)
os.makedirs(FL_CHECKPOINT_DIR, exist_ok=True)


# ============================================================
# Correct pooled metric aggregation (step 12)
# ============================================================
#
# IMPORTANT: this does NOT average each client's pre-computed F1 /
# precision / recall - that is statistically wrong, since those
# metrics are non-linear. Instead it sums the raw TP/TN/FP/FN counts
# across clients and derives precision/recall/F1/FPR from the pooled
# counts, which is the mathematically correct way to combine them.

def pooled_metric_aggregation(metrics):
    total_examples = sum(num_examples for num_examples, _ in metrics)

    if total_examples == 0:
        return {}

    total_tp = sum(m.get("TP", 0) for _, m in metrics)
    total_tn = sum(m.get("TN", 0) for _, m in metrics)
    total_fp = sum(m.get("FP", 0) for _, m in metrics)
    total_fn = sum(m.get("FN", 0) for _, m in metrics)

    pooled = metrics_from_confusion_counts(
        tp=total_tp, tn=total_tn, fp=total_fp, fn=total_fn,
    )

    weighted_loss = sum(
        num_examples * m.get("loss", 0) for num_examples, m in metrics
    ) / total_examples

    pooled["loss"] = round(weighted_loss, 4)

    return pooled


# ============================================================
# Rebuild the federated model from aggregated parameters
# ============================================================

def rebuild_federated_model(parameter_arrays):
    # SGD: coef_/intercept_ (with shape checks); MLP: every layer's
    # weights and biases - see the family's training module.
    return trainer.rebuild_model(parameter_arrays)


# ============================================================
# Custom Flower strategy
# ============================================================

class SaveMetricsAndModelStrategy(fl.server.strategy.FedAvg):
    """
    Custom FedAvg strategy that:

    1. Keeps every round's global model as a checkpoint
       (checkpoints/global_round_NN.pkl). The final model is chosen
       from these on validation data after training, and only then
       registered as a version (evaluate_federated_final.py).
    2. Saves aggregated (pooled, not averaged) in-sample training
       metrics after every round.
    3. Validates every incoming payload (payload_validation.py) and its
       signature before aggregation, rejecting anything outside the
       permitted format, and writes communication-log and audit-log
       entries recording each result, so data locality / Objective 3 is
       backed by checks rather than assertions.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.round_results = []
        # The global model each round starts from; updates are validated
        # against its structure and their distance from it.
        self.global_parameters = parameters_to_ndarrays(kwargs["initial_parameters"])
        self.expected_shapes = [array.shape for array in self.global_parameters]

        log_audit_event("TRAINING_STARTED", details=f"clients={NUM_CLIENTS}, rounds={NUM_ROUNDS}")

    def _reject(self, server_round, client_id, event_type, payload_type, reason):
        # Audit details are "key=value, ..." pairs, so commas are replaced.
        reason = str(reason).replace(",", ";")
        log_communication_event(
            round_number=server_round,
            client_id=client_id,
            event_type=event_type,
            model_version="in-progress",
            payload_type=payload_type,
            parameter_count=0,
            raw_records_shared="not accepted",
            payload_check=f"REJECTED: {reason}",
        )
        log_audit_event(
            "UPDATE_REJECTED",
            round_number=server_round,
            details=f"client={client_id}, reason={reason}",
        )
        print(f"Round {server_round}: rejected {payload_type} from {client_id}: {reason}")

    def aggregate_fit(self, server_round, results, failures):
        # Client results arrive in whatever order the OS/network
        # delivers them - NOT fixed across runs, since each bank is a
        # separate process. FedAvg's weighted sum is sensitive to
        # floating-point summation order, and that sensitivity
        # compounds over many sequential rounds. Sorting by client_id
        # makes the aggregation order (and therefore the result)
        # deterministic across reruns of the same configuration.
        results = sorted(
            results,
            key=lambda item: item[1].metrics.get("client_id", str(item[0].cid)),
        )

        accepted = []
        for client_proxy, fit_res in results:
            client_id = fit_res.metrics.get("client_id", str(client_proxy.cid))
            update = parameters_to_ndarrays(fit_res.parameters)

            # 1. The payload must match the permitted format exactly.
            reason = validate_fit_payload(
                update, fit_res.num_examples, dict(fit_res.metrics),
                self.expected_shapes, self.global_parameters, masked=SECURE_AGGREGATION,
                size_limit=UPDATE_SIZE_LIMIT,
            )
            # 2. It must be signed by the bank it claims to come from.
            if reason is None and not verify_update(
                CLIENT_KEYS, client_id, server_round, update, fit_res.metrics.get("auth_tag"),
            ):
                reason = "signature verification failed"

            if reason is not None:
                self._reject(server_round, client_id, "MODEL_UPDATE_REJECTED", "model_parameters", reason)
                continue
            accepted.append((client_proxy, fit_res))

            # Only now is "no raw records shared" established, by the
            # validation above rather than asserted.
            log_communication_event(
                round_number=server_round,
                client_id=client_id,
                event_type="MODEL_UPDATE_SENT",
                model_version="in-progress",
                payload_type="model_parameters",
                parameter_count=int(sum(array.size for array in update)),
                raw_records_shared=False,
                payload_check="PASS (masked)" if SECURE_AGGREGATION else "PASS",
            )

        if not accepted:
            return None
        results = accepted

        if SECURE_AGGREGATION:
            present = {fit_res.metrics.get("client_id") for _, fit_res in results}
            if present != set(BANK_NAMES):
                # Masks only cancel when every bank's update is in the sum.
                log_audit_event(
                    "SECURE_AGGREGATION_SKIPPED",
                    round_number=server_round,
                    details=f"reason=missing banks {sorted(set(BANK_NAMES) - present)}; global model unchanged",
                )
                print(f"Round {server_round}: secure aggregation skipped, not every bank took part")
                return None

        for client_proxy, fit_res in results:
            client_id = fit_res.metrics.get("client_id", client_proxy.cid)

            log_audit_event(
                "CLIENT_TRAINING_COMPLETED",
                round_number=server_round,
                details=f"client={client_id}, examples={fit_res.num_examples}",
            )

        if SECURE_AGGREGATION:
            # Sum of masked n_k * w_k (masks cancel) divided by sum n_k: the
            # FedAvg weighted average, without seeing any single update.
            averaged = unmask_average(
                [parameters_to_ndarrays(fit_res.parameters) for _, fit_res in results],
                sum(fit_res.num_examples for _, fit_res in results),
            )
            # The per-bank size check is impossible under masking; the
            # aggregate is checked instead.
            reason = check_update_size(averaged, self.global_parameters, UPDATE_SIZE_LIMIT)
            if reason is not None:
                log_audit_event("UPDATE_REJECTED", round_number=server_round,
                                details=f"client=aggregate, reason={reason.replace(',', ';')}")
                return None
            aggregated_result = (ndarrays_to_parameters(averaged), {})
        else:
            aggregated_result = super().aggregate_fit(server_round, results, failures)

        if aggregated_result is None:
            print(f"\nRound {server_round}: No client parameters were aggregated.")
            return None

        aggregated_parameters, aggregated_metrics = aggregated_result

        parameter_arrays = parameters_to_ndarrays(aggregated_parameters)
        self.global_parameters = parameter_arrays

        try:
            federated_model = rebuild_federated_model(parameter_arrays)

            # Every round is kept. Selecting and registering the final
            # model happens after training, on validation data - see
            # src/federated/evaluate_federated_final.py and
            # src/utils/model_registry.py.
            path = checkpoint_path(server_round)
            joblib.dump(federated_model, path)

            log_audit_event(
                "MODEL_AGGREGATED",
                round_number=server_round,
                details=f"aggregation=FedAvg, clients={len(results)}",
            )
            log_audit_event(
                "GLOBAL_MODEL_SAVED",
                round_number=server_round,
                details=f"file={os.path.basename(path)}",
            )

            print(f"\nRound {server_round}: Global federated model updated")

        except Exception as error:
            print(f"\nRound {server_round}: Unable to save the global federated model.")
            print(f"Error details: {error}")

        return aggregated_parameters, aggregated_metrics

    def aggregate_evaluate(self, server_round, results, failures):
        results = sorted(
            results,
            key=lambda item: item[1].metrics.get("client_id", str(item[0].cid)),
        )

        accepted = []
        for client_proxy, evaluate_res in results:
            client_id = evaluate_res.metrics.get("client_id", client_proxy.cid)

            reason = validate_evaluate_payload(evaluate_res.num_examples, dict(evaluate_res.metrics))
            if reason is not None:
                self._reject(server_round, client_id, "EVALUATION_METRICS_REJECTED", "aggregate_metrics", reason)
                continue
            accepted.append((client_proxy, evaluate_res))

            log_communication_event(
                round_number=server_round,
                client_id=client_id,
                event_type="EVALUATION_METRICS_SENT",
                model_version="in-progress",
                payload_type="aggregate_metrics",
                parameter_count=0,
                raw_records_shared=False,
                payload_check="PASS",
            )

        if not accepted:
            return None
        aggregated_result = super().aggregate_evaluate(server_round, accepted, failures)

        if aggregated_result is None:
            print(f"\nRound {server_round}: No evaluation results were aggregated.")
            return None

        aggregated_loss, aggregated_metrics = aggregated_result

        if aggregated_metrics:
            row = {
                "Round": server_round,
                "Model": "Federated SGD Logistic Regression" if FEDERATED_LABEL == "Federated SGD" else FEDERATED_LABEL,
                "Threshold": f"in-sample {FEDERATED_MONITOR_THRESHOLD}",
                "Accuracy": aggregated_metrics.get("Accuracy", 0),
                "Precision": aggregated_metrics.get("Precision", 0),
                "Recall": aggregated_metrics.get("Recall", 0),
                "F1-score": aggregated_metrics.get("F1-score", 0),
                "False Positive Rate": aggregated_metrics.get("False Positive Rate", 0),
                "Loss": aggregated_metrics.get("loss", 0),
                "TP": aggregated_metrics.get("TP", 0),
                "TN": aggregated_metrics.get("TN", 0),
                "FP": aggregated_metrics.get("FP", 0),
                "FN": aggregated_metrics.get("FN", 0),
            }

            self.round_results.append(row)

            results_df = pd.DataFrame(self.round_results)
            results_df.to_csv(TRAINING_METRICS_PATH, index=False)

            log_audit_event(
                "MODEL_EVALUATED",
                round_number=server_round,
                details=(
                    f"training_F1={row['F1-score']}, training_FPR={row['False Positive Rate']}, "
                    f"threshold={FEDERATED_MONITOR_THRESHOLD}, data=in-sample"
                ),
            )

            print("\nAggregated Federated Training Metrics (pooled, in-sample)")
            print(results_df.tail(1).to_string(index=False))

        return aggregated_loss, aggregated_metrics


# ============================================================
# Create strategy
# ============================================================

strategy = SaveMetricsAndModelStrategy(
    fraction_fit=1.0,
    fraction_evaluate=1.0,
    min_fit_clients=NUM_CLIENTS,
    min_evaluate_clients=NUM_CLIENTS,
    min_available_clients=NUM_CLIENTS,
    evaluate_metrics_aggregation_fn=pooled_metric_aggregation,
    fit_metrics_aggregation_fn=lambda metrics: {},
    on_fit_config_fn=lambda server_round: {"server_round": server_round},
    initial_parameters=build_deterministic_initial_parameters(),
)


# ============================================================
# Start Flower server
# ============================================================

if __name__ == "__main__":
    print("Starting Flower Federated Learning Server...")
    print(f"Waiting for {NUM_CLIENTS} clients: Bank A, Bank B, Bank C")
    print(f"Every round's global model will be saved to {FL_CHECKPOINT_DIR}")

    # Checkpoints from an earlier (possibly longer) run must not be
    # mistaken for this run's rounds during model selection.
    for stale in glob.glob(os.path.join(FL_CHECKPOINT_DIR, "global_round_*.pkl")):
        os.remove(stale)

    certificates = None
    if USE_TLS:
        with open(TLS_CA_CERT_PATH, "rb") as f:
            ca_cert = f.read()
        with open(TLS_SERVER_CERT_PATH, "rb") as f:
            server_cert = f.read()
        with open(TLS_SERVER_KEY_PATH, "rb") as f:
            server_key = f.read()
        certificates = (ca_cert, server_cert, server_key)

    fl.server.start_server(
        server_address=SERVER_ADDRESS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
        certificates=certificates,
    )
