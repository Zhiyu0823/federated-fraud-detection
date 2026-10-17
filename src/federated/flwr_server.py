import glob
import os
import sys

import flwr as fl
import joblib
import numpy as np
import pandas as pd

from flwr.common import parameters_to_ndarrays, ndarrays_to_parameters
from sklearn.linear_model import SGDClassifier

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
    SGD_BASE_PARAMS,
    FEDERATED_MONITOR_THRESHOLD,
)
from src.utils.evaluation import metrics_from_confusion_counts
from src.utils.logging_utils import log_communication_event, log_audit_event
from src.utils.client_auth import load_client_keys, verify_update
from src.models.sgd_training import neutral_initial_parameters

CLIENT_KEYS = load_client_keys()


def build_deterministic_initial_parameters():
    """
    Without this, Flower asks an ARBITRARY connected client for its
    parameters to seed round 1 - and which client answers first is a
    network/timing race, not something fixed across runs. Seeding from
    the shared neutral (class_weight-free) parameters removes the race,
    and gives the federated model the same starting point as the Local
    and Centralized SGD baselines (src/models/sgd_training.py).
    """

    return ndarrays_to_parameters(neutral_initial_parameters(NUMBER_OF_FEATURES))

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
# Rebuild federated SGD model from aggregated parameters
# ============================================================

def rebuild_federated_model(parameter_arrays):
    if len(parameter_arrays) < 2:
        raise ValueError(
            "Expected at least two parameter arrays: coef_ and intercept_."
        )

    # Same configuration the banks train with; only coef_/intercept_
    # matter for prediction, but the saved model should describe itself
    # correctly.
    model = SGDClassifier(**SGD_BASE_PARAMS)

    dummy_x = np.zeros((2, NUMBER_OF_FEATURES), dtype=np.float64)
    dummy_y = np.array([0, 1], dtype=np.int64)

    model.partial_fit(dummy_x, dummy_y, classes=np.array([0, 1]))

    coefficient_array = np.asarray(parameter_arrays[0], dtype=np.float64)
    intercept_array = np.asarray(parameter_arrays[1], dtype=np.float64)

    if coefficient_array.ndim == 1:
        coefficient_array = coefficient_array.reshape(1, -1)

    if intercept_array.ndim == 0:
        intercept_array = intercept_array.reshape(1)

    if coefficient_array.shape[1] != NUMBER_OF_FEATURES:
        raise ValueError(
            "Federated model feature count does not match the "
            f"expected {NUMBER_OF_FEATURES} features. "
            f"Received shape: {coefficient_array.shape}"
        )

    model.coef_ = coefficient_array
    model.intercept_ = intercept_array
    model.classes_ = np.array([0, 1])
    model.n_features_in_ = NUMBER_OF_FEATURES

    return model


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
    3. Writes communication-log and audit-log entries so that data
       locality / Objective 3 can be checked programmatically
       (steps 17-19).
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.round_results = []

        log_audit_event("TRAINING_STARTED", details=f"clients={NUM_CLIENTS}, rounds={NUM_ROUNDS}")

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
            tag = fit_res.metrics.get("auth_tag")
            if verify_update(CLIENT_KEYS, client_id, server_round, update, tag):
                accepted.append((client_proxy, fit_res))
            else:
                log_audit_event(
                    "UPDATE_REJECTED",
                    round_number=server_round,
                    details=f"client={client_id}, reason=signature verification failed",
                )
                print(f"Round {server_round}: rejected unauthenticated update from {client_id}")

        if not accepted:
            return None
        results = accepted

        for client_proxy, fit_res in results:
            client_id = fit_res.metrics.get("client_id", client_proxy.cid)
            parameter_count = sum(
                arr.size for arr in parameters_to_ndarrays(fit_res.parameters)
            )

            log_communication_event(
                round_number=server_round,
                client_id=client_id,
                event_type="MODEL_UPDATE_SENT",
                model_version="in-progress",
                payload_type="model_parameters",
                parameter_count=parameter_count,
                raw_records_shared=False,
            )

            log_audit_event(
                "CLIENT_TRAINING_COMPLETED",
                round_number=server_round,
                details=f"client={client_id}, examples={fit_res.num_examples}",
            )

        aggregated_result = super().aggregate_fit(server_round, results, failures)

        if aggregated_result is None:
            print(f"\nRound {server_round}: No client parameters were aggregated.")
            return None

        aggregated_parameters, aggregated_metrics = aggregated_result

        try:
            parameter_arrays = parameters_to_ndarrays(aggregated_parameters)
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

        for client_proxy, evaluate_res in results:
            client_id = evaluate_res.metrics.get("client_id", client_proxy.cid)

            log_communication_event(
                round_number=server_round,
                client_id=client_id,
                event_type="EVALUATION_METRICS_SENT",
                model_version="in-progress",
                payload_type="aggregate_metrics",
                parameter_count=0,
                raw_records_shared=False,
            )

        aggregated_result = super().aggregate_evaluate(server_round, results, failures)

        if aggregated_result is None:
            print(f"\nRound {server_round}: No evaluation results were aggregated.")
            return None

        aggregated_loss, aggregated_metrics = aggregated_result

        if aggregated_metrics:
            row = {
                "Round": server_round,
                "Model": "Federated SGD Logistic Regression",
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
