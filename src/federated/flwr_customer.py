import sys
import os

import flwr as fl
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_TRAIN_PATHS,
    SHARED_SCALER_PATH,
    SERVER_ADDRESS,
    RANDOM_STATE,
    FEDERATED_MONITOR_THRESHOLD,
    USE_TLS,
    TLS_CA_CERT_PATH,
    CLASS_WEIGHT_MODE,
    TARGET_COLUMN,
)
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.imbalance import compute_dampened_class_weight


def global_class_weight():
    """
    CLASS_WEIGHT_MODE="global": one weight for every bank, computed from
    the federation-wide label counts. Reads only the label column from
    each bank's own training file (counts, not transaction content) - in
    a real deployment this single aggregate would be shared via one
    coordination step, not a raw-data exchange.
    """
    labels = []
    for path in BANK_TRAIN_PATHS.values():
        labels.append(pd.read_csv(path, usecols=[TARGET_COLUMN])[TARGET_COLUMN].values)
    return compute_dampened_class_weight(np.concatenate(labels))
from src.utils.client_auth import load_client_keys, sign_update
from src.federated.flwr_util import (
    create_model,
    initialize_model,
    get_model_parameters,
    set_model_parameters,
    evaluate_model,
)


class FraudClient(fl.client.NumPyClient):
    def __init__(self, bank_name, file_path, scaler):
        self.bank_name = bank_name

        print(f"\nStarting client for {self.bank_name}")
        print(f"Loading data from {file_path}")

        df = pd.read_csv(file_path)
        X, y = transform(df, scaler)

        # Local-only split, used purely for per-round monitoring
        # metrics in the dashboard - NOT the official evaluation
        # (that happens once, after training, against the shared
        # validation/common_test sets - see evaluate_federated_final.py).
        self.X_train, self.X_monitor, self.y_train, self.y_monitor = (
            train_test_split(
                X, y,
                test_size=0.2,
                random_state=RANDOM_STATE,
                stratify=y,
            )
        )

        if CLASS_WEIGHT_MODE == "global":
            class_weight = global_class_weight()
        else:
            class_weight = compute_dampened_class_weight(self.y_train)

        self.model = create_model(class_weight)
        self.model = initialize_model(
            self.model,
            n_features=self.X_train.shape[1],
        )

        print(f"{self.bank_name} data loaded successfully")
        print("Training shape:", self.X_train.shape)
        print("Monitor shape:", self.X_monitor.shape)
        print("Fraud cases in training:", np.sum(self.y_train == 1))

    def get_parameters(self, config):
        return get_model_parameters(self.model)

    def fit(self, parameters, config):
        set_model_parameters(self.model, parameters)

        self.model.partial_fit(
            self.X_train,
            self.y_train,
            classes=np.array([0, 1]),
        )

        print(f"{self.bank_name} completed local training")

        update = get_model_parameters(self.model)
        server_round = int(config.get("server_round", 0))
        key = load_client_keys()[self.bank_name]
        tag = sign_update(key, self.bank_name, server_round, update)

        return (
            update,
            len(self.X_train),
            {"client_id": self.bank_name, "auth_tag": tag},
        )

    def evaluate(self, parameters, config):
        """
        Returns raw TP/TN/FP/FN counts (never pre-computed F1) so the
        server pools confusion-matrix counts across clients correctly.
        """

        set_model_parameters(self.model, parameters)

        loss, metrics = evaluate_model(
            self.model,
            self.X_monitor,
            self.y_monitor,
            threshold=FEDERATED_MONITOR_THRESHOLD,
        )

        metrics["client_id"] = self.bank_name

        print(f"\n{self.bank_name} evaluation results:")
        print(metrics)

        return loss, len(self.X_monitor), metrics


def build_client(bank_name):
    if bank_name not in BANK_TRAIN_PATHS:
        raise ValueError(
            f"Invalid bank name '{bank_name}'. "
            f"Use one of: {list(BANK_TRAIN_PATHS.keys())}"
        )

    scaler = load_scaler(SHARED_SCALER_PATH)

    return FraudClient(
        bank_name=bank_name,
        file_path=BANK_TRAIN_PATHS[bank_name],
        scaler=scaler,
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Please provide bank name: bank_a, bank_b, or bank_c")
        print("Example: python -m src.federated.flwr_customer bank_a")
        sys.exit(1)

    bank_name = sys.argv[1].lower()

    client = build_client(bank_name)

    root_certificates = None
    if USE_TLS:
        with open(TLS_CA_CERT_PATH, "rb") as f:
            root_certificates = f.read()

    fl.client.start_client(
        server_address=SERVER_ADDRESS,
        client=client.to_client(),
        root_certificates=root_certificates,
    )
