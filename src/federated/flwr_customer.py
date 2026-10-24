import sys
import os

import flwr as fl
import numpy as np
import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_TRAIN_PATHS,
    SHARED_SCALER_PATH,
    SERVER_ADDRESS,
    FEDERATED_MONITOR_THRESHOLD,
    USE_TLS,
    TLS_CA_CERT_PATH,
    CLASS_WEIGHT_MODE,
    FL_STRATEGY,
    FEDPROX_MU,
    FEDPROX_CHUNK_ROWS,
    MODEL_FAMILY,
)
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.imbalance import compute_dampened_class_weight
from src.utils.client_auth import load_own_key, sign_update
from src.federated.class_weight_coordination import load_global_class_weight
from src.models.model_family import trainer
from src.models.sgd_training import bank_stream, train_one_epoch_proximal

if FL_STRATEGY == "fedprox" and MODEL_FAMILY != "sgd":
    raise ValueError("The FedProx extension is implemented for the SGD family only.")
from src.federated.flwr_util import (
    create_initialized_model,
    get_model_parameters,
    set_model_parameters,
    evaluate_model,
)


class FraudClient(fl.client.NumPyClient):
    def __init__(self, bank_name, file_path, scaler):
        self.bank_name = bank_name
        self.stream = bank_stream(bank_name)
        self.key = load_own_key(bank_name)

        print(f"\nStarting client for {self.bank_name}")
        print(f"Loading data from {file_path}")

        df = pd.read_csv(file_path)

        # The bank trains on its whole partition, like the Local and
        # Centralized SGD baselines. Model/round selection happens on the
        # shared validation set after training (evaluate_federated_final.py).
        self.X_train, self.y_train = transform(df, scaler)

        if CLASS_WEIGHT_MODE == "global":
            # Published by src/federated/class_weight_coordination.py from
            # every bank's label counts; no other bank's file is read here.
            class_weight = load_global_class_weight()
        else:
            class_weight = compute_dampened_class_weight(self.y_train)

        self.model = create_initialized_model(class_weight, n_features=self.X_train.shape[1])

        print(f"{self.bank_name} data loaded successfully")
        print("Training shape:", self.X_train.shape)
        print("Fraud cases in training:", np.sum(self.y_train == 1))

    def get_parameters(self, config):
        return get_model_parameters(self.model)

    def fit(self, parameters, config):
        set_model_parameters(self.model, parameters)

        # One shuffled pass over the local data; round r uses the same
        # order as this bank's local-only epoch r (sgd_training.py).
        server_round = int(config.get("server_round", 0))
        if FL_STRATEGY == "fedprox":
            # Extension experiment: same pass, pulled toward the global model
            # it started from (sgd_training.train_one_epoch_proximal).
            train_one_epoch_proximal(
                self.model, self.X_train, self.y_train, server_round, self.stream,
                global_parameters=parameters, mu=FEDPROX_MU, chunk_rows=FEDPROX_CHUNK_ROWS,
            )
        else:
            trainer.train_one_epoch(self.model, self.X_train, self.y_train, server_round, self.stream)

        print(f"{self.bank_name} completed local training")

        update = get_model_parameters(self.model)
        tag = sign_update(self.key, self.bank_name, server_round, update)

        return (
            update,
            len(self.X_train),
            {"client_id": self.bank_name, "auth_tag": tag},
        )

    def evaluate(self, parameters, config):
        """
        In-sample training metrics of the new global model on this bank's
        own data (telemetry only - there is no local holdout). Returns raw
        TP/TN/FP/FN counts so the server pools them correctly.
        """

        set_model_parameters(self.model, parameters)

        loss, metrics = evaluate_model(
            self.model,
            self.X_train,
            self.y_train,
            threshold=FEDERATED_MONITOR_THRESHOLD,
        )

        metrics["client_id"] = self.bank_name

        print(f"\n{self.bank_name} training metrics:")
        print(metrics)

        return loss, len(self.X_train), metrics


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
