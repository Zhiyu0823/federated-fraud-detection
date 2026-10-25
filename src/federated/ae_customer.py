"""
Federated autoencoder client - one bank (post-hoc design change,
results/anomaly_ae/PLAN.md). Run with MODEL_FAMILY=ae, AE_BOTTLENECK, EXP_SEED
and FL_SCENARIO set:

    python -m src.federated.ae_customer bank_a

The bank reads only its own training file and only the feature columns (no
labels), splits off an unlabelled 20% monitor share, trains one local epoch per
round and reports only the summed monitor reconstruction loss and its count.
Updates are signed (HMAC over every layer array) and, with SECURE_AGGREGATION=1,
clipped and masked exactly like the classifier's.
"""

import os
import sys

import flwr as fl

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    AE_BOTTLENECK,
    BANK_NAMES,
    BANK_TRAIN_PATHS,
    MAX_UPDATE_DELTA_NORM,
    RANDOM_STATE,
    SECURE_AGGREGATION,
    SERVER_ADDRESS,
    SHARED_SCALER_PATH,
    TLS_CA_CERT_PATH,
    USE_TLS,
)
from src.models import ae_training as ae
from src.models.sgd_training import bank_stream
from src.preprocessing.preprocessing import load_scaler
from src.utils.client_auth import load_own_key, sign_update
from src.utils.secure_aggregation import clip_update, load_pairwise_keys, mask_update


class AutoencoderClient(fl.client.NumPyClient):
    def __init__(self, bank_name):
        self.bank_name = bank_name
        self.key = load_own_key(bank_name)
        self.pairwise_keys = load_pairwise_keys(bank_name) if SECURE_AGGREGATION else None
        X = ae.load_unlabelled(BANK_TRAIN_PATHS[bank_name], load_scaler(SHARED_SCALER_PATH))
        self.X_train, self.X_monitor = ae.split_monitor(X, RANDOM_STATE, bank_stream(bank_name))
        self.model = ae.create_model(AE_BOTTLENECK, RANDOM_STATE)
        print(f"{bank_name}: {len(self.X_train)} training rows, {len(self.X_monitor)} monitor rows (no labels loaded)")

    def get_parameters(self, config):
        return ae.get_model_parameters(self.model)

    def fit(self, parameters, config):
        ae.set_model_parameters(self.model, parameters)
        ae.train_one_epoch(self.model, self.X_train)
        server_round = int(config.get("server_round", 0))
        update = ae.get_model_parameters(self.model)
        if SECURE_AGGREGATION:
            update, _ = clip_update(update, parameters, MAX_UPDATE_DELTA_NORM)
            update = mask_update(self.bank_name, BANK_NAMES, update, len(self.X_train), self.pairwise_keys, server_round)
        tag = sign_update(self.key, self.bank_name, server_round, update)
        return update, len(self.X_train), {"client_id": self.bank_name, "auth_tag": tag}

    def evaluate(self, parameters, config):
        ae.set_model_parameters(self.model, parameters)
        errors = ae.reconstruction_errors(self.model, self.X_monitor)
        metrics = {"client_id": self.bank_name, "monitor_loss_sum": float(errors.sum()),
                   "monitor_count": int(len(errors))}
        return float(errors.mean()), len(errors), metrics


if __name__ == "__main__":
    bank = sys.argv[1].lower()
    client = AutoencoderClient(bank)
    root_certificates = open(TLS_CA_CERT_PATH, "rb").read() if USE_TLS else None
    fl.client.start_client(server_address=SERVER_ADDRESS, client=client.to_client(), root_certificates=root_certificates)
