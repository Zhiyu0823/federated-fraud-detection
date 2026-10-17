"""
Application-level authentication of federated model updates.

Flower's gRPC layer in this version does not require client
certificates, so each bank signs its model update with its own secret
key (HMAC-SHA256). The server accepts an update only if the signature
matches the claimed bank, the round, and the exact parameter bytes.

Key storage (scripts/generate_client_keys.py):
  config/auth/client_keys.json     server-side verification store (all banks)
  config/auth/clients/<bank>.key   one file per bank, the only key that
                                   bank's client ever reads
HMAC is symmetric, so the server necessarily holds every bank's secret;
the per-bank files stop one bank from reading another bank's key.
"""

import hashlib
import hmac
import json
import os

import numpy as np

CLIENT_KEYS_PATH = os.path.join("config", "auth", "client_keys.json")
CLIENT_KEY_DIR = os.path.join("config", "auth", "clients")


def client_key_path(bank_name):
    return os.path.join(CLIENT_KEY_DIR, f"{bank_name}.key")


def load_client_keys(path=CLIENT_KEYS_PATH):
    """Server side only: every bank's verification key."""
    with open(path) as f:
        return {name: bytes.fromhex(key) for name, key in json.load(f).items()}


def load_own_key(bank_name):
    """Client side: this bank's signing key, from its own file only."""
    with open(client_key_path(bank_name)) as f:
        return bytes.fromhex(f.read().strip())


def _payload(client_id, server_round, parameters):
    digest = hashlib.sha256()
    digest.update(f"{client_id}|{server_round}".encode())
    for array in parameters:
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.digest()


def sign_update(key, client_id, server_round, parameters):
    return hmac.new(key, _payload(client_id, server_round, parameters), hashlib.sha256).hexdigest()


def verify_update(keys, client_id, server_round, parameters, tag):
    key = keys.get(client_id)
    if key is None or not tag:
        return False
    expected = sign_update(key, client_id, server_round, parameters)
    return hmac.compare_digest(expected, tag)
