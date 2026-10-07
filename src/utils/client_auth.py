"""
Application-level authentication of federated model updates.

Flower's gRPC layer in this version does not require client
certificates, so each bank signs its model update with its own secret
key (HMAC-SHA256). The server accepts an update only if the signature
matches the claimed bank, the round, and the exact parameter bytes.
"""

import hashlib
import hmac
import json
import os

import numpy as np

CLIENT_KEYS_PATH = os.path.join("config", "auth", "client_keys.json")


def load_client_keys(path=CLIENT_KEYS_PATH):
    with open(path) as f:
        return {name: bytes.fromhex(key) for name, key in json.load(f).items()}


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
