"""
Generates one shared secret per PAIR of banks, for secure-aggregation
masking (see src/utils/secure_aggregation.py).

Security boundary: this file is read ONLY by src/federated/flwr_customer.py.
The server (flwr_server.py) must never import or read it - if it could, it
could remove the masks and see each bank's individual update, defeating the
purpose. On one physical machine this is a simulated trust boundary; in a
real deployment each pair of institutions would establish this secret
directly with each other (e.g. via Diffie-Hellman), without the
coordinating server ever seeing it.

Run once:  python scripts/generate_pairwise_keys.py
"""

import itertools
import json
import os
import secrets
import sys

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
)

from config.config import BANK_NAMES

PAIRWISE_KEYS_PATH = os.path.join("config", "auth", "pairwise_keys.json")


def pair_key(a, b):
    return "|".join(sorted([a, b]))


def main():
    os.makedirs(os.path.dirname(PAIRWISE_KEYS_PATH), exist_ok=True)

    keys = {
        pair_key(a, b): secrets.token_bytes(32).hex()
        for a, b in itertools.combinations(BANK_NAMES, 2)
    }

    with open(PAIRWISE_KEYS_PATH, "w") as f:
        json.dump(keys, f, indent=2)

    print(f"Pairwise secrets written to {PAIRWISE_KEYS_PATH} for: {list(keys)}")
    print("Reminder: only flwr_customer.py should ever read this file.")


if __name__ == "__main__":
    main()
