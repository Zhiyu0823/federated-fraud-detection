"""
Generates one shared secret per PAIR of banks, for secure-aggregation
masking (see src/utils/secure_aggregation.py).

Each bank gets its own file, config/auth/pairwise/<bank>.json, holding
only the secrets of the pairs it belongs to - Bank A never receives the
B|C secret. The server (flwr_server.py) must never read these files: if it
could, it could remove the masks and see each bank's individual update.
On one physical machine this is a simulated trust boundary; in a real
deployment each pair of institutions would establish its secret directly
(e.g. via Diffie-Hellman), without the coordinating server seeing it.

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
from src.utils.secure_aggregation import PAIRWISE_KEY_DIR, pair_key, pairwise_key_path


def main():
    os.makedirs(PAIRWISE_KEY_DIR, exist_ok=True)

    keys = {
        pair_key(a, b): secrets.token_bytes(32).hex()
        for a, b in itertools.combinations(BANK_NAMES, 2)
    }

    for bank in BANK_NAMES:
        own = {pair: secret for pair, secret in keys.items() if bank in pair.split("|")}
        with open(pairwise_key_path(bank), "w") as f:
            json.dump(own, f, indent=2)

    print(f"Pairwise secrets written to {PAIRWISE_KEY_DIR}/<bank>.json for pairs: {list(keys)}")
    print("Reminder: only flwr_customer.py should ever read these files.")


if __name__ == "__main__":
    main()
