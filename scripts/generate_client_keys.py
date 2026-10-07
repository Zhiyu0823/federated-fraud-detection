"""
Generates one secret key per simulated bank for signing model updates.

Run once:  python scripts/generate_client_keys.py
The server holds all keys (it verifies updates); each bank client loads
only its own entry at runtime in a real deployment.
"""

import json
import os
import secrets
import sys

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
)

from config.config import BANK_NAMES
from src.utils.client_auth import CLIENT_KEYS_PATH


def main():
    os.makedirs(os.path.dirname(CLIENT_KEYS_PATH), exist_ok=True)

    keys = {bank: secrets.token_bytes(32).hex() for bank in BANK_NAMES}

    with open(CLIENT_KEYS_PATH, "w") as f:
        json.dump(keys, f, indent=2)

    print(f"Client keys written to {CLIENT_KEYS_PATH} for: {', '.join(BANK_NAMES)}")


if __name__ == "__main__":
    main()
