"""
Generates one secret key per simulated bank for signing model updates.

Writes:
  config/auth/client_keys.json     server-side verification store
  config/auth/clients/<bank>.key   one file per bank; each client reads
                                   only its own (src/utils/client_auth.py)

Run once:  python scripts/generate_client_keys.py
If the server store already exists its keys are kept and only the
per-bank files are (re)written; pass --regenerate for new secrets.
"""

import argparse
import json
import os
import secrets
import sys

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
)

from config.config import BANK_NAMES
from src.utils.client_auth import CLIENT_KEYS_PATH, CLIENT_KEY_DIR, client_key_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true", help="Create new secrets for every bank.")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(CLIENT_KEYS_PATH), exist_ok=True)
    os.makedirs(CLIENT_KEY_DIR, exist_ok=True)

    if os.path.exists(CLIENT_KEYS_PATH) and not args.regenerate:
        with open(CLIENT_KEYS_PATH) as f:
            keys = json.load(f)
        keys.update({bank: secrets.token_bytes(32).hex() for bank in BANK_NAMES if bank not in keys})
    else:
        keys = {bank: secrets.token_bytes(32).hex() for bank in BANK_NAMES}

    with open(CLIENT_KEYS_PATH, "w") as f:
        json.dump(keys, f, indent=2)

    for bank in BANK_NAMES:
        with open(client_key_path(bank), "w") as f:
            f.write(keys[bank])

    print(f"Server verification store: {CLIENT_KEYS_PATH}")
    print(f"Per-bank signing keys:     {CLIENT_KEY_DIR}/<bank>.key for {', '.join(BANK_NAMES)}")


if __name__ == "__main__":
    main()
