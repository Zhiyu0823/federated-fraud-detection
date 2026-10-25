"""
Diffie-Hellman key setup for secure aggregation (src/utils/secure_aggregation.py).

Simulates each bank generating its OWN X25519 key pair locally: the private
key stays in config/auth/dh/<bank>_private.pem (read only by that bank's
client) and the public key is published to config/auth/dh_public/. Pair
secrets are never written anywhere - each pair of banks derives theirs on
the fly from one private key and the other's public key - so, unlike the
earlier centrally generated pair secrets, no single party (server, script
operator or third bank) knows them.

Run once (or with --bank <name> to rotate one bank's keys):
    python scripts/generate_dh_keys.py
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.config import BANK_NAMES
from src.utils.secure_aggregation import DH_PRIVATE_DIR, DH_PUBLIC_DIR, generate_key_pair


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", choices=BANK_NAMES, help="Generate keys for one bank only.")
    args = parser.parse_args()

    for bank in [args.bank] if args.bank else BANK_NAMES:
        generate_key_pair(bank)
        print(f"{bank}: private key kept in {DH_PRIVATE_DIR}, public key published to {DH_PUBLIC_DIR}")
    print("No pair secret is stored: each pair derives it from its own private key and the other's public key.")


if __name__ == "__main__":
    main()
