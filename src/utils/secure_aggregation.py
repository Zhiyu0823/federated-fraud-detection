"""
Pairwise-masking secure aggregation for the federated SGD updates.

How it works: every pair of banks shares one secret (see
scripts/generate_pairwise_keys.py), known to neither the server nor any
other bank. Before sending its update, each bank adds a random mask built
from its secret with every OTHER bank, with opposite signs on each side of
the pair (bank A adds +mask, bank B adds -mask for that pair). When the
server sums all three masked updates, every pairwise mask appears once
with each sign and cancels out exactly - the server recovers the true sum,
but never sees any individual bank's real update, only a value hidden
behind the combined mask of the other two banks.

Requires full participation (all banks present each round): if a bank
drops out, its partners' masks no longer have anything to cancel against.
Production SecAgg protocols handle dropouts with threshold secret sharing;
that is out of scope here.

Masks are re-derived per round from the round number, so the same two
banks never reuse a mask across rounds.
"""

import hashlib
import hmac
import json
import os

import numpy as np

PAIRWISE_KEY_DIR = os.path.join("config", "auth", "pairwise")
MASK_SCALE = 10.0  # uniform(-MASK_SCALE, MASK_SCALE), well above typical coefficient magnitude


def pair_key(a, b):
    return "|".join(sorted([a, b]))


def pairwise_key_path(bank_name):
    return os.path.join(PAIRWISE_KEY_DIR, f"{bank_name}.json")


def load_pairwise_keys(bank_name):
    """This bank's pair secrets only (scripts/generate_pairwise_keys.py)."""
    with open(pairwise_key_path(bank_name)) as f:
        return {k: bytes.fromhex(v) for k, v in json.load(f).items()}


def _mask_for_pair(secret, server_round, shapes):
    digest = hmac.new(secret, f"round_{server_round}".encode(), hashlib.sha256).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)
    return [rng.uniform(-MASK_SCALE, MASK_SCALE, size=shape) for shape in shapes]


def compute_mask(bank_name, other_banks, pairwise_keys, server_round, shapes):
    total = [np.zeros(shape) for shape in shapes]
    for other in other_banks:
        secret = pairwise_keys[pair_key(bank_name, other)]
        pair_mask = _mask_for_pair(secret, server_round, shapes)
        sign = 1.0 if bank_name == sorted([bank_name, other])[0] else -1.0
        total = [t + sign * m for t, m in zip(total, pair_mask)]
    return total


def apply_mask(parameters, mask):
    return [p + m for p, m in zip(parameters, mask)]
