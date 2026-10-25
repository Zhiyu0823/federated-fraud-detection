"""
Pairwise-masking secure aggregation for the federated SGD updates
(opt-in: SECURE_AGGREGATION=1).

Each bank sends its sample-weighted update n_k * w_k encoded as fixed-point
integers modulo 2^64 plus a mask. Every pair of banks shares one secret,
agreed by Diffie-Hellman between the two (see DH_PRIVATE_DIR below and
scripts/generate_dh_keys.py), so neither the server nor the third bank
can obtain it; from it both derive the same
uniformly random mask for the round, which the lexically first bank adds
and the other subtracts. Summed over all banks, every pairwise mask cancels
exactly (modular arithmetic, no rounding), so the server recovers
sum_k n_k * w_k, divides by sum_k n_k and obtains the FedAvg weighted
average - while each single masked update is a uniform value modulo 2^64,
revealing nothing about that bank's update on its own.

  encoding   round(x * 2^FIXED_POINT_BITS) as two's-complement int64 in a
             uint64 array; weighted values stay far below 2^63
  precision  2^-24 per weighted value, ~1e-11 in the averaged parameters

Limits (prototype, disclosed): every bank must take part in every round
(a missing bank leaves masks uncancelled; that round is skipped - production
protocols recover with threshold secret sharing); the per-bank update-size
check moves to the aggregate, since the server cannot see single updates;
the sample counts n_k are still sent in clear, as in FedAvg.
"""

import hashlib
import hmac
import os

import numpy as np

# Pairwise secrets come from Diffie-Hellman key agreement (X25519), so no
# party ever holds another pair's secret - there is no central key file:
#   config/auth/dh/<bank>_private.pem   that bank's private key; only it reads it
#   config/auth/dh_public/<bank>.pub    its public key, published to the others
# Each pair derives its secret from one side's private key and the other
# side's public key (HKDF-SHA256, bound to the pair's names). In this
# simulation the public-key folder stands in for keys relayed by the server;
# a deployment must authenticate those public keys (e.g. certificates), or a
# relay that swapped them could sit in the middle.
DH_PRIVATE_DIR = os.path.join("config", "auth", "dh")
DH_PUBLIC_DIR = os.path.join("config", "auth", "dh_public")
FIXED_POINT_BITS = 24
SCALE = float(2 ** FIXED_POINT_BITS)
UINT64_MAX = np.iinfo(np.uint64).max


def pair_key(a, b):
    return "|".join(sorted([a, b]))


def private_key_path(bank_name):
    return os.path.join(DH_PRIVATE_DIR, f"{bank_name}_private.pem")


def public_key_path(bank_name):
    return os.path.join(DH_PUBLIC_DIR, f"{bank_name}.pub")


def generate_key_pair(bank_name):
    """Run by the bank itself: new X25519 key pair, private half kept, public half published."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey

    private = X25519PrivateKey.generate()
    os.makedirs(DH_PRIVATE_DIR, exist_ok=True)
    os.makedirs(DH_PUBLIC_DIR, exist_ok=True)
    with open(private_key_path(bank_name), "wb") as f:
        f.write(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption()))
    with open(public_key_path(bank_name), "wb") as f:
        f.write(private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw))


def derive_pair_secret(own_private_key, other_public_bytes, bank_name, other_bank):
    """32-byte pair secret: X25519 shared value through HKDF-SHA256, bound to both bank names."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    shared = own_private_key.exchange(X25519PublicKey.from_public_bytes(other_public_bytes))
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None,
                info=f"fyp-secagg|{pair_key(bank_name, other_bank)}".encode()).derive(shared)


def load_pairwise_keys(bank_name, all_banks=None):
    """
    Client side: this bank's pair secrets, derived from its OWN private key and
    the other banks' PUBLIC keys. Nothing it reads lets it compute a pair it is
    not part of.
    """
    from cryptography.hazmat.primitives import serialization

    from config.config import BANK_NAMES

    with open(private_key_path(bank_name), "rb") as f:
        private = serialization.load_pem_private_key(f.read(), password=None)
    secrets = {}
    for other in all_banks or BANK_NAMES:
        if other == bank_name:
            continue
        with open(public_key_path(other), "rb") as f:
            secrets[pair_key(bank_name, other)] = derive_pair_secret(private, f.read(), bank_name, other)
    return secrets


def _pair_mask(secret, server_round, shapes):
    """Uniform uint64 masks, the same for both banks of a pair, new every round."""
    digest = hmac.new(secret, f"round_{server_round}".encode(), hashlib.sha256).digest()
    rng = np.random.default_rng(int.from_bytes(digest, "big"))
    return [rng.integers(0, UINT64_MAX, size=shape, dtype=np.uint64, endpoint=True) for shape in shapes]


def clip_update(parameters, global_parameters, max_norm):
    """
    Bank side, before masking: limits ||w_local - w_global|| to max_norm, since
    the server can no longer check a single bank's update. Returns
    (parameters, original update norm). This contains honest-but-faulty
    updates (bugs, numerical blow-ups); a malicious bank could skip it, and
    proving the bound without revealing the update would need zero-knowledge
    range proofs (future work).
    """
    deltas = [np.asarray(p, dtype=np.float64) - np.asarray(g, dtype=np.float64)
              for p, g in zip(parameters, global_parameters)]
    norm = float(np.sqrt(sum((d ** 2).sum() for d in deltas)))
    if norm <= max_norm:
        return parameters, norm
    scale = max_norm / norm
    clipped = [np.asarray(g, dtype=np.float64) + d * scale for g, d in zip(global_parameters, deltas)]
    return [c.astype(np.asarray(p).dtype) for c, p in zip(clipped, parameters)], norm


def encode(parameters, weight):
    """weight * parameters as fixed-point int64, reinterpreted as uint64 (mod 2^64)."""
    return [np.round(np.asarray(p, dtype=np.float64) * weight * SCALE).astype(np.int64).view(np.uint64)
            for p in parameters]


def decode(values):
    """Inverse of encode for a (summed) uint64 array: back to float."""
    return [np.asarray(v, dtype=np.uint64).view(np.int64).astype(np.float64) / SCALE for v in values]


def mask_update(bank_name, all_banks, parameters, num_examples, pairwise_keys, server_round):
    """What a bank sends: encode(n_k * w_k) plus its pairwise masks, modulo 2^64."""
    masked = encode(parameters, num_examples)
    shapes = [m.shape for m in masked]
    for other in all_banks:
        if other == bank_name:
            continue
        pair_mask = _pair_mask(pairwise_keys[pair_key(bank_name, other)], server_round, shapes)
        first = bank_name == sorted([bank_name, other])[0]
        with np.errstate(over="ignore"):
            masked = [m + pm if first else m - pm for m, pm in zip(masked, pair_mask)]
    return masked


def unmask_average(masked_updates, total_examples):
    """Server side: sum the masked updates (masks cancel), decode, divide by sum n_k."""
    with np.errstate(over="ignore"):
        summed = [np.sum(np.stack(layer), axis=0, dtype=np.uint64) for layer in zip(*masked_updates)]
    return [s / total_examples for s in decode(summed)]
