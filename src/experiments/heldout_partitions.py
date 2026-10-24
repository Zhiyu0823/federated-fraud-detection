"""
Bank-specific held-out TEST populations for the non-IID local-comparison
experiment (src/experiments/noniid_local_comparison.py).

Every scenario rule in src/preprocessing/scenario_partitions.py is a
deterministic row assignment (no fitted model, no feature transformation).
Here the same rule is applied to common_test.csv, but every parameter it
needs is taken from that seed's TRAINING partition - nothing is re-derived
from the test rows:

  iid               stratified equal thirds (fixed ratios, original builder)
  non_iid_quantity  stratified 20/50/30 shares (fixed config ratios, original builder)
  non_iid_label     within each class, rows are assigned at random (seeded)
                    in the proportions that class has across the banks'
                    training partitions, so each bank's test prevalence
                    follows its training prevalence
  non_iid_feature   Amount boundaries = the largest Amount in Bank A's and
                    Bank B's training partitions; a test row goes to the
                    first bank whose boundary it does not exceed
  non_iid_combined  the same Amount-boundary rule, with separate boundaries
                    for fraud and legitimate rows (as the training rule
                    sorts each class separately)

Label-based assignment (label / combined) is inherent to simulating
institutions with different fraud prevalence: test labels only decide
which bank's population a row belongs to and are never used to choose an
epoch, round or threshold (those use validation.csv). Rows whose Amount
equals a boundary all go to the lower bank, so achieved shares can differ
slightly from the training shares; both are recorded in the manifest.
Written to data/dataset1/noniid_local_comparison/seed_<n>/<mode>/.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_NAMES,
    BANK_TRAIN_PATHS,
    COMMON_TEST_PATH,
    NON_IID_FEATURE_SKEW_COLUMN,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from src.preprocessing.scenario_partitions import build_iid, build_quantity

HELDOUT_ROOT = os.path.join("data", "dataset1", "noniid_local_comparison")
AMOUNT = NON_IID_FEATURE_SKEW_COLUMN


def heldout_dir(seed, mode):
    return os.path.join(HELDOUT_ROOT, f"seed_{seed}", mode)


def _amount_boundaries(train, rows_of):
    """Largest Amount of Bank A's and Bank B's training rows (selected by rows_of)."""
    return [float(rows_of(train[bank])[AMOUNT].max()) for bank in BANK_NAMES[:-1]]


def _assign_by_amount(df, boundaries):
    position = np.searchsorted(np.asarray(boundaries), df[AMOUNT].to_numpy(), side="left")
    return {bank: df[position == index] for index, bank in enumerate(BANK_NAMES)}


def _assign_by_class_shares(df, shares):
    rng = np.random.default_rng([RANDOM_STATE, 20261017])
    parts = {bank: [] for bank in BANK_NAMES}
    for label, share in shares.items():
        rows = df[df[TARGET_COLUMN] == label]
        rows = rows.iloc[rng.permutation(len(rows))]
        cuts = np.round(np.cumsum(share)[:-1] * len(rows)).astype(int)
        for bank, block in zip(BANK_NAMES, np.split(np.arange(len(rows)), cuts)):
            parts[bank].append(rows.iloc[block])
    return {bank: pd.concat(blocks) for bank, blocks in parts.items()}


def build_bank_tests(mode):
    """Bank-specific test sets for `mode` (seed in RANDOM_STATE). Returns (partitions, manifest)."""
    test = pd.read_csv(COMMON_TEST_PATH)
    train = {bank: pd.read_csv(BANK_TRAIN_PATHS[bank]) for bank in BANK_NAMES}
    is_fraud = lambda df: df[df[TARGET_COLUMN] == 1]  # noqa: E731
    is_legit = lambda df: df[df[TARGET_COLUMN] == 0]  # noqa: E731

    if mode == "iid":
        partitions, _ = build_iid(test)
        rule = {"rule": "original IID builder (fixed equal ratios)"}
    elif mode == "non_iid_quantity":
        partitions, _ = build_quantity(test)
        rule = {"rule": "original quantity builder (fixed config ratios)"}
    elif mode == "non_iid_label":
        shares = {label: np.array([float((train[b][TARGET_COLUMN] == label).sum()) for b in BANK_NAMES])
                  for label in (1, 0)}
        shares = {label: s / s.sum() for label, s in shares.items()}
        partitions = _assign_by_class_shares(test, shares)
        rule = {"rule": "class-conditional random assignment with training class shares",
                "fraud_shares_from_training": shares[1].round(6).tolist(),
                "legit_shares_from_training": shares[0].round(6).tolist()}
    elif mode == "non_iid_feature":
        boundaries = _amount_boundaries(train, lambda df: df)
        partitions = _assign_by_amount(test, boundaries)
        rule = {"rule": "Amount boundaries from training partitions", "amount_boundaries": boundaries}
    elif mode == "non_iid_combined":
        fraud_bounds = _amount_boundaries(train, is_fraud)
        legit_bounds = _amount_boundaries(train, is_legit)
        fraud_parts = _assign_by_amount(is_fraud(test), fraud_bounds)
        legit_parts = _assign_by_amount(is_legit(test), legit_bounds)
        partitions = {b: pd.concat([fraud_parts[b], legit_parts[b]]) for b in BANK_NAMES}
        rule = {"rule": "per-class Amount boundaries from training partitions",
                "fraud_amount_boundaries": fraud_bounds, "legit_amount_boundaries": legit_bounds}
    else:
        raise ValueError(f"Unknown scenario {mode!r}")

    folder = heldout_dir(RANDOM_STATE, mode)
    os.makedirs(folder, exist_ok=True)
    train_total = sum(len(df) for df in train.values())
    stats = {}
    for bank in BANK_NAMES:
        df = partitions[bank]
        df.to_csv(os.path.join(folder, f"{bank}_test.csv"), index=False)
        fraud = int((df[TARGET_COLUMN] == 1).sum())
        stats[bank] = {
            "records": int(len(df)), "fraud": fraud, "legitimate": int(len(df) - fraud),
            "fraud_rate_percent": round(fraud / len(df) * 100, 4) if len(df) else None,
            "amount_median": round(float(df[AMOUNT].median()), 4) if len(df) else None,
            "share_of_test_percent": round(len(df) / len(test) * 100, 2),
            "training_share_percent": round(len(train[bank]) / train_total * 100, 2),
            "training_fraud_rate_percent": round(float(train[bank][TARGET_COLUMN].mean()) * 100, 4),
            "training_amount_median": round(float(train[bank][AMOUNT].median()), 4),
        }

    manifest = {"mode": mode, "seed": RANDOM_STATE, "source": COMMON_TEST_PATH, **rule,
                "parameters_from": "training partition of this seed and scenario",
                "rows_used": sum(s["records"] for s in stats.values()), "rows_in_common_test": int(len(test)),
                "per_bank": stats}
    if manifest["rows_used"] != len(test):
        raise RuntimeError(f"{mode}: bank test sets cover {manifest['rows_used']} of {len(test)} rows")
    with open(os.path.join(folder, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return partitions, manifest
