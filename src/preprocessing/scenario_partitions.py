"""
Institutional partition scenarios for Dataset 1.

Every scenario starts from the same official training portion (train.csv),
so the source data, splits, preprocessing and final common test set are
shared. Only the way rows are assigned to Bank A, B and C differs.

Definitions
  iid              Stratified, equal-size banks. This is the official
                   partition, read from data/dataset1/processed and left
                   unchanged. Its statistics are recorded for comparison.
  non_iid_quantity Stratified random shares of 20%, 50% and 30%. Fraud rate
                   and Amount distribution are left to chance, which keeps
                   them close to the global values.
  non_iid_label    Equal-size banks with fraud counts set to 0.05%, 0.17%
                   and 0.25% of each bank. Legitimate rows fill the rest.
                   Rows are random, so Amount distribution stays balanced.
  non_iid_feature  Equal-size banks formed by sorting all rows by Amount and
                   taking contiguous blocks. Bank A holds the lowest-value
                   transactions and Bank C the highest. Fraud counts vary as
                   a side effect and are reported.
  non_iid_combined Stress test: 20/50/30 sizes, label targets and Amount
                   blocks within each class. Reported as a combined stress
                   test, not as the only non-IID definition.

Each non-IID scenario is written to data/dataset1/scenarios/<mode>/ with a
manifest and a statistics file. Verification compares achieved values with
the intended skew.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    TRAIN_PATH,
    BANK_NAMES,
    RANDOM_STATE,
    TARGET_COLUMN,
    NON_IID_SIZE_RATIOS,
    NON_IID_LABEL_FRAUD_RATES,
    NON_IID_FEATURE_SKEW_COLUMN,
    OFFICIAL_BANK_DIR,
    SCENARIO_DATA_DIR,
    SCENARIO_RESULTS_DIR,
    SEED_TAG,
)

SCENARIO_ROOT = SCENARIO_DATA_DIR
SCENARIO_RESULTS_ROOT = SCENARIO_RESULTS_DIR
NON_IID_MODES = ["non_iid_quantity", "non_iid_label", "non_iid_feature", "non_iid_combined"]
TOLERANCE_SIZE_SHARE_PP = 0.5
TOLERANCE_RATE_PP = 0.02


def stratified_shares(df, ratios):
    remaining = df
    shares = []
    total = sum(ratios)
    for index in range(len(ratios)):
        if index == len(ratios) - 1:
            shares.append(remaining)
            break
        left = sum(ratios[index:]) / total
        share, remaining = train_test_split(
            remaining,
            train_size=(ratios[index] / total) / left,
            random_state=RANDOM_STATE,
            stratify=remaining[TARGET_COLUMN],
        )
        shares.append(share)
    return shares


def build_quantity(train):
    shares = stratified_shares(train, NON_IID_SIZE_RATIOS)
    return {bank: df for bank, df in zip(BANK_NAMES, shares)}, {}


def _largest_equal_size(n_legit, n_fraud, rates):
    for size in range(min(n_legit + n_fraud, 10**9) // 3, 0, -1):
        frauds = [round(size * r) for r in rates]
        if sum(frauds) <= n_fraud and sum(size - f for f in frauds) <= n_legit:
            return size, frauds
    raise ValueError("Cannot satisfy label targets with available rows")


def build_label(train):
    fraud = train[train[TARGET_COLUMN] == 1].sample(frac=1.0, random_state=RANDOM_STATE)
    legit = train[train[TARGET_COLUMN] == 0].sample(frac=1.0, random_state=RANDOM_STATE)
    size, frauds = _largest_equal_size(len(legit), len(fraud), NON_IID_LABEL_FRAUD_RATES)

    partitions = {}
    f_cursor = 0
    l_cursor = 0
    for bank, f_count in zip(BANK_NAMES, frauds):
        l_count = size - f_count
        block = pd.concat([
            fraud.iloc[f_cursor:f_cursor + f_count],
            legit.iloc[l_cursor:l_cursor + l_count],
        ]).sample(frac=1.0, random_state=RANDOM_STATE)
        partitions[bank] = block
        f_cursor += f_count
        l_cursor += l_count
    manifest = {
        "rows_per_bank_target": size,
        "unused_fraud_rows": int(len(fraud) - f_cursor),
        "unused_legit_rows": int(len(legit) - l_cursor),
    }
    return partitions, manifest


def _contiguous_blocks(df, sizes):
    ordered = df.sort_values(by=NON_IID_FEATURE_SKEW_COLUMN, kind="stable")
    blocks = {}
    cursor = 0
    for bank, count in zip(BANK_NAMES, sizes):
        blocks[bank] = ordered.iloc[cursor:cursor + count]
        cursor += count
    return blocks, cursor


def build_feature(train):
    n = len(train)
    base = n // 3
    sizes = [base, base, n - 2 * base]
    blocks, used = _contiguous_blocks(train, sizes)
    return blocks, {"skew_column": NON_IID_FEATURE_SKEW_COLUMN, "rows_used": used}


def build_combined(train):
    fraud = train[train[TARGET_COLUMN] == 1]
    legit = train[train[TARGET_COLUMN] == 0]
    ratios = np.array(NON_IID_SIZE_RATIOS)
    weights = ratios * np.array(NON_IID_LABEL_FRAUD_RATES)
    fraud_counts = np.floor(len(fraud) * weights / weights.sum()).astype(int)
    fraud_counts[-1] = len(fraud) - fraud_counts[:-1].sum()
    legit_counts = np.floor(len(legit) * ratios).astype(int)
    legit_counts[-1] = len(legit) - legit_counts[:-1].sum()

    fraud_blocks, _ = _contiguous_blocks(fraud, fraud_counts)
    legit_blocks, _ = _contiguous_blocks(legit, legit_counts)
    partitions = {
        bank: pd.concat([fraud_blocks[bank], legit_blocks[bank]]).sample(frac=1.0, random_state=RANDOM_STATE)
        for bank in BANK_NAMES
    }
    return partitions, {
        "skew_column": NON_IID_FEATURE_SKEW_COLUMN,
        "fraud_counts_target": fraud_counts.tolist(),
        "legit_counts_target": legit_counts.tolist(),
    }


def build_iid(train):
    shares = stratified_shares(train, [1, 1, 1])
    return {bank: df for bank, df in zip(BANK_NAMES, shares)}, {"seeded": True}


BUILDERS = {
    "non_iid_quantity": build_quantity,
    "non_iid_label": build_label,
    "non_iid_feature": build_feature,
    "non_iid_combined": build_combined,
}


def bank_stats(partitions, total_rows):
    stats = {}
    for bank in BANK_NAMES:
        df = partitions[bank]
        fraud = int((df[TARGET_COLUMN] == 1).sum())
        amount = df[NON_IID_FEATURE_SKEW_COLUMN]
        stats[bank] = {
            "records": int(len(df)),
            "share_of_used_rows_percent": round(len(df) / total_rows * 100, 4),
            "fraud_records": fraud,
            "legitimate_records": int(len(df) - fraud),
            "fraud_rate_percent": round(fraud / len(df) * 100, 4),
            "amount": {
                "count": int(amount.count()),
                "mean": round(float(amount.mean()), 4),
                "median": round(float(amount.median()), 4),
                "std": round(float(amount.std()), 4),
                "min": round(float(amount.min()), 4),
                "max": round(float(amount.max()), 4),
            },
        }
    return stats


def verify(mode, stats):
    checks = []
    shares = [stats[b]["share_of_used_rows_percent"] for b in BANK_NAMES]
    rates = [stats[b]["fraud_rate_percent"] for b in BANK_NAMES]
    medians = [stats[b]["amount"]["median"] for b in BANK_NAMES]

    if mode in ("non_iid_quantity", "non_iid_combined"):
        target = [r * 100 for r in NON_IID_SIZE_RATIOS]
        ok = all(abs(s - t) <= TOLERANCE_SIZE_SHARE_PP for s, t in zip(shares, target))
        checks.append({"check": "size shares match 20/50/30", "achieved": shares, "target": target, "pass": ok})
    if mode in ("non_iid_label", "non_iid_combined"):
        target = [r * 100 for r in NON_IID_LABEL_FRAUD_RATES]
        ok = all(abs(r - t) <= TOLERANCE_RATE_PP for r, t in zip(rates, target))
        checks.append({"check": "fraud rates match 0.05/0.17/0.25%", "achieved": rates, "target": target, "pass": ok})
    if mode in ("non_iid_feature", "non_iid_combined"):
        ok = medians[0] < medians[1] < medians[2]
        checks.append({"check": "Amount median increases A < B < C", "achieved": medians, "target": "increasing", "pass": ok})
    if mode == "non_iid_quantity":
        spread = max(rates) - min(rates)
        checks.append({"check": "fraud rates stay close (no label skew)", "achieved_spread_pp": round(spread, 4), "pass": spread <= 0.05})
    return checks


def write_scenario(mode, partitions, extra, total_rows):
    folder = os.path.join(SCENARIO_ROOT, mode)
    os.makedirs(folder, exist_ok=True)
    for bank in BANK_NAMES:
        partitions[bank].to_csv(os.path.join(folder, f"{bank}_train.csv"), index=False)

    stats = bank_stats(partitions, total_rows)
    checks = verify(mode, stats)
    manifest = {
        "mode": mode,
        "random_seed": RANDOM_STATE,
        "source": TRAIN_PATH,
        "definition": {
            "size_ratios": NON_IID_SIZE_RATIOS if mode in ("non_iid_quantity", "non_iid_combined") else None,
            "label_fraud_rates": NON_IID_LABEL_FRAUD_RATES if mode in ("non_iid_label", "non_iid_combined") else None,
            "feature_skew_column": NON_IID_FEATURE_SKEW_COLUMN if mode in ("non_iid_feature", "non_iid_combined") else None,
        },
        "extra": extra,
        "total_rows_used": total_rows,
        "per_bank": stats,
        "verification": checks,
        "all_checks_pass": all(c["pass"] for c in checks),
    }
    with open(os.path.join(folder, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def iid_statistics():
    """Statistics for the official IID partitions, read without modifying them."""
    partitions = {bank: pd.read_csv(f"{OFFICIAL_BANK_DIR}/{bank}_train.csv") for bank in BANK_NAMES}
    total = sum(len(df) for df in partitions.values())
    stats = bank_stats(partitions, total)
    return {"mode": "iid", "random_seed": RANDOM_STATE, "per_bank": stats, "total_rows_used": total}


def main_seeded():
    train = pd.read_csv(TRAIN_PATH)
    summary = {}
    for mode in ["iid"] + NON_IID_MODES:
        builder = build_iid if mode == "iid" else BUILDERS[mode]
        partitions, extra = builder(train)
        total = sum(len(df) for df in partitions.values())
        manifest = write_scenario(mode, partitions, extra, total)
        summary[mode] = {"all_checks_pass": manifest["all_checks_pass"], "total_rows_used": total}
        print(SEED_TAG, mode, "rows used:", total, "checks pass:", manifest["all_checks_pass"], flush=True)
    print(json.dumps(summary, indent=2))


def main():
    if SEED_TAG:
        return main_seeded()
    train = pd.read_csv(TRAIN_PATH)
    os.makedirs(SCENARIO_RESULTS_ROOT, exist_ok=True)

    iid_folder = os.path.join(SCENARIO_RESULTS_ROOT, "iid")
    os.makedirs(iid_folder, exist_ok=True)
    iid_report = iid_statistics()
    with open(os.path.join(iid_folder, "partition_stats.json"), "w") as f:
        json.dump(iid_report, f, indent=2)

    summary = {}
    for mode in NON_IID_MODES:
        partitions, extra = BUILDERS[mode](train)
        total = sum(len(df) for df in partitions.values())
        manifest = write_scenario(mode, partitions, extra, total)
        summary[mode] = {"all_checks_pass": manifest["all_checks_pass"], "total_rows_used": total}
        print(mode, "rows used:", total, "checks pass:", manifest["all_checks_pass"], flush=True)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
