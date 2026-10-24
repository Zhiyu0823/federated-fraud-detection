"""
FedProx extension: FedProx (validation-selected mu) vs its matched control
(the same chunked procedure with mu = 0) vs the official FedAvg run, for
every scenario and seed.

All three federated models are scored on the same bank-specific test
populations as the official non-IID comparison (pooled over the three
banks), with thresholds chosen on the shared validation set. Paired
bootstrap: each replicate resamples every bank's test rows (stratified by
bank) once and scores all three models on that same resample.

  FedProx - control   the effect of the proximal term alone
  control - FedAvg    row-order noise (the control skips partial_fit's
                      internal reshuffle; see train_one_epoch_proximal)
  FedProx - FedAvg    what a user switching from FedAvg would see

Relative FPR reduction vs Local uses the pooled Local counts of the latest
official non-IID comparison run (results/noniid_local_comparison/).

    python -m src.experiments.fedprox_comparison --mu 0.01 --run-id <id>
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_NAMES,
    BOOTSTRAP_ITERATIONS,
    MULTI_SEEDS,
    SCENARIO_MODES,
    TARGET_FPR_REDUCTION_PERCENT,
    VALIDATION_PATH,
)
from src.experiments.heldout_partitions import heldout_dir
from src.experiments.noniid_local_comparison import SHORT
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import fraud_scores, select_best_threshold, select_threshold_for_recall

MODELS_ROOT = os.path.join("models", "scenarios_multiseed")
OUT_ROOT = os.path.join("results", "fedprox")
NONIID_ROOT = os.path.join("results", "noniid_local_comparison")
POINTS = ("official", "matched recall")
COMPARISONS = [("FedProx", "Control (mu=0)"), ("Control (mu=0)", "FedAvg"), ("FedProx", "FedAvg")]


def variants(mu):
    return {"FedAvg": "", "Control (mu=0)": "_fedprox_mu0", "FedProx": f"_fedprox_mu{mu:g}"}


def _counts(y, score, threshold, w=None):
    w = np.ones(len(y)) if w is None else w
    pred, pos = score >= threshold, y == 1
    return np.array([w @ (pred & pos), w @ (pred & ~pos), w @ (~pred & pos), w @ (~pred & ~pos)])


def _f1_fpr(c):
    tp, fp, fn, tn = c
    return (2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0), (fp / (fp + tn) if fp + tn else 0.0)


def evaluate_seed_mode(seed, mode, mu, local_rows, rng, iterations):
    scaler = load_scaler(os.path.join(MODELS_ROOT, f"seed_{seed}", mode, "shared_scaler.pkl"))
    X_val, y_val = transform(pd.read_csv(VALIDATION_PATH), scaler)
    banks = {b: transform(pd.read_csv(os.path.join(heldout_dir(seed, mode), f"{b}_test.csv")), scaler) for b in BANK_NAMES}

    models, thresholds, scores = {}, {}, {}
    for name, suffix in variants(mu).items():
        model = joblib.load(os.path.join(MODELS_ROOT, f"seed_{seed}", mode + suffix, "federated_global_sgd.pkl"))
        val = fraud_scores(model, X_val)
        thresholds[name] = {"official": select_best_threshold(y_val, val), "matched recall": select_threshold_for_recall(y_val, val)}
        scores[name] = {b: fraud_scores(model, Xb) for b, (Xb, _) in banks.items()}
        models[name] = model

    rows = []
    for point in POINTS:
        local = local_rows[point]
        local_fpr = local["FP"] / (local["FP"] + local["TN"])
        for name in models:
            c = sum(_counts(yb, scores[name][b], thresholds[name][point]) for b, (_, yb) in banks.items())
            f1, fpr = _f1_fpr(c)
            y_all = np.concatenate([yb for _, yb in banks.values()])
            s_all = np.concatenate([scores[name][b] for b in banks])
            rows.append({
                "seed": seed, "scenario": SHORT[mode], "operating point": point, "model": name,
                "TP": int(c[0]), "FP": int(c[1]), "FN": int(c[2]), "TN": int(c[3]),
                "F1-score": f1, "Recall": c[0] / (c[0] + c[2]), "False Positive Rate": fpr,
                "PR-AUC": average_precision_score(y_all, s_all) if point == "official" else np.nan,
                "FPR reduction vs Local (%)": (local_fpr - fpr) / local_fpr * 100,
            })

    boot = []
    for point in POINTS:
        draws = {pair: {"F1-score": [], "FPR": []} for pair in COMPARISONS}
        observed = {}
        for i in range(iterations + 1):
            weights = {b: (np.ones(len(yb)) if i == 0 else
                           np.bincount(rng.integers(0, len(yb), len(yb)), minlength=len(yb)).astype(float))
                       for b, (_, yb) in banks.items()}
            metric = {name: _f1_fpr(sum(_counts(yb, scores[name][b], thresholds[name][point], weights[b])
                                        for b, (_, yb) in banks.items())) for name in models}
            for a, b_ in COMPARISONS:
                diff = {"F1-score": metric[a][0] - metric[b_][0], "FPR": metric[a][1] - metric[b_][1]}
                if i == 0:
                    observed[(a, b_)] = diff
                else:
                    for k, v in diff.items():
                        draws[(a, b_)][k].append(v)
        for (a, b_), metrics in draws.items():
            for k, values in metrics.items():
                low, high = np.percentile(values, [2.5, 97.5])
                boot.append({
                    "seed": seed, "scenario": SHORT[mode], "operating point": point,
                    "comparison": f"{a} - {b_}", "metric": f"Delta {k}",
                    "observed": observed[(a, b_)][k], "CI 2.5%": low, "CI 97.5%": high,
                    "CI excludes 0": bool(low > 0 or high < 0),
                })
    return rows, boot


def latest_noniid_summary():
    runs = sorted(d for d in os.listdir(NONIID_ROOT) if os.path.isdir(os.path.join(NONIID_ROOT, d, "summary")))
    return os.path.join(NONIID_ROOT, runs[-1], "summary"), runs[-1]


def summarise(rows, boot):
    df = pd.DataFrame(rows)
    out = []
    for (scenario, point, model), sub in df.groupby(["scenario", "operating point", "model"], sort=False):
        row = {"scenario": scenario, "operating point": point, "model": model, "seeds": len(sub)}
        for metric in ["F1-score", "Recall", "False Positive Rate", "FP", "PR-AUC", "FPR reduction vs Local (%)"]:
            values = sub[metric].dropna()
            if len(values):
                row[f"{metric} mean"], row[f"{metric} sd"] = float(values.mean()), float(values.std(ddof=1))
        if model == "FedProx":
            reductions = sub["FPR reduction vs Local (%)"]
            row["seeds meeting target"] = int((reductions >= TARGET_FPR_REDUCTION_PERCENT).sum())
        out.append(row)
    significance = []
    keys = ["scenario", "operating point", "comparison", "metric"]
    for key, sub in pd.DataFrame(boot).groupby(keys, sort=False):
        significance.append({
            **dict(zip(keys, key)), "seeds": len(sub),
            "mean observed difference": float(sub["observed"].mean()),
            "CI above 0 (seeds)": int((sub["CI 2.5%"] > 0).sum()),
            "CI below 0 (seeds)": int((sub["CI 97.5%"] < 0).sum()),
        })
    return pd.DataFrame(out), pd.DataFrame(significance)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mu", type=float, required=True)
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("fedprox_%Y%m%dT%H%M%SZ"))
    parser.add_argument("--iterations", type=int, default=BOOTSTRAP_ITERATIONS)
    args = parser.parse_args()

    summary_dir, noniid_run = latest_noniid_summary()
    pooled = pd.read_csv(os.path.join(summary_dir, "pooled_results.csv"))
    local = pooled[pooled["model"].str.startswith("Local")]

    rows, boot = [], []
    for seed in MULTI_SEEDS:
        rng = np.random.default_rng(seed)
        for mode in SCENARIO_MODES:
            local_rows = {p: local[(local["seed"] == seed) & (local["scenario"] == SHORT[mode]) & (local["operating point"] == p)].iloc[0]
                          for p in POINTS}
            r, b = evaluate_seed_mode(seed, mode, args.mu, local_rows, rng, args.iterations)
            rows += r
            boot += b
            print(f"seed {seed} {SHORT[mode]}: done", flush=True)

    out = os.path.join(OUT_ROOT, args.run_id)
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "pooled_by_seed.csv"), index=False)
    pd.DataFrame(boot).to_csv(os.path.join(out, "bootstrap_by_seed.csv"), index=False)
    summary, significance = summarise(rows, boot)
    summary.to_csv(os.path.join(out, "summary_mean_sd.csv"), index=False)
    significance.to_csv(os.path.join(out, "bootstrap_summary.csv"), index=False)
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({
            "run_id": args.run_id, "mu": args.mu, "seeds": MULTI_SEEDS, "scenarios": SCENARIO_MODES,
            "local_baseline_from": noniid_run, "bootstrap_iterations": args.iterations,
            "variants": variants(args.mu), "comparisons": [f"{a} - {b}" for a, b in COMPARISONS],
        }, f, indent=2)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
