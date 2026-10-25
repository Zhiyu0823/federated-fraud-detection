"""
Differential-privacy extension experiment: the privacy-utility trade-off.

For every epsilon in DP_EPSILON_GRID and every seed, the federated SGD
model is trained on the IID baseline partition with each bank clipping its
update to DP_CLIP_NORM and adding calibrated Gaussian noise
(src/utils/differential_privacy.py - bank-level DP, not record-level), then
evaluated with the standard protocol (round and threshold on validation,
test scored once). The no-DP reference is the existing FedAvg IID run of the
same seed. Nothing official is touched: runs write to "iid_dp_eps<e>" folders.

Writes results/dp/<run_id>/: dp_by_seed.csv, dp_summary.csv,
epsilon_f1_curve.png and manifest.json.

    python -m scripts.run_dp
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from config.config import DP_CLIP_NORM, DP_DELTA, DP_EPSILON_GRID, MULTI_SEEDS, NUM_ROUNDS  # noqa: E402
from scripts.run_all_experiments import Runner  # noqa: E402
from src.utils.differential_privacy import noise_multiplier_for  # noqa: E402
from src.utils.evaluation import fpr_from_counts  # noqa: E402

SCENARIO = "iid"
SEEDS_ROOT = os.path.join(ROOT, "results", "scenarios_multiseed")


def result_dir(seed, epsilon):
    suffix = "" if epsilon is None else f"_dp_eps{epsilon:g}"
    return os.path.join(SEEDS_ROOT, f"seed_{seed}", SCENARIO + suffix)


def log_dir(seed, epsilon):
    return os.path.join(ROOT, "logs", "scenarios_multiseed", f"seed_{seed}", f"{SCENARIO}_dp_eps{epsilon:g}")


def row_for(seed, epsilon):
    final = pd.read_csv(os.path.join(result_dir(seed, epsilon), "federated_final_results.csv")).iloc[0]
    row = {
        "seed": seed, "epsilon": "no DP" if epsilon is None else epsilon,
        "noise multiplier z": None if epsilon is None else noise_multiplier_for(epsilon, NUM_ROUNDS, DP_DELTA),
        "F1-score": float(final["F1-score"]), "Recall": float(final["Recall"]), "Precision": float(final["Precision"]),
        "False Positive Rate": fpr_from_counts(final["FP"], final["TN"]), "FP": int(final["FP"]),
        "PR-AUC": float(final["PR-AUC"]), "ROC-AUC": float(final["ROC-AUC"]),
        "Selected round": int(final["Selected Round"]),
    }
    if epsilon is not None:
        comm = pd.read_csv(os.path.join(log_dir(seed, epsilon), "communication_log.csv"))
        row["Rejected updates"] = int(comm["event_type"].str.endswith("_REJECTED").sum())
    return row


def plot(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dp = summary[summary["epsilon"] != "no DP"].copy()
    dp["epsilon"] = dp["epsilon"].astype(float)
    reference = summary[summary["epsilon"] == "no DP"].iloc[0]

    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    ax.errorbar(dp["epsilon"], dp["F1-score mean"], yerr=dp["F1-score sd"], color="#2f5578", marker="o",
                capsize=4, linewidth=2, label="Federated SGD with bank-level DP (mean ± SD, 3 seeds)")
    ax.axhline(reference["F1-score mean"], color="#56677a", linestyle="--", linewidth=1.2,
               label=f"No DP (F1 {reference['F1-score mean']:.3f})")
    ax.axhline(0.60, color="#2b8a7e", linestyle=":", linewidth=1.2, label="Reference F1 0.60")
    ax.set_xscale("log")
    ax.set_xlabel("Privacy budget ε (log scale; δ = 1e-5, 20 rounds; smaller = more private)")
    ax.set_ylabel("Test F1 (validation-selected round and threshold)")
    ax.set_ylim(0, 1)
    ax.set_title("Privacy-utility trade-off: IID baseline, clipping C = 1.0", fontsize=11)
    ax.grid(True, which="both", color="#dde3ea", linewidth=0.6)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=MULTI_SEEDS)
    args = parser.parse_args()

    runner = Runner(argparse.Namespace(output_root=None, rounds=None))
    out = os.path.join(ROOT, "results", "dp", runner.run_id)
    os.makedirs(out, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()

    for epsilon in DP_EPSILON_GRID:
        for seed in args.seeds:
            env = runner.env(EXP_SEED=seed, FL_SCENARIO=SCENARIO, DP_EPSILON=f"{epsilon:g}")
            tag = f"dp eps={epsilon:g} seed {seed}"
            runner.federated(f"{tag} federated", env)
            runner.run(f"{tag} evaluation", "src.federated.evaluate_scenario", env)

    rows = [row_for(seed, None) for seed in args.seeds]
    rows += [row_for(seed, e) for e in DP_EPSILON_GRID for seed in args.seeds]
    by_seed = pd.DataFrame(rows)
    by_seed.to_csv(os.path.join(out, "dp_by_seed.csv"), index=False)

    summary = []
    for epsilon, sub in by_seed.groupby("epsilon", sort=False):
        row = {"epsilon": epsilon, "noise multiplier z": sub["noise multiplier z"].iloc[0], "seeds": len(sub)}
        for metric in ["F1-score", "Recall", "Precision", "False Positive Rate", "FP", "PR-AUC", "ROC-AUC"]:
            row[f"{metric} mean"], row[f"{metric} sd"] = float(sub[metric].mean()), float(sub[metric].std(ddof=1))
        if "Rejected updates" in sub:
            row["Rejected updates (total)"] = int(sub["Rejected updates"].fillna(0).sum())
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(out, "dp_summary.csv"), index=False)
    plot(summary, os.path.join(out, "epsilon_f1_curve.png"))

    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump({
            "run_id": runner.run_id, "started": started, "finished": datetime.now(timezone.utc).isoformat(),
            "scenario": SCENARIO, "seeds": args.seeds, "epsilon_grid": DP_EPSILON_GRID, "delta": DP_DELTA,
            "clip_norm": DP_CLIP_NORM, "rounds": NUM_ROUNDS,
            "privacy_unit": "bank-level: any change to one bank's whole partition, over all rounds (not record-level)",
            "mechanism": "clip update delta to C, add N(0, (z*2C)^2) per coordinate at the bank; RDP accountant",
            "steps": runner.steps,
        }, f, indent=2)
    print(f"Done: {out}", flush=True)


if __name__ == "__main__":
    main()
