"""
FedProx extension experiment, end to end. Nothing official is touched:
every run writes to "<scenario>_fedprox_mu<mu>" folders and its own logs.

  1. mu selection (validation only, decided before any test result):
     candidates FEDPROX_MU_GRID, seed 42, the four non-IID scenarios; for each
     run take the validation PR-AUC of its selected round, average over the
     scenarios, keep the highest. Means within MU_TIE of the best count as a
     tie, broken toward the smaller mu (closer to FedAvg).
  2. Final runs for the selected mu and for its matched control (mu = 0, the
     same chunked procedure without the proximal pull): every scenario and seed.
  3. Comparisons: src/experiments/fedprox_comparison.py (FedProx vs control
     vs official FedAvg) and src/experiments/noniid_local_comparison.py with
     the FedProx models (bank-level, vs Local).

    python -m scripts.run_fedprox
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from config.config import FEDPROX_MU_GRID, MULTI_SEEDS, SCENARIO_MODES  # noqa: E402
from scripts.run_all_experiments import Runner  # noqa: E402

NON_IID = [m for m in SCENARIO_MODES if m != "iid"]
SELECTION_SEED = MULTI_SEEDS[0]
MU_TIE = 0.001  # rule constant: mean validation PR-AUC differences below this are ties


def fl_dir(seed, mode, mu):
    return os.path.join(ROOT, "results", "scenarios_multiseed", f"seed_{seed}", f"{mode}_fedprox_mu{mu:g}")


def train(runner, seed, mode, mu):
    env = runner.env(EXP_SEED=seed, FL_SCENARIO=mode, FL_STRATEGY="fedprox", FEDPROX_MU=f"{mu:g}")
    tag = f"fedprox mu={mu:g} seed {seed} {mode}"
    runner.federated(f"{tag} federated", env)
    runner.run(f"{tag} evaluation", "src.federated.evaluate_scenario", env)


def selected_validation_pr_auc(seed, mode, mu):
    curve = pd.read_csv(os.path.join(fl_dir(seed, mode, mu), "federated_results.csv"))
    return float(curve[curve["Selected"].astype(str) == "True"]["PR-AUC"].iloc[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=MULTI_SEEDS)
    args = parser.parse_args()

    runner = Runner(argparse.Namespace(output_root=None, rounds=None))
    out = os.path.join(ROOT, "results", "fedprox", runner.run_id)
    os.makedirs(out, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    print(f"FedProx run {runner.run_id}; step output in {runner.output_dir}", flush=True)

    # 1. mu selection on validation
    done = set()
    grid = []
    for mu in FEDPROX_MU_GRID:
        for mode in NON_IID:
            train(runner, SELECTION_SEED, mode, mu)
            done.add((SELECTION_SEED, mode, mu))
            grid.append({"mu": mu, "scenario": mode, "validation PR-AUC (selected round)":
                         selected_validation_pr_auc(SELECTION_SEED, mode, mu)})
    grid_df = pd.DataFrame(grid)
    means = grid_df.groupby("mu")["validation PR-AUC (selected round)"].mean().sort_index()
    best = means.max()
    selected = float(min(mu for mu, value in means.items() if best - value < MU_TIE))
    grid_df.to_csv(os.path.join(out, "mu_grid.csv"), index=False)
    with open(os.path.join(out, "mu_selection.json"), "w") as f:
        json.dump({
            "rule": f"highest mean validation PR-AUC over the non-IID scenarios, seed {SELECTION_SEED}; "
                    f"ties within {MU_TIE} go to the smaller mu",
            "mean_validation_pr_auc": {f"{mu:g}": float(v) for mu, v in means.items()},
            "selected_mu": selected,
        }, f, indent=2)
    print(f"Selected mu = {selected:g} (means: {dict(means.round(4))})", flush=True)

    # 2. final runs: selected mu and the mu = 0 control, every scenario and seed
    for mu in (selected, 0.0):
        for seed in args.seeds:
            for mode in SCENARIO_MODES:
                if (seed, mode, mu) not in done:
                    train(runner, seed, mode, mu)

    # 3. comparisons
    runner.run("fedprox three-way comparison", "src.experiments.fedprox_comparison", runner.env(),
               ["--mu", f"{selected:g}", "--run-id", runner.run_id])
    runner.run("fedprox bank-level comparison", "src.experiments.noniid_local_comparison",
               runner.env(FL_STRATEGY="fedprox", FEDPROX_MU=f"{selected:g}"))

    with open(os.path.join(out, "run_steps.json"), "w") as f:
        json.dump({"run_id": runner.run_id, "started": started,
                   "finished": datetime.now(timezone.utc).isoformat(), "selected_mu": selected,
                   "steps": runner.steps}, f, indent=2)
    print(f"Done: {out}", flush=True)


if __name__ == "__main__":
    main()
