"""
Federated autoencoder anomaly detector, end to end (POST-HOC DESIGN CHANGE;
plan fixed beforehand in results/anomaly_ae/PLAN.md). Nothing official is
touched: federated AE runs write only to "<scenario>_ae_b<k>" folders, the
evaluation only to results/anomaly_ae/<run_id>/ and the deployed detector to
models/anomaly/.

  1. federated AE training: every seed x scenario x bottleneck in the grid,
     Flower server plus one process per bank (TLS, HMAC, payload validation;
     --secure-aggregation masks the updates)
  2. evaluation, summary and deployment rule:
     src/experiments/anomaly_ae_experiment.py

    python -m scripts.run_anomaly_ae
Dry run into a scratch folder:
    python -m scripts.run_anomaly_ae --output-root <dir> --rounds 2 --seeds 42 --iterations 20
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from config.config import AE_BOTTLENECK_GRID, BOOTSTRAP_ITERATIONS, MULTI_SEEDS, SCENARIO_MODES  # noqa: E402
from scripts.run_all_experiments import Runner  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=MULTI_SEEDS)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--rounds", type=int, default=None, help="shorter dry run (default AE_MAX_ROUNDS)")
    parser.add_argument("--iterations", type=int, default=BOOTSTRAP_ITERATIONS)
    parser.add_argument("--secure-aggregation", action="store_true")
    parser.add_argument("--skip-training", action="store_true", help="reuse the federated AE runs already on disk")
    args = parser.parse_args()

    runner = Runner(argparse.Namespace(output_root=args.output_root, rounds=args.rounds))
    started = datetime.now(timezone.utc).isoformat()
    print(f"Federated AE run {runner.run_id}; step output in {runner.output_dir}", flush=True)
    if args.output_root:
        # A dry run's federated scaler is the scenario's existing one (read-only input).
        for seed in args.seeds:
            for mode in SCENARIO_MODES:
                rel = os.path.join("models", "scenarios_multiseed", f"seed_{seed}", mode, "shared_scaler.pkl")
                os.makedirs(os.path.dirname(runner._path(rel)), exist_ok=True)
                shutil.copyfile(os.path.join(ROOT, rel), runner._path(rel))

    if not args.skip_training:
        for seed in args.seeds:
            for mode in SCENARIO_MODES:
                for b in AE_BOTTLENECK_GRID:
                    env = runner.env(EXP_SEED=seed, FL_SCENARIO=mode, MODEL_FAMILY="ae", AE_BOTTLENECK=b,
                                     SECURE_AGGREGATION="1" if args.secure_aggregation else "0")
                    runner.federated(f"federated AE b={b} seed {seed} {mode}", env,
                                     "src.federated.ae_server", "src.federated.ae_customer")

    runner.run("anomaly AE evaluation", "src.experiments.anomaly_ae_experiment", runner.env(),
               ["--seeds", *map(str, args.seeds), "--iterations", str(args.iterations),
                "--fed-run-id", runner.run_id])

    out = runner._path("results", "anomaly_ae")
    with open(os.path.join(out, f"training_steps_{runner.run_id}.json"), "w") as f:
        json.dump({"run_id": runner.run_id, "started": started, "finished": datetime.now(timezone.utc).isoformat(),
                   "post_hoc_design_change": True, "secure_aggregation": args.secure_aggregation,
                   "steps": runner.steps}, f, indent=2)
    print(f"Done; see {out}", flush=True)


if __name__ == "__main__":
    main()
