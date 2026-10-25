"""
Runs the whole experiment pipeline in one fixed order under one run_id,
so every result file, log row and registry entry comes from the same,
current code and data.

  1. keys        per-bank signing key files (existing secrets kept)
  2. splits      train / validation / common test + official IID banks
  3. official    federated scaler, tuning grid record, Local SGD, Centralized SGD, Local RF,
                 Centralized RF, Federated SGD (TLS, 3 bank processes),
                 round selection + registry, objective validation,
                 comparison tables, paired bootstrap
  4. scenarios   single-seed IID / non-IID federated runs + scenario report
  5. multi-seed  per seed: partitions, scalers, Local/Centralized/Federated
                 SGD on IID, federated non-IID and global-weight runs,
                 scenario report; then mean ± SD across seeds
  6. manifest    results/run_manifest.json - run_id, code version, data
                 hashes, configuration, headline results, step log

Every step runs as its own process (configuration is read from the
environment at import). Before the run, existing CSV logs are moved to
logs/archive/<run_id>/, so the logs afterwards describe this run only.

Official run (all outputs the dashboard reads):
    python -m scripts.run_all_experiments --description "protocol v2"
Dry run into a scratch folder, short training, nothing official touched:
    python -m scripts.run_all_experiments --output-root <dir> --rounds 3 --seeds 42 --skip-rf
"""

import argparse
import glob
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

EXPERIMENT_VARIABLES = ["EXP_SEED", "FL_SCENARIO", "FL_RUN_TAG", "CLASS_WEIGHT_MODE",
                        "SECURE_AGGREGATION", "RUN_ID", "EXPERIMENT_OUTPUT_ROOT", "FL_NUM_ROUNDS",
                        "MODEL_FAMILY", "FL_STRATEGY", "FEDPROX_MU", "AE_BOTTLENECK"]
SCENARIO_MODES = ["iid", "non_iid_quantity", "non_iid_label", "non_iid_feature", "non_iid_combined"]
GLOBAL_WEIGHT_MODES = ["iid", "non_iid_label", "non_iid_combined"]
BANKS = ["bank_a", "bank_b", "bank_c"]
SERVER_HOST, SERVER_PORT = "127.0.0.1", 8080
FEDERATED_TIMEOUT_SECONDS = 900


class Runner:
    def __init__(self, args):
        self.run_id = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
        self.output_root = args.output_root or ""
        self.base_env = {k: v for k, v in os.environ.items() if k not in EXPERIMENT_VARIABLES}
        self.base_env.update({"RUN_ID": self.run_id, "PYTHONIOENCODING": "utf-8"})
        if self.output_root:
            self.base_env["EXPERIMENT_OUTPUT_ROOT"] = self.output_root
        if args.rounds:
            self.base_env["FL_NUM_ROUNDS"] = str(args.rounds)
        self.output_dir = self._path("logs", "run_output", self.run_id)
        os.makedirs(self.output_dir, exist_ok=True)
        self.steps = []

    def _path(self, *parts):
        return os.path.join(ROOT, self.output_root, *parts)

    def env(self, **overrides):
        env = dict(self.base_env)
        env.update({k: str(v) for k, v in overrides.items()})
        return env

    def _record(self, name, started, status):
        self.steps.append({"step": name, "status": status, "seconds": round(time.time() - started, 1)})
        print(f"[{status}] {name} ({self.steps[-1]['seconds']}s)", flush=True)

    def _log_file(self, name):
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        return open(os.path.join(self.output_dir, f"{len(self.steps) + 1:03d}_{safe}.log"), "w", encoding="utf-8")

    def run(self, name, target, env, args=()):
        """Runs `python -m target` (a module) or `python target` (a .py path)."""
        command = [sys.executable] + (["-m", target] if not target.endswith(".py") else [target]) + list(args)
        started = time.time()
        with self._log_file(name) as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        self._record(name, started, "ok" if result.returncode == 0 else "FAILED")
        if result.returncode != 0:
            raise RuntimeError(f"Step '{name}' failed - see {log.name}")

    def federated(self, name, env, server_module="src.federated.flwr_server",
                  client_module="src.federated.flwr_customer"):
        """One federated training run: TLS server plus one process per bank."""
        started = time.time()
        logs, processes = [], []
        try:
            server_log = self._log_file(f"{name}_server")
            logs.append(server_log)
            server = subprocess.Popen([sys.executable, "-m", server_module],
                                      cwd=ROOT, env=env, stdout=server_log, stderr=subprocess.STDOUT)
            processes.append(server)
            _wait_for_port(server)
            for bank in BANKS:
                client_log = open(server_log.name.replace("_server.log", f"_{bank}.log"), "w", encoding="utf-8")
                logs.append(client_log)
                processes.append(subprocess.Popen(
                    [sys.executable, "-m", client_module, bank],
                    cwd=ROOT, env=env, stdout=client_log, stderr=subprocess.STDOUT,
                ))
            server.wait(timeout=FEDERATED_TIMEOUT_SECONDS)
            for client in processes[1:]:
                client.wait(timeout=60)
            failed = [p.args[-1] for p in processes if p.returncode != 0]
        except subprocess.TimeoutExpired:
            failed = ["timeout"]
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
            for log in logs:
                log.close()
        self._record(name, started, "ok" if not failed else "FAILED")
        if failed:
            raise RuntimeError(f"Federated run '{name}' failed ({failed}) - see {self.output_dir}")


def _wait_for_port(server, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError("Flower server exited before accepting connections")
        with socket.socket() as probe:
            probe.settimeout(1)
            if probe.connect_ex((SERVER_HOST, SERVER_PORT)) == 0:
                return
        time.sleep(0.5)
    raise RuntimeError("Flower server did not open its port in time")


def archive_logs(runner, only_mlp=False, only_official=False):
    """
    Moves existing CSV logs under logs/ to logs/archive/<run_id>/. An MLP-only
    run archives only the MLP logs, leaving the official SGD logs in place;
    an official-only run (scenarios and multi-seed skipped) archives only the
    top-level official logs, leaving the scenario logs in place.
    """
    logs_root = runner._path("logs")
    archive = os.path.join(logs_root, "archive", runner.run_id)
    moved = 0
    for path in glob.glob(os.path.join(logs_root, "**", "*.csv"), recursive=True):
        relative = os.path.relpath(path, logs_root)
        if relative.split(os.sep)[0] in ("archive", "run_output"):
            continue
        parts = relative.split(os.sep)
        if only_mlp and not (parts[0] == "mlp" or any(p.endswith("_mlp") for p in parts)):
            continue
        if only_official and len(parts) > 1:
            continue
        destination = os.path.join(archive, relative)
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        shutil.move(path, destination)
        moved += 1
    print(f"Archived {moved} existing log files to {archive}", flush=True)


def official_pipeline(runner, args):
    env = runner.env()
    if not args.skip_splits:
        runner.run("splits", "src.preprocessing.make_splits", env)
    runner.run("official scaler", "src.preprocessing.federated_scaler", env, ["--verify"])
    # Re-records the validation grid behind SGD_BASE_PARAMS; it does not
    # change the configuration (see src/models/tune_sgd.py).
    runner.run("official tuning record", "src.models.tune_sgd", env)
    runner.run("official local sgd", "src.models.local_sgd", env)
    runner.run("official centralized sgd", "src.models.centralized_sgd", env)
    if not args.skip_rf:
        runner.run("official local rf", "src.models.local_rf", env)
        runner.run("official centralized rf", "src.models.centralized_rf", env)
    if args.with_anomaly:
        runner.run("official anomaly", "src.models.train_anomaly", env)
    runner.federated("official federated", env)
    runner.run("official evaluation", "src.federated.evaluate_federated_final", env,
               ["--description", args.description] if args.description else [])
    runner.run("official objectives", "src.utils.objective_validation", env)
    if not args.skip_rf:
        runner.run("official comparison", "src.utils.final_comparison", env)
    runner.run("official bootstrap", "src.utils.statistics", env)


def scenario_pipeline(runner):
    runner.run("scenario partitions", "src.preprocessing.scenario_partitions", runner.env())
    for mode in SCENARIO_MODES:
        env = runner.env(FL_SCENARIO=mode)
        runner.run(f"scenario {mode} scaler", "src.preprocessing.federated_scaler", env)
        runner.federated(f"scenario {mode} federated", env)
        runner.run(f"scenario {mode} evaluation", "src.federated.evaluate_scenario", env)
    runner.run("scenario report", "src.federated.scenario_report", runner.env())


def multiseed_pipeline(runner, seeds):
    for seed in seeds:
        runner.run(f"seed {seed} partitions", "src.preprocessing.scenario_partitions", runner.env(EXP_SEED=seed))
        for mode in SCENARIO_MODES:
            env = runner.env(EXP_SEED=seed, FL_SCENARIO=mode)
            tag = f"seed {seed} {mode}"
            runner.run(f"{tag} scaler", "src.preprocessing.federated_scaler", env)
            if mode == "iid":
                runner.run(f"{tag} local sgd", "src.models.local_sgd", env)
                runner.run(f"{tag} centralized sgd", "src.models.centralized_sgd", env)
            runner.federated(f"{tag} federated", env)
            runner.run(f"{tag} evaluation", "src.federated.evaluate_scenario", env)
            if mode == "iid":
                runner.run(f"{tag} objectives", "src.utils.objective_validation", env)
                runner.run(f"{tag} bootstrap", "src.utils.statistics", env)
        for mode in GLOBAL_WEIGHT_MODES:
            env = runner.env(EXP_SEED=seed, FL_SCENARIO=mode, FL_RUN_TAG="globalweight", CLASS_WEIGHT_MODE="global")
            tag = f"seed {seed} {mode} globalweight"
            runner.run(f"{tag} coordination", "src.federated.class_weight_coordination", env)
            runner.federated(f"{tag} federated", env)
            runner.run(f"{tag} evaluation", "src.federated.evaluate_scenario", env)
        runner.run(f"seed {seed} scenario report", "src.federated.scenario_report", runner.env(EXP_SEED=seed))
    if len(seeds) > 1:
        runner.run("multi-seed report", "src.federated.multiseed_report", runner.env(),
                   ["--seeds", *map(str, seeds)])


def mlp_pipeline(runner, seeds):
    """
    MLP extension: the same controlled Local / Centralized / Federated
    procedure as SGD, on the official partition and each seed's IID
    partition, reusing their existing splits and federated scalers. Writes
    only to the MLP folders; the SGD results and registry are untouched.
    """
    env = runner.env(MODEL_FAMILY="mlp")
    runner.run("mlp official local", "src.models.local_sgd", env)
    runner.run("mlp official centralized", "src.models.centralized_sgd", env)
    runner.federated("mlp official federated", env)
    runner.run("mlp official evaluation", "src.federated.evaluate_scenario", env)
    runner.run("mlp official objectives", "src.utils.objective_validation", env)
    runner.run("mlp official bootstrap", "src.utils.statistics", env)
    for seed in seeds:
        env = runner.env(MODEL_FAMILY="mlp", EXP_SEED=seed, FL_SCENARIO="iid")
        tag = f"mlp seed {seed} iid"
        runner.run(f"{tag} local", "src.models.local_sgd", env)
        runner.run(f"{tag} centralized", "src.models.centralized_sgd", env)
        runner.federated(f"{tag} federated", env)
        runner.run(f"{tag} evaluation", "src.federated.evaluate_scenario", env)
        runner.run(f"{tag} objectives", "src.utils.objective_validation", env)
        runner.run(f"{tag} bootstrap", "src.utils.statistics", env)
    if len(seeds) > 1:
        runner.run("mlp multi-seed report", "src.federated.multiseed_report", runner.env(MODEL_FAMILY="mlp"),
                   ["--seeds", *map(str, seeds)])


# ------------------------------------------------------------
# Manifest
# ------------------------------------------------------------

def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _first_row(path):
    import pandas as pd
    if not os.path.exists(path):
        return None
    record = pd.read_csv(path).iloc[0].to_dict()
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in record.items()}


def _pooled_row(path):
    import pandas as pd
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    record = df[df["Model"].str.contains("pooled")].iloc[0].to_dict()
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in record.items()}


def write_manifest(runner, args, started, status, error=None):
    # Read the configuration exactly as the official steps saw it.
    for key in EXPERIMENT_VARIABLES:
        os.environ.pop(key, None)
    os.environ.update({k: v for k, v in runner.base_env.items() if k in EXPERIMENT_VARIABLES})
    import config.config as cfg

    family = "mlp" if args.only_mlp else "sgd"
    results = runner._path("results", "mlp") if args.only_mlp else runner._path("results")
    data_files = [cfg.TRAIN_PATH, cfg.VALIDATION_PATH, cfg.COMMON_TEST_PATH] + list(cfg.BANK_TRAIN_PATHS.values())
    registry = None
    if os.path.exists(cfg.VERSION_INDEX_PATH):
        with open(cfg.VERSION_INDEX_PATH) as f:
            registry = json.load(f).get("selected_best_version")

    manifest = {
        "run_id": runner.run_id,
        "status": status,
        "error": error,
        "started": started,
        "finished": datetime.now(timezone.utc).isoformat(),
        "code": {"git_commit": _git("rev-parse", "HEAD"), "uncommitted_changes": bool(_git("status", "--porcelain"))},
        "python": sys.version.split()[0],
        "options": vars(args),
        "data_sha256": {p: _sha256(os.path.join(ROOT, p)) for p in data_files if os.path.exists(os.path.join(ROOT, p))},
        "configuration": {
            "evaluation_protocol": cfg.EVALUATION_PROTOCOL_VERSION,
            "preprocessing_version": cfg.PREPROCESSING_VERSION,
            "model_family": family,
            "sgd_hyperparameters": cfg.SGD_BASE_PARAMS,
            "mlp_hyperparameters": cfg.MLP_PARAMS if family == "mlp" else None,
            "class_weight_method": cfg.CLASS_WEIGHT_METHOD,
            "federated_rounds": cfg.NUM_ROUNDS,
            "max_epochs": cfg.MAX_EPOCHS,
            "round_and_epoch_selection": f"best validation {cfg.CHECKPOINT_SELECTION_METRIC}",
            "threshold_policy": "validation F1-optimal on the precision-recall curve",
            "matched_recall_target": cfg.MATCHED_RECALL_TARGET,
            "bootstrap_iterations": cfg.BOOTSTRAP_ITERATIONS,
            "seeds": args.seeds,
            "tls": cfg.USE_TLS,
        },
        "official_results": {
            "federated": _first_row(os.path.join(results, "federated_final_results.csv")),
            "federated_matched_recall": _first_row(os.path.join(results, "federated_matched_recall_results.csv")),
            "centralized": _first_row(os.path.join(results, f"centralized_{family}_results.csv")),
            "local_pooled": _pooled_row(os.path.join(results, f"local_{family}_results.csv")),
            "objective_validation": _first_row(os.path.join(results, "objective_validation.csv")),
            "registered_model_version": registry,
        },
        "artifacts": {
            "results": os.path.relpath(results, ROOT),
            "selected_model": os.path.relpath(
                runner._path("models", *(["mlp"] if family == "mlp" else []), f"federated_global_{family}.pkl"), ROOT),
            "round_checkpoints": os.path.relpath(
                runner._path("models", *(["mlp"] if family == "mlp" else []), "checkpoints"), ROOT),
            "multi_seed_summary": os.path.relpath(os.path.join(results, "scenarios_multiseed"), ROOT),
            "step_output": os.path.relpath(runner.output_dir, ROOT),
        },
        "steps": runner.steps,
    }

    path = os.path.join(results, "run_manifest.json")
    os.makedirs(results, exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    print(f"Manifest written to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-root", help="Write all results/models/logs under this folder (dry run).")
    parser.add_argument("--rounds", type=int, help="Federated rounds / max epochs (default: config, 20).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--description", default="", help="Registry note if this run creates a new model version.")
    parser.add_argument("--skip-splits", action="store_true", help="Reuse existing train/validation/test files.")
    parser.add_argument("--skip-rf", action="store_true")
    parser.add_argument("--skip-scenarios", action="store_true")
    parser.add_argument("--skip-multiseed", action="store_true")
    parser.add_argument("--with-anomaly", action="store_true", help="Also retrain the Isolation Forest.")
    parser.add_argument("--only-mlp", action="store_true",
                        help="Run only the MLP extension (needs an earlier full run's splits, partitions and scalers).")
    args = parser.parse_args()

    runner = Runner(args)
    started = datetime.now(timezone.utc).isoformat()
    print(f"Run {runner.run_id}; step output in {runner.output_dir}", flush=True)

    status, error = "completed", None
    try:
        archive_logs(runner, only_mlp=args.only_mlp,
                     only_official=args.skip_scenarios and args.skip_multiseed)
        runner.run("keys", "scripts/generate_client_keys.py", runner.env())
        if args.only_mlp:
            mlp_pipeline(runner, args.seeds)
            return
        official_pipeline(runner, args)
        if not args.skip_scenarios:
            scenario_pipeline(runner)
        if not args.skip_multiseed:
            multiseed_pipeline(runner, args.seeds)
    except Exception as exc:  # recorded in the manifest, then re-raised
        status, error = "failed", str(exc)
        raise
    finally:
        write_manifest(runner, args, started, status, error)


if __name__ == "__main__":
    main()
