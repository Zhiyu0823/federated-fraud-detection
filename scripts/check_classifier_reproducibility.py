"""
Classifier reproducibility check that writes no official file: reruns the
official federated SGD pipeline into a scratch output folder (so the model
registry and the official results are not touched), then compares F1, FPR,
threshold and selected round with the registry's selected version (registry
tolerance) and the official results file. The protected files are hashed
before and after. Evidence goes to reproducibility_check.json in the latest
local Isolation Forest run (results/anomaly_local_if/PLAN.md section 6).

    python -m scripts.check_classifier_reproducibility
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from config.config import REPRODUCIBILITY_F1_TOLERANCE, VERSION_INDEX_PATH  # noqa: E402
from src.experiments.anomaly_ae_experiment import sha256  # noqa: E402
from src.experiments.anomaly_local_if_experiment import OUT_ROOT, protected  # noqa: E402

OFFICIAL_RESULTS = os.path.join("results", "federated_final_results.csv")
OFFICIAL_MODEL = os.path.join("models", "federated_global_sgd.pkl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", help="Scratch folder (default: a new temporary folder, removed afterwards).")
    args = parser.parse_args()
    scratch = args.output_root or tempfile.mkdtemp(prefix="classifier_repro_")
    before = protected()
    started = datetime.now(timezone.utc).isoformat()
    command = [sys.executable, "-m", "scripts.run_all_experiments", "--output-root", scratch, "--skip-splits",
               "--skip-rf", "--skip-scenarios", "--skip-multiseed", "--seeds", "42"]
    subprocess.run(command, check=True, env={**os.environ, "PYTHONIOENCODING": "utf-8"})

    rerun = pd.read_csv(os.path.join(scratch, OFFICIAL_RESULTS)).iloc[0]
    official = pd.read_csv(OFFICIAL_RESULTS).iloc[0]
    with open(VERSION_INDEX_PATH) as f:
        index = json.load(f)
    record = next(v for v in index["versions"] if v["version"] == index["selected_best_version"])
    f1_diff = abs(float(rerun["F1-score"]) - record["f1_score"])
    after = protected()
    changed = sorted(p for p in before if before[p] != after.get(p))
    evidence = {
        "started": started, "finished": datetime.now(timezone.utc).isoformat(),
        "method": "official pipeline rerun into a scratch output folder (registry and official results not written)",
        "command": " ".join(command[1:]),
        "registry_version": record["version"],
        "registry": {"f1_score": record["f1_score"], "false_positive_rate": record["false_positive_rate"],
                     "threshold": record["threshold"], "selected_round": record["selected_round"]},
        "rerun": {"f1_score": float(rerun["F1-score"]), "false_positive_rate": float(rerun["False Positive Rate"]),
                  "threshold": float(rerun["Threshold"]), "selected_round": int(rerun["Selected Round"])},
        "f1_difference": f1_diff, "tolerance": REPRODUCIBILITY_F1_TOLERANCE,
        "same_threshold": bool(np.isclose(rerun["Threshold"], record["threshold"])),
        "same_selected_round": int(rerun["Selected Round"]) == record["selected_round"],
        "matches_official_results_file": bool(all(np.isclose(float(rerun[c]), float(official[c]))
                                                  for c in ("F1-score", "False Positive Rate", "Threshold"))),
        "model_file_identical": sha256(os.path.join(scratch, OFFICIAL_MODEL)) == sha256(OFFICIAL_MODEL),
        "protected_files": {"checked": len(before), "changed": changed},
    }
    evidence["passed"] = bool(f1_diff <= REPRODUCIBILITY_F1_TOLERANCE and not changed)
    with open(os.path.join(OUT_ROOT, "latest.json")) as f:
        run_dir = json.load(f)["run_dir"]
    with open(os.path.join(run_dir, "reproducibility_check.json"), "w") as f:
        json.dump(evidence, f, indent=2)
    if not args.output_root:
        shutil.rmtree(scratch, ignore_errors=True)
    print(json.dumps(evidence, indent=2))
    if not evidence["passed"]:
        raise SystemExit("Reproducibility check FAILED")
    print("Reproducibility check PASS")


if __name__ == "__main__":
    main()
