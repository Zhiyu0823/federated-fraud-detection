"""
Local (per-bank) Isolation Forest anomaly detector - evaluation (POST-HOC DESIGN
CHANGE; pre-registered plan: results/anomaly_local_if/PLAN.md).

The models and their alert-budget cutoffs come from
src/models/train_local_iforest.py (models/anomaly/local_if/manifest.json).
Per seed and scenario, each bank's held-out test slice is scored by that bank's
local IF and by the unchanged central IF, at two operating points:

  default  each model's own contamination="auto" rule (score > 0)
  budget   score > the cutoff set at training time from the detector's own
           training scores (alert budget AE_TARGET_FLAG_RATE)

Labels are read only here: metrics, review-priority tiers with the scenario's
federated SGD classifier, and the paired bootstrap. The driver then applies the
deployment rule of PLAN.md section 5 and writes models/anomaly/deployed_detector.json
and the run manifest. Every input is only read.

    python -m src.experiments.anomaly_local_if_experiment
"""

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config import config as cfg
from src.experiments.anomaly_ae_experiment import (
    ISOLATION_FOREST_PATH,
    NON_IID,
    SHORT,
    _collect,
    _fmt,
    _git,
    classifier_dir,
    classifier_results_dir,
    detector_metrics,
    priority_tiers,
    protected_files,
    sha256,
)
from src.experiments.heldout_partitions import heldout_dir
from src.models.train_local_iforest import MANIFEST_PATH, PLAN_PATH, anomaly_scores
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import fraud_scores

OUT_ROOT = os.path.join(cfg.RESULTS_DIR, "anomaly_local_if")
DETECTORS = ["Local IF", "Central IF"]
POINTS = {"default": 'Default (contamination="auto")', "budget": "Same alert budget"}
COMPARISON = "Local IF - Central IF"
# PLAN.md section 5, fixed before any result.
DEPLOY_CI_FLOOR = -0.02
DEPLOY_MIN_SEEDS = 2
DEPLOY_SEED, DEPLOY_MODE = 42, "iid"
BOOTSTRAP_STREAM = 1701
DEPLOYED_POINTER = os.path.join(cfg.MODELS_DIR, "anomaly", "deployed_detector.json")
BANK_SLICE_NOTE = ("Bank test slices hold as few as 8-10 frauds (label skew Bank A, feature skew Bank B, "
                   "combined skew Bank A), so bank-level metrics are noisy; the deployment decision uses "
                   "pooled metrics only.")


# ============================================================
# Paired bootstrap (labels used only from here on)
# ============================================================

def bootstrap(y_by_bank, scores, critical, rng, iterations):
    """
    Local IF - Central IF, stratified by bank: each bank's test rows are
    resampled independently and both detectors are scored on the same resample.
    Pooled PR-AUC, ROC-AUC and Critical-tier precision at each operating point;
    PR-AUC per bank.
    """
    local, central = DETECTORS
    banks = list(y_by_bank)
    y_all = np.concatenate([y_by_bank[b] for b in banks])
    fraud = y_all == 1
    pooled = {d: np.concatenate([scores[d][b] for b in banks]) for d in DETECTORS}
    pooled_crit = {key: np.concatenate([value[b] for b in banks]) for key, value in critical.items()}

    def precision(crit, w):
        flagged = w @ crit
        return (w @ (crit & fraud)) / flagged if flagged else np.nan

    def evaluate(weights):
        w = np.concatenate([weights[b] for b in banks])
        out = {("pooled", "PR-AUC"): (average_precision_score(y_all, pooled[local], sample_weight=w)
                                      - average_precision_score(y_all, pooled[central], sample_weight=w)),
               ("pooled", "ROC-AUC"): (roc_auc_score(y_all, pooled[local], sample_weight=w)
                                       - roc_auc_score(y_all, pooled[central], sample_weight=w))}
        for point in POINTS:
            out[("pooled", f"Critical precision ({point})")] = (
                precision(pooled_crit[(local, point)], w) - precision(pooled_crit[(central, point)], w))
        for bank in banks:
            yb, wb = y_by_bank[bank], weights[bank]
            out[(bank, "PR-AUC")] = (average_precision_score(yb, scores[local][bank], sample_weight=wb)
                                     - average_precision_score(yb, scores[central][bank], sample_weight=wb))
        return out

    observed = evaluate({b: np.ones(len(y)) for b, y in y_by_bank.items()})
    draws = {key: [] for key in observed}
    for _ in range(iterations):
        weights = {b: np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
                   for b, y in y_by_bank.items()}
        for key, value in evaluate(weights).items():
            draws[key].append(value)

    rows = []
    for (level, metric), value in observed.items():
        d = np.asarray(draws[(level, metric)], dtype=float)
        d = d[~np.isnan(d)]
        low, high = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
        rows.append({"level": "pooled" if level == "pooled" else "bank", "bank": level, "comparison": COMPARISON,
                     "metric": metric, "Observed difference": float(value), "CI 2.5%": float(low),
                     "CI 97.5%": float(high), "valid resamples": int(len(d))})
    return rows


# ============================================================
# One seed and one scenario
# ============================================================

def evaluate_cell(seed, mode, run_dir, iterations, training):
    labels = {"seed": seed, "scenario": SHORT[mode]}
    out = os.path.join(run_dir, f"seed_{seed}", SHORT[mode])
    os.makedirs(out, exist_ok=True)
    entries = {e["bank"]: e for e in training["models"] if e["seed"] == seed and e["mode"] == mode}
    central = joblib.load(ISOLATION_FOREST_PATH)
    scaler_path = os.path.join(classifier_dir(seed, mode), "shared_scaler.pkl")
    scaler = load_scaler(scaler_path)
    classifier_path = os.path.join(classifier_dir(seed, mode), "federated_global_sgd.pkl")
    classifier = joblib.load(classifier_path)
    classifier_threshold = float(pd.read_csv(os.path.join(
        classifier_results_dir(seed, mode), "federated_final_results.csv")).iloc[0]["Threshold"])

    y, cls_flag = {}, {}
    scores = {d: {} for d in DETECTORS}
    flags = {(d, p): {} for d in DETECTORS for p in POINTS}
    for bank in cfg.BANK_NAMES:
        entry = entries[bank]
        if sha256(entry["model"]) != entry["model_sha256"]:
            raise RuntimeError(f"{entry['model']} differs from the training manifest")
        local = joblib.load(entry["model"])
        df = pd.read_csv(os.path.join(heldout_dir(seed, mode), f"{bank}_test.csv"))
        X_cls, y[bank] = transform(df, scaler)
        cls_flag[bank] = fraud_scores(classifier, X_cls) >= classifier_threshold
        features = df[cfg.FEATURE_COLUMNS]
        scores["Local IF"][bank] = anomaly_scores(local, features)
        scores["Central IF"][bank] = anomaly_scores(central, features)
        cutoffs = {"Local IF": entry["budget_cutoff"], "Central IF": training["central_if"]["budget_cutoff"]}
        for d in DETECTORS:
            flags[(d, "default")][bank] = scores[d][bank] > 0
            flags[(d, "budget")][bank] = scores[d][bank] > cutoffs[d]
        if (seed, mode) == (DEPLOY_SEED, DEPLOY_MODE):
            pd.DataFrame({"Actual Class": y[bank].astype(int), "Local IF Score": scores["Local IF"][bank],
                          "Central IF Score": scores["Central IF"][bank],
                          "Classifier Flag": cls_flag[bank].astype(int)}).to_csv(
                os.path.join(out, f"deployed_slice_{bank}.csv"), index=False)

    rows, tier_rows = [], []
    for (d, point), flag in flags.items():
        for bank in [*cfg.BANK_NAMES, "pooled"]:
            pick = cfg.BANK_NAMES if bank == "pooled" else [bank]
            yy = np.concatenate([y[b] for b in pick])
            fl = np.concatenate([flag[b] for b in pick])
            cf = np.concatenate([cls_flag[b] for b in pick])
            key = {**labels, "detector": d, "operating point": point, "bank": bank}
            rows.append({**key, **detector_metrics(yy, np.concatenate([scores[d][b] for b in pick]), fl)})
            tier_rows.append({**key, **priority_tiers(yy, cf, fl)})

    critical = {key: {b: cls_flag[b] & flag[b] for b in cfg.BANK_NAMES} for key, flag in flags.items()}
    boot = bootstrap(y, scores, critical, np.random.default_rng([seed, BOOTSTRAP_STREAM]), iterations)

    pd.DataFrame(rows).to_csv(os.path.join(out, "detector_results.csv"), index=False)
    pd.DataFrame(tier_rows).to_csv(os.path.join(out, "review_priority.csv"), index=False)
    pd.DataFrame([{**labels, **r} for r in boot]).to_csv(os.path.join(out, "bootstrap_results.csv"), index=False)
    with open(os.path.join(out, "inputs.json"), "w") as f:
        json.dump({**labels, "mode": mode, "local_models": {b: entries[b]["model"] for b in cfg.BANK_NAMES},
                   "budget_cutoffs": {**{b: entries[b]["budget_cutoff"] for b in cfg.BANK_NAMES},
                                      "central_if": training["central_if"]["budget_cutoff"]},
                   "central_if": ISOLATION_FOREST_PATH, "classifier": classifier_path, "classifier_scaler": scaler_path,
                   "classifier_threshold_log_odds": classifier_threshold, "bank_test_dir": heldout_dir(seed, mode),
                   "labels_used_for": "final evaluation only"}, f, indent=2)
    print(f"seed {seed} {SHORT[mode]}: done", flush=True)


# ============================================================
# Summary, deployment rule and manifest
# ============================================================

def deployment_decision(boot, seeds):
    rule = boot[(boot["level"] == "pooled") & (boot["comparison"] == COMPARISON) & (boot["metric"] == "PR-AUC")]
    per_scenario = {}
    for mode in NON_IID:
        sub = rule[rule["scenario"] == SHORT[mode]]
        passing = int((sub["CI 2.5%"] > DEPLOY_CI_FLOOR).sum())
        per_scenario[SHORT[mode]] = {"seeds_passing": passing, "seeds": int(len(sub)),
                                     "ci_lower_bounds": dict(zip(sub["seed"].astype(int).astype(str), sub["CI 2.5%"].round(4)))}
    deploy = all(v["seeds_passing"] >= DEPLOY_MIN_SEEDS for v in per_scenario.values())
    return {"rule": f"deploy if, in each non-IID scenario, in >= {DEPLOY_MIN_SEEDS} of {len(seeds)} seeds, the 95% "
                    f"bootstrap CI lower bound of pooled PR-AUC (Local IF - Central IF) > {DEPLOY_CI_FLOOR}",
            "per_scenario": per_scenario, "deploy_local_if": bool(deploy)}


def _bank_comparison(merged, bank):
    rows = merged[(merged["seed"] == DEPLOY_SEED) & (merged["scenario"] == DEPLOY_MODE)
                  & (merged["operating point"] == "default") & (merged["bank"] == bank)]
    out = {}
    for d in DETECTORS:
        r = rows[rows["detector"] == d].iloc[0]
        value = lambda column: None if pd.isna(r[column]) else float(r[column])  # noqa: E731 (JSON has no NaN)
        out[d] = {"pr_auc": value("PR-AUC"), "roc_auc": value("ROC-AUC"),
                  "critical_precision": value("Critical precision"), "flag_rate": value("Flag rate"),
                  "recall": value("Recall"), "false_positive_rate": value("False Positive Rate"),
                  "rows": int(r["Rows"]), "frauds": int(r["Frauds"])}
    return out


def write_deployment(run_dir, run_id, decision, training, merged):
    """deployed_detector.json, written either way so the dashboard states the outcome."""
    previous = {}
    if os.path.exists(DEPLOYED_POINTER):
        with open(DEPLOYED_POINTER) as f:
            previous = json.load(f)
    earlier = previous.get("previous_evaluation") or {
        "run_id": previous.get("run_id"), "plan": previous.get("plan"), "detector": "Federated autoencoder",
        "deployed": bool((previous.get("decision") or {}).get("deploy_federated_ae"))}
    cell = os.path.join(run_dir, f"seed_{DEPLOY_SEED}", DEPLOY_MODE)
    pointer = {
        "run_id": run_id, "run_dir": run_dir.replace("\\", "/"), "post_hoc_design_change": True, "plan": PLAN_PATH,
        "decision": decision, "target_flag_rate": cfg.AE_TARGET_FLAG_RATE,
        "partition": f"official IID partition (seed {DEPLOY_SEED})",
        "threshold": 0.0, "threshold_method": 'Isolation Forest built-in rule (contamination="auto")',
        "bank_slices": {b: os.path.join(cell, f"deployed_slice_{b}.csv").replace("\\", "/") for b in cfg.BANK_NAMES},
        "bank_comparison": {b: _bank_comparison(merged, b) for b in cfg.BANK_NAMES},
        "previous_evaluation": earlier,
    }
    if decision["deploy_local_if"]:
        pointer.update({
            "active": "local_if", "detector": "Isolation Forest (local, one per bank)",
            "training": "Local: each bank trains its own Isolation Forest on its own training data; "
                        "no data or model is shared",
            "bank_models": {e["bank"]: {k: e[k] for k in ("model", "model_sha256", "training_rows", "training_file")}
                            for e in training["models"] if e["seed"] == DEPLOY_SEED and e["mode"] == DEPLOY_MODE},
        })
    else:
        pointer.update({"active": "central_if", "detector": "Isolation Forest (central baseline)",
                        "training": "Central: trained on the pooled training data of all banks"})
    with open(DEPLOYED_POINTER, "w") as f:
        json.dump(pointer, f, indent=2)
    return pointer


def protected():
    """Classifier, central IF and autoencoder files that must stay byte-identical."""
    paths = dict(protected_files())
    extra = ["results/run_manifest.json", "results/federated_matched_recall_results.csv",
             "results/objective_validation.csv", "models/federated_global_sgd_v1.joblib",
             "results/anomaly_ae/PLAN.md", "results/anomaly_ae/latest.json",
             *glob.glob(os.path.join("results", "anomaly_ae", "anomaly_ae_*", "run_manifest.json")),
             *glob.glob(os.path.join("results", "anomaly_ae", "anomaly_ae_*", "summary", "*.csv"))]
    paths.update({p: sha256(p) for p in extra if os.path.exists(p)})
    return paths


def summarise(run_dir, run_id, seeds, iterations, training, protected_before):
    summary = os.path.join(run_dir, "summary")
    os.makedirs(summary, exist_ok=True)
    results = _collect(run_dir, "detector_results.csv", seeds)
    tiers = _collect(run_dir, "review_priority.csv", seeds)
    boot = _collect(run_dir, "bootstrap_results.csv", seeds)
    for name, df in (("detector_results.csv", results), ("review_priority.csv", tiers),
                     ("bootstrap_results.csv", boot)):
        df.to_csv(os.path.join(summary, name), index=False)
    merged = results.merge(tiers, on=["seed", "scenario", "detector", "operating point", "bank"])

    table = []
    for mode in cfg.SCENARIO_MODES:
        for point in POINTS:
            for d in DETECTORS:
                sub = merged[(merged["scenario"] == SHORT[mode]) & (merged["operating point"] == point)
                             & (merged["detector"] == d) & (merged["bank"] == "pooled")]
                table.append({"Scenario": SHORT[mode], "Operating point": point, "Detector": d,
                              "Seeds": int(sub["seed"].nunique()), "PR-AUC": _fmt(sub["PR-AUC"]),
                              "ROC-AUC": _fmt(sub["ROC-AUC"]), "Critical precision": _fmt(sub["Critical precision"]),
                              "Flag rate": _fmt(sub["Flag rate"] * 100, 2) + "%", "Recall": _fmt(sub["Recall"]),
                              "Precision": _fmt(sub["Precision"]), "FPR": _fmt(sub["False Positive Rate"], 5),
                              "Critical frauds": _fmt(sub["Critical frauds"], 1),
                              "Critical false alarms": _fmt(sub["Critical false alarms"], 1)})
    pd.DataFrame(table).to_csv(os.path.join(summary, "summary_pooled_mean_sd.csv"), index=False)

    pooled_boot = boot[boot["level"] == "pooled"].copy()
    pooled_boot["CI excludes 0"] = (pooled_boot["CI 2.5%"] > 0) | (pooled_boot["CI 97.5%"] < 0)
    pooled_boot.to_csv(os.path.join(summary, "bootstrap_pooled.csv"), index=False)
    ci_table = []
    for mode in cfg.SCENARIO_MODES:
        for metric, sub in pooled_boot[pooled_boot["scenario"] == SHORT[mode]].groupby("metric", sort=False):
            ci_table.append({"Scenario": SHORT[mode], "Metric": f"{COMPARISON}: {metric}",
                             "Observed difference": _fmt(sub["Observed difference"]),
                             "95% CI per seed": "; ".join(f"{int(s)}: [{lo:+.4f}, {hi:+.4f}]" for s, lo, hi in
                                                         zip(sub["seed"], sub["CI 2.5%"], sub["CI 97.5%"])),
                             "Seeds local higher (CI > 0)": int((sub["CI 2.5%"] > 0).sum()),
                             "Seeds local lower (CI < 0)": int((sub["CI 97.5%"] < 0).sum())})
    pd.DataFrame(ci_table).to_csv(os.path.join(summary, "summary_comparison_ci.csv"), index=False)

    models = pd.DataFrame(training["models"])
    bank_table = []
    for mode in cfg.SCENARIO_MODES:
        for bank in cfg.BANK_NAMES:
            sel = merged[(merged["scenario"] == SHORT[mode]) & (merged["bank"] == bank)
                         & (merged["operating point"] == "default")]
            ci = boot[(boot["scenario"] == SHORT[mode]) & (boot["bank"] == bank) & (boot["metric"] == "PR-AUC")]
            trained = models[(models["mode"] == mode) & (models["bank"] == bank)]
            row = {"Scenario": SHORT[mode], "Bank": bank, "Training rows": int(trained["training_rows"].iloc[0]),
                   "Test frauds": round(float(sel[sel["detector"] == "Local IF"]["Frauds"].mean()), 1)}
            for d in DETECTORS:
                row[f"{d} PR-AUC"] = _fmt(sel[sel["detector"] == d]["PR-AUC"])
            for d in DETECTORS:
                row[f"{d} default flag rate (test)"] = _fmt(sel[sel["detector"] == d]["Flag rate"] * 100, 2) + "%"
            row["Local IF default flag rate (training)"] = _fmt(trained["default_training_flag_rate"] * 100, 2) + "%"
            row["Local higher (CI > 0, seeds)"] = f"{int((ci['CI 2.5%'] > 0).sum())}/{len(ci)}"
            row["Local lower (CI < 0, seeds)"] = f"{int((ci['CI 97.5%'] < 0).sum())}/{len(ci)}"
            bank_table.append(row)
    pd.DataFrame(bank_table).to_csv(os.path.join(summary, "summary_bank.csv"), index=False)

    decision = deployment_decision(boot, seeds)
    deployment = write_deployment(run_dir, run_id, decision, training, merged)
    protected_after = {p: sha256(p) for p in protected_before}
    changed = sorted(p for p in protected_before if protected_before[p] != protected_after[p])
    manifest = {
        "run_id": run_id, "finished": datetime.now(timezone.utc).isoformat(),
        "status": "POST-HOC DESIGN CHANGE - the deployed anomaly detector was a central Isolation Forest trained on "
                  "pooled data; per-bank Isolation Forests were added afterwards (results/anomaly_local_if/PLAN.md)",
        "plan": PLAN_PATH, "plan_sha256": sha256(PLAN_PATH),
        "training_manifest": MANIFEST_PATH, "training_manifest_sha256": sha256(MANIFEST_PATH),
        "training_run_id": training["run_id"],
        "code": {"git_commit": _git("rev-parse", "HEAD"), "uncommitted_changes": bool(_git("status", "--porcelain"))},
        "seeds": seeds, "scenarios": cfg.SCENARIO_MODES,
        "configuration": {"isolation_forest": training["settings"], "alert_budget": cfg.AE_TARGET_FLAG_RATE,
                          "operating_points": POINTS, "bootstrap_iterations": iterations,
                          "bootstrap_stream": BOOTSTRAP_STREAM},
        "labels": "never used for training, cutoffs or the deployed threshold; final evaluation only",
        "bank_level_note": BANK_SLICE_NOTE,
        "deployment_decision": decision, "deployed": deployment,
        "integrity": {"protected_files": len(protected_before), "changed": changed, "pass": not changed},
        "outputs": sorted(os.listdir(summary)),
    }
    with open(os.path.join(run_dir, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)
    with open(os.path.join(OUT_ROOT, "latest.json"), "w") as f:
        json.dump({"run_id": run_id, "run_dir": run_dir.replace("\\", "/")}, f, indent=2)
    print(pd.DataFrame(table).to_string(index=False))
    print(json.dumps(decision, indent=2))
    print(f"Integrity: {len(protected_before)} protected files, changed: {changed or 'none'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=cfg.BOOTSTRAP_ITERATIONS)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=cfg.MULTI_SEEDS)
    args = parser.parse_args()

    with open(MANIFEST_PATH) as f:
        training = json.load(f)
    protected_before = protected()
    run_id = datetime.now(timezone.utc).strftime("anomaly_local_if_%Y%m%dT%H%M%SZ")
    run_dir = os.path.join(OUT_ROOT, run_id)
    os.makedirs(run_dir)
    print(f"Run {run_id} -> {run_dir}", flush=True)
    with ProcessPoolExecutor(max_workers=args.parallel) as pool:
        futures = [pool.submit(evaluate_cell, s, m, run_dir, args.iterations, training)
                   for s in args.seeds for m in cfg.SCENARIO_MODES]
        for future in futures:
            future.result()
    summarise(run_dir, run_id, args.seeds, args.iterations, training, protected_before)


if __name__ == "__main__":
    main()
