"""
Federated autoencoder anomaly detector - evaluation (POST-HOC DESIGN CHANGE;
pre-registered plan: results/anomaly_ae/PLAN.md).

The federated AEs (b in AE_BOTTLENECK_GRID, every scenario and seed) are
trained beforehand by scripts/run_anomaly_ae.py with src.federated.ae_server /
ae_customer. Per seed and scenario this worker then:

  1. selects the federated round and bottleneck by the lowest pooled monitor
     loss the server logged (no labels)
  2. sets the federated threshold from the banks' summed error histograms of
     their own training rows (each bank's file read on its own, no labels)
  3. trains the Local AEs (each bank alone) and the Central AE (union of the
     banks' rows) for up to AE_MAX_ROUNDS epochs, same selection and rule
  4. scores the unchanged central Isolation Forest on the same rows
  5. evaluates everything on the bank test slices and their union - the only
     place labels are read - with review-priority tiers from the scenario's
     federated SGD classifier, and runs the paired bootstrap

The driver (no --worker) runs the workers, then the summary, the deployment
rule of PLAN.md section 6 and, if it is met, writes the deployed detector.
Inputs (classifier, IF, scaler, test slices) are only read, never written.

    python -m src.experiments.anomaly_ae_experiment --fed-run-id <run_id>
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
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
from src.experiments.heldout_partitions import heldout_dir
from src.models import ae_training as ae
from src.models.sgd_training import bank_stream
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import fraud_scores

SHORT = {"iid": "iid", "non_iid_quantity": "quantity", "non_iid_label": "label",
         "non_iid_feature": "feature", "non_iid_combined": "combined"}
NON_IID = [m for m in cfg.SCENARIO_MODES if m != "iid"]
OUT_ROOT = os.path.join(cfg.RESULTS_DIR, "anomaly_ae")
PLAN_PATH = os.path.join("results", "anomaly_ae", "PLAN.md")
DETECTORS = ["Federated AE", "Local AE", "Central AE", "Central IF"]
COMPARISONS = [("Federated AE", "Central IF"), ("Federated AE", "Local AE")]
BOOT_METRICS = ["PR-AUC", "ROC-AUC", "Critical precision"]
# PLAN.md section 6, fixed before any AE result.
DEPLOY_CI_FLOOR = -0.02
DEPLOY_MIN_SEEDS = 2
DEPLOY_SEED, DEPLOY_MODE = 42, "iid"
ISOLATION_FOREST_PATH = os.path.join("models", "isolation_forest.pkl")
# Local / Central epoch budget = the federated round budget (FL_NUM_ROUNDS shortens a dry run).
EPOCHS = int(os.environ.get("FL_NUM_ROUNDS", cfg.AE_MAX_ROUNDS))


# Read-only inputs always come from the real project folders, outputs from
# cfg (which EXPERIMENT_OUTPUT_ROOT redirects for a dry run).
def classifier_dir(seed, mode):
    return os.path.join("models", "scenarios_multiseed", f"seed_{seed}", mode)


def classifier_results_dir(seed, mode):
    return os.path.join("results", "scenarios_multiseed", f"seed_{seed}", mode)


def ae_fl_dirs(seed, mode, b):
    """(results dir, checkpoint dir) of a federated AE run (config FAMILY_SUFFIX "_ae_b<k>")."""
    tail = os.path.join(f"seed_{seed}", f"{mode}_ae_b{b}")
    return (os.path.join(cfg.RESULTS_DIR, "scenarios_multiseed", tail),
            os.path.join(cfg.MODELS_DIR, "scenarios_multiseed", tail, "checkpoints"))


# ============================================================
# Selection and thresholds (no labels anywhere in this section)
# ============================================================

def select_federated(seed, mode):
    """Round and bottleneck with the lowest pooled monitor loss over the grid."""
    candidates = []
    for b in cfg.AE_BOTTLENECK_GRID:
        results_dir, checkpoints = ae_fl_dirs(seed, mode, b)
        curve = pd.read_csv(os.path.join(results_dir, "ae_monitor_curve.csv"))
        best = curve.loc[curve["pooled_monitor_loss"].idxmin()]
        candidates.append({"bottleneck": b, "round": int(best["round"]), "monitor_loss": float(best["pooled_monitor_loss"]),
                           "rounds_run": int(curve["round"].max()),
                           "checkpoint": os.path.join(checkpoints, f"ae_round_{int(best['round']):02d}.pkl")})
    chosen = min(candidates, key=lambda c: (c["monitor_loss"], c["bottleneck"]))
    return chosen, candidates


def select_trained(X_train, X_monitor, seed):
    """Local / Central AE: best epoch per bottleneck, then the lower monitor loss."""
    runs = []
    for b in cfg.AE_BOTTLENECK_GRID:
        model, epoch, loss, history = ae.train_with_monitor(X_train, X_monitor, b, seed, EPOCHS)
        runs.append({"bottleneck": b, "epoch": epoch, "monitor_loss": loss, "model": model, "history": history})
    return min(runs, key=lambda r: (r["monitor_loss"], r["bottleneck"])), runs


# ============================================================
# Metrics (labels used only from here on)
# ============================================================

def detector_metrics(y, score, flag):
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    return {"Rows": int(len(y)), "Frauds": int(y.sum()), "Flagged": int(flag.sum()),
            "Flag rate": float(flag.mean()), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "Recall": tp / (tp + fn) if tp + fn else 0.0, "Precision": tp / (tp + fp) if tp + fp else 0.0,
            "False Positive Rate": fp / (fp + tn) if fp + tn else 0.0,
            "ROC-AUC": float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else np.nan,
            "PR-AUC": float(average_precision_score(y, score)) if y.sum() else np.nan}


def priority_tiers(y, classifier_flag, anomaly_flag):
    tiers = {"Critical": classifier_flag & anomaly_flag, "High": classifier_flag & ~anomaly_flag,
             "Medium": ~classifier_flag & anomaly_flag}
    row = {}
    for tier, mask in tiers.items():
        row[f"{tier} rows"] = int(mask.sum())
        row[f"{tier} frauds"] = int((mask & (y == 1)).sum())
        row[f"{tier} false alarms"] = int((mask & (y == 0)).sum())
    row["Critical precision"] = row["Critical frauds"] / row["Critical rows"] if row["Critical rows"] else np.nan
    row["Frauds missed by both"] = int((~classifier_flag & ~anomaly_flag & (y == 1)).sum())
    return row


def _weighted_metrics(y, score, critical, w):
    crit = w @ critical
    return {"PR-AUC": average_precision_score(y, score, sample_weight=w),
            "ROC-AUC": roc_auc_score(y, score, sample_weight=w),
            "Critical precision": (w @ (critical & (y == 1))) / crit if crit else np.nan}


def bootstrap(y_by_bank, scores, critical, rng, iterations):
    """
    Paired bootstrap, stratified by bank: each bank's test rows are resampled
    independently and every detector is scored on the same resample. Pooled
    rows for both comparisons; bank rows for PR-AUC.
    """
    banks = list(y_by_bank)
    y_all = np.concatenate([y_by_bank[b] for b in banks])
    pooled = {d: np.concatenate([scores[d][b] for b in banks]) for d in scores}
    pooled_crit = {d: np.concatenate([critical[d][b] for b in banks]) for d in critical}

    def evaluate(weights):
        w_all = np.concatenate([weights[b] for b in banks])
        values = {d: _weighted_metrics(y_all, pooled[d], pooled_crit[d], w_all) for d in scores}
        out = {}
        for a, b in COMPARISONS:
            for metric in BOOT_METRICS:
                out[("pooled", a, b, metric)] = values[a][metric] - values[b][metric]
            for bank in banks:
                out[(bank, a, b, "PR-AUC")] = (
                    average_precision_score(y_by_bank[bank], scores[a][bank], sample_weight=weights[bank])
                    - average_precision_score(y_by_bank[bank], scores[b][bank], sample_weight=weights[bank]))
        return out

    observed = evaluate({b: np.ones(len(y)) for b, y in y_by_bank.items()})
    draws = {key: [] for key in observed}
    for _ in range(iterations):
        weights = {b: np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
                   for b, y in y_by_bank.items()}
        for key, value in evaluate(weights).items():
            draws[key].append(value)

    rows = []
    for (level, a, b, metric), value in observed.items():
        d = np.asarray(draws[(level, a, b, metric)], dtype=float)
        d = d[~np.isnan(d)]
        low, high = np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan)
        rows.append({"level": "pooled" if level == "pooled" else "bank", "bank": level,
                     "comparison": f"{a} - {b}", "metric": metric, "Observed difference": float(value),
                     "CI 2.5%": float(low), "CI 97.5%": float(high), "valid resamples": int(len(d))})
    return rows


# ============================================================
# Worker: one seed and one scenario (EXP_SEED / FL_SCENARIO set)
# ============================================================

def run_worker(run_dir, iterations):
    seed, mode = cfg.RANDOM_STATE, cfg.FL_SCENARIO
    out = os.path.join(run_dir, f"seed_{seed}", SHORT[mode])
    os.makedirs(out, exist_ok=True)
    labels = {"seed": seed, "scenario": SHORT[mode]}
    scaler_path = os.path.join(classifier_dir(seed, mode), "shared_scaler.pkl")
    scaler = load_scaler(scaler_path)
    bank_paths = {b: os.path.join(cfg.SCENARIO_DATA_DIR, mode, f"{b}_train.csv") for b in cfg.BANK_NAMES}

    # ---- unlabelled training rows, one bank at a time ----------------
    X_bank, split = {}, {}
    for bank in cfg.BANK_NAMES:
        X_bank[bank] = ae.load_unlabelled(bank_paths[bank], scaler)
        split[bank] = ae.split_monitor(X_bank[bank], seed, bank_stream(bank))

    # ---- 1-2. federated selection and histogram threshold ---------------
    fed_choice, fed_candidates = select_federated(seed, mode)
    fed_model = joblib.load(fed_choice["checkpoint"])
    fed_counts = {bank: ae.error_histogram(ae.reconstruction_errors(fed_model, X_bank[bank])) for bank in cfg.BANK_NAMES}
    fed_threshold = ae.threshold_from_histogram(sum(fed_counts.values()), cfg.AE_TARGET_FLAG_RATE)
    ae.histogram_table(fed_counts).to_csv(os.path.join(out, "federated_threshold_histograms.csv"), index=False)

    # ---- 3. Local and Central AEs ---------------------------------------
    local, local_threshold, histories, selection = {}, {}, [], []
    for c in fed_candidates:
        selection.append({**labels, "detector": "Federated AE", "bank": "all", "bottleneck": c["bottleneck"],
                          "selected unit": c["round"], "monitor loss": c["monitor_loss"],
                          "chosen": c["bottleneck"] == fed_choice["bottleneck"]})
    for bank in cfg.BANK_NAMES:
        chosen, runs = select_trained(*split[bank], seed)
        local[bank] = chosen["model"]
        local_threshold[bank] = ae.threshold_from_histogram(
            ae.error_histogram(ae.reconstruction_errors(chosen["model"], X_bank[bank])), cfg.AE_TARGET_FLAG_RATE)
        for r in runs:
            selection.append({**labels, "detector": "Local AE", "bank": bank, "bottleneck": r["bottleneck"],
                              "selected unit": r["epoch"], "monitor loss": r["monitor_loss"], "chosen": r is chosen})
            histories += [{**labels, "detector": "Local AE", "bank": bank, "bottleneck": r["bottleneck"], **h}
                          for h in r["history"]]
    union_train = np.concatenate([split[b][0] for b in cfg.BANK_NAMES])
    union_monitor = np.concatenate([split[b][1] for b in cfg.BANK_NAMES])
    central_choice, runs = select_trained(union_train, union_monitor, seed)
    central = central_choice["model"]
    central_counts = sum(ae.error_histogram(ae.reconstruction_errors(central, X_bank[b])) for b in cfg.BANK_NAMES)
    central_threshold = ae.threshold_from_histogram(central_counts, cfg.AE_TARGET_FLAG_RATE)
    for r in runs:
        selection.append({**labels, "detector": "Central AE", "bank": "all", "bottleneck": r["bottleneck"],
                          "selected unit": r["epoch"], "monitor loss": r["monitor_loss"], "chosen": r is central_choice})
        histories += [{**labels, "detector": "Central AE", "bank": "all", "bottleneck": r["bottleneck"], **h}
                      for h in r["history"]]

    # Training flag rates (each detector on its own training rows, no labels).
    train_rates = {"Federated AE": float(np.mean(np.concatenate(
        [ae.reconstruction_errors(fed_model, X_bank[b]) for b in cfg.BANK_NAMES]) > fed_threshold)),
        "Central AE": float(np.mean(np.concatenate(
            [ae.reconstruction_errors(central, X_bank[b]) for b in cfg.BANK_NAMES]) > central_threshold)),
        "Local AE": float(np.mean(np.concatenate(
            [ae.reconstruction_errors(local[b], X_bank[b]) > local_threshold[b] for b in cfg.BANK_NAMES])))}
    del X_bank, split, union_train, union_monitor

    # ---- 4-5. evaluation on the bank test slices (labels from here) ------
    isolation = joblib.load(ISOLATION_FOREST_PATH)
    classifier = joblib.load(os.path.join(classifier_dir(seed, mode), "federated_global_sgd.pkl"))
    classifier_threshold = float(pd.read_csv(os.path.join(
        classifier_results_dir(seed, mode), "federated_final_results.csv")).iloc[0]["Threshold"])

    y, scores, flags, cls_flag = {}, {d: {} for d in DETECTORS}, {d: {} for d in DETECTORS}, {}
    for bank in cfg.BANK_NAMES:
        df = pd.read_csv(os.path.join(heldout_dir(seed, mode), f"{bank}_test.csv"))
        X_cls, y[bank] = transform(df, scaler)
        X = ae.scale_features(df, scaler)
        cls_flag[bank] = fraud_scores(classifier, X_cls) >= classifier_threshold
        for name, model, t in (("Federated AE", fed_model, fed_threshold), ("Central AE", central, central_threshold),
                               ("Local AE", local[bank], local_threshold[bank])):
            scores[name][bank] = ae.reconstruction_errors(model, X)
            flags[name][bank] = scores[name][bank] > t
        features = df[cfg.FEATURE_COLUMNS]
        scores["Central IF"][bank] = -isolation.decision_function(features)
        flags["Central IF"][bank] = isolation.predict(features) == -1

    rows, tier_rows = [], []
    for name in DETECTORS:
        for bank in [*cfg.BANK_NAMES, "pooled"]:
            pick = cfg.BANK_NAMES if bank == "pooled" else [bank]
            yy = np.concatenate([y[b] for b in pick])
            sc = np.concatenate([scores[name][b] for b in pick])
            fl = np.concatenate([flags[name][b] for b in pick])
            cf = np.concatenate([cls_flag[b] for b in pick])
            rows.append({**labels, "detector": name, "bank": bank, **detector_metrics(yy, sc, fl)})
            tier_rows.append({**labels, "detector": name, "bank": bank, **priority_tiers(yy, cf, fl)})

    critical = {d: {b: cls_flag[b] & flags[d][b] for b in cfg.BANK_NAMES} for d in DETECTORS}
    boot = bootstrap(y, scores, critical, np.random.default_rng([seed, 1601]), iterations)

    pd.DataFrame(rows).to_csv(os.path.join(out, "detector_results.csv"), index=False)
    pd.DataFrame(tier_rows).to_csv(os.path.join(out, "review_priority.csv"), index=False)
    pd.DataFrame([{**labels, **r} for r in boot]).to_csv(os.path.join(out, "bootstrap_results.csv"), index=False)
    pd.DataFrame(selection).to_csv(os.path.join(out, "selection.csv"), index=False)
    pd.DataFrame(histories).to_csv(os.path.join(out, "epoch_history.csv"), index=False)
    with open(os.path.join(out, "inputs.json"), "w") as f:
        json.dump({
            **labels, "mode": mode, "bank_train_files": bank_paths, "scaler": scaler_path,
            "federated_selection": fed_choice, "federated_threshold": fed_threshold,
            "local_thresholds": local_threshold, "central_threshold": central_threshold,
            "central_selection": {"bottleneck": central_choice["bottleneck"], "epoch": central_choice["epoch"]},
            "training_flag_rates": train_rates, "target_flag_rate": cfg.AE_TARGET_FLAG_RATE,
            "classifier": os.path.join(classifier_dir(seed, mode), "federated_global_sgd.pkl"),
            "classifier_threshold_log_odds": classifier_threshold, "isolation_forest": ISOLATION_FOREST_PATH,
            "bank_test_dir": heldout_dir(seed, mode),
            "labels_used_for": "final evaluation only (this worker's evaluation section)",
        }, f, indent=2)
    print(f"seed {seed} {SHORT[mode]}: fed b={fed_choice['bottleneck']} round {fed_choice['round']}, "
          f"threshold {fed_threshold:.4g}; done")


# ============================================================
# Driver: workers, summary, deployment decision
# ============================================================

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _collect(run_dir, name, seeds):
    return pd.concat([pd.read_csv(os.path.join(run_dir, f"seed_{s}", SHORT[m], name))
                      for s in seeds for m in cfg.SCENARIO_MODES], ignore_index=True)


def _fmt(values, digits=4):
    values = pd.Series(values, dtype=float).dropna()
    if values.empty:
        return "n/a"
    sd = values.std(ddof=1) if len(values) > 1 else 0.0
    return f"{values.mean():.{digits}f} ± {sd:.{digits}f}"


def deployment_decision(boot, seeds):
    rule = boot[(boot["level"] == "pooled") & (boot["comparison"] == "Federated AE - Central IF")
                & (boot["metric"] == "PR-AUC")]
    per_scenario = {}
    for mode in NON_IID:
        sub = rule[rule["scenario"] == SHORT[mode]]
        passing = int((sub["CI 2.5%"] > DEPLOY_CI_FLOOR).sum())
        per_scenario[SHORT[mode]] = {"seeds_passing": passing, "seeds": int(len(sub)),
                                     "ci_lower_bounds": dict(zip(sub["seed"].astype(int).astype(str), sub["CI 2.5%"].round(4)))}
    deploy = all(v["seeds_passing"] >= DEPLOY_MIN_SEEDS for v in per_scenario.values())
    return {"rule": f"deploy if, in each non-IID scenario, in >= {DEPLOY_MIN_SEEDS} of {len(seeds)} seeds, the 95% "
                    f"bootstrap CI lower bound of pooled PR-AUC (Federated AE - Central IF) > {DEPLOY_CI_FLOOR}",
            "per_scenario": per_scenario, "deploy_federated_ae": bool(deploy)}


def write_deployment(run_dir, run_id, decision):
    """Deployed artifacts the API reads. Written either way, so the dashboard states the outcome."""
    deploy_dir = os.path.join(cfg.MODELS_DIR, "anomaly")
    os.makedirs(deploy_dir, exist_ok=True)
    pointer = {"run_id": run_id, "run_dir": run_dir.replace("\\", "/"), "post_hoc_design_change": True,
               "plan": PLAN_PATH, "decision": decision, "target_flag_rate": cfg.AE_TARGET_FLAG_RATE}
    if decision["deploy_federated_ae"]:
        with open(os.path.join(run_dir, f"seed_{DEPLOY_SEED}", DEPLOY_MODE, "inputs.json")) as f:
            inputs = json.load(f)
        choice = inputs["federated_selection"]
        info = {"detector": "Federated autoencoder",
                "training": "Federated (Flower FedAvg over 3 banks, TLS, signed updates); no raw rows or labels shared",
                "partition": f"official IID partition (seed {DEPLOY_SEED})", "bottleneck": choice["bottleneck"],
                "selected_round": choice["round"], "threshold": inputs["federated_threshold"],
                "threshold_method": "summed bank error histograms at the alert budget",
                "target_flag_rate": cfg.AE_TARGET_FLAG_RATE, "run_id": run_id, "post_hoc_design_change": True}
        detector = ae.AutoencoderDetector(joblib.load(choice["checkpoint"]), load_scaler(inputs["scaler"]),
                                          inputs["federated_threshold"], info)
        model_path = os.path.join(deploy_dir, "federated_autoencoder.pkl")
        joblib.dump(detector, model_path)
        test = pd.read_csv(cfg.COMMON_TEST_PATH)
        score = detector.score(test)
        predictions = test[cfg.FEATURE_COLUMNS].copy()
        predictions["Actual Class"] = test[cfg.TARGET_COLUMN].astype(int).values
        predictions["Anomaly Score"] = score
        predictions["Anomaly Prediction"] = (score > detector.threshold).astype(int)
        predictions["Anomaly Label"] = np.where(predictions["Anomaly Prediction"] == 1, "Anomaly", "Normal")
        predictions_path = os.path.join(cfg.RESULTS_DIR, "anomaly_ae", "deployed_predictions.csv")
        predictions.sort_values("Anomaly Score", ascending=False).to_csv(predictions_path, index=False)
        pointer.update({"active": "federated_ae", "model": model_path.replace("\\", "/"),
                        "model_sha256": sha256(model_path), "predictions": predictions_path.replace("\\", "/"),
                        "monitor_curve": os.path.join(ae_fl_dirs(DEPLOY_SEED, DEPLOY_MODE, choice["bottleneck"])[0],
                                                      "ae_monitor_curve.csv").replace("\\", "/"),
                        **{k: info[k] for k in ("detector", "training", "partition", "bottleneck", "selected_round",
                                                "threshold", "threshold_method")}})
    else:
        pointer.update({"active": "central_if", "detector": "Isolation Forest (central baseline)",
                        "training": "Central: trained on the pooled training data of all banks"})
    with open(os.path.join(deploy_dir, "deployed_detector.json"), "w") as f:
        json.dump(pointer, f, indent=2)
    return pointer


def summarise(run_dir, run_id, seeds, fed_run_id, protected_before):
    summary = os.path.join(run_dir, "summary")
    os.makedirs(summary, exist_ok=True)
    results = _collect(run_dir, "detector_results.csv", seeds)
    tiers = _collect(run_dir, "review_priority.csv", seeds)
    boot = _collect(run_dir, "bootstrap_results.csv", seeds)
    selection = _collect(run_dir, "selection.csv", seeds)
    for name, df in (("detector_results.csv", results), ("review_priority.csv", tiers),
                     ("bootstrap_results.csv", boot), ("selection.csv", selection)):
        df.to_csv(os.path.join(summary, name), index=False)

    merged = results.merge(tiers, on=["seed", "scenario", "detector", "bank"])
    table = []
    for mode in cfg.SCENARIO_MODES:
        for name in DETECTORS:
            sub = merged[(merged["scenario"] == SHORT[mode]) & (merged["detector"] == name) & (merged["bank"] == "pooled")]
            table.append({"Scenario": SHORT[mode], "Detector": name, "Seeds": int(sub["seed"].nunique()),
                          "PR-AUC": _fmt(sub["PR-AUC"]), "ROC-AUC": _fmt(sub["ROC-AUC"]),
                          "Critical precision": _fmt(sub["Critical precision"]),
                          "Flag rate": _fmt(sub["Flag rate"] * 100, 2) + "%", "Recall": _fmt(sub["Recall"]),
                          "Critical frauds": _fmt(sub["Critical frauds"], 1),
                          "Critical false alarms": _fmt(sub["Critical false alarms"], 1)})
    pd.DataFrame(table).to_csv(os.path.join(summary, "summary_pooled_mean_sd.csv"), index=False)

    bank_table = []
    for mode in cfg.SCENARIO_MODES:
        for bank in cfg.BANK_NAMES:
            sel = merged[(merged["scenario"] == SHORT[mode]) & (merged["bank"] == bank)]
            ci = boot[(boot["scenario"] == SHORT[mode]) & (boot["bank"] == bank)
                      & (boot["comparison"] == "Federated AE - Local AE") & (boot["metric"] == "PR-AUC")]
            row = {"Scenario": SHORT[mode], "Bank": bank,
                   "Test frauds (mean)": round(float(sel[sel["detector"] == "Local AE"]["Frauds"].mean()), 1)}
            for name in DETECTORS:
                row[f"{name} PR-AUC"] = _fmt(sel[sel["detector"] == name]["PR-AUC"])
            row["Fed AE better than Local (CI > 0, seeds)"] = f"{int((ci['CI 2.5%'] > 0).sum())}/{len(ci)}"
            row["Fed AE worse than Local (CI < 0, seeds)"] = f"{int((ci['CI 97.5%'] < 0).sum())}/{len(ci)}"
            bank_table.append(row)
    pd.DataFrame(bank_table).to_csv(os.path.join(summary, "summary_bank_pr_auc.csv"), index=False)

    ci_table = boot[boot["level"] == "pooled"].copy()
    ci_table["CI excludes 0"] = (ci_table["CI 2.5%"] > 0) | (ci_table["CI 97.5%"] < 0)
    ci_table.to_csv(os.path.join(summary, "bootstrap_pooled.csv"), index=False)

    decision = deployment_decision(boot, seeds)
    deployment = write_deployment(run_dir, run_id, decision)
    protected_after = {p: sha256(p) for p in protected_before}
    changed = sorted(p for p in protected_before if protected_before[p] != protected_after[p])
    manifest = {
        "run_id": run_id, "federated_training_run_id": fed_run_id,
        "finished": datetime.now(timezone.utc).isoformat(),
        "status": "POST-HOC DESIGN CHANGE - the anomaly detector was originally a central Isolation Forest; "
                  "the federated AE was added afterwards (results/anomaly_ae/PLAN.md)",
        "plan": PLAN_PATH, "plan_sha256": sha256(PLAN_PATH),
        "code": {"git_commit": _git("rev-parse", "HEAD"), "uncommitted_changes": bool(_git("status", "--porcelain"))},
        "seeds": seeds, "scenarios": cfg.SCENARIO_MODES,
        "configuration": {"bottleneck_grid": cfg.AE_BOTTLENECK_GRID, "hidden": cfg.AE_HIDDEN, "params": cfg.AE_PARAMS,
                          "max_rounds_or_epochs": cfg.AE_MAX_ROUNDS, "monitor_share": cfg.AE_MONITOR_SHARE,
                          "target_flag_rate": cfg.AE_TARGET_FLAG_RATE, "histogram_edges": cfg.AE_HISTOGRAM_EDGES,
                          "bootstrap_iterations": cfg.BOOTSTRAP_ITERATIONS,
                          "payload_size_limit": cfg.MAX_UPDATE_DELTA_NORM},
        "labels": "never used for training, selection or thresholds; final evaluation only",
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


def protected_files():
    """Classifier and IF outputs that must stay byte-identical."""
    paths = ["models/federated_global_sgd.pkl", "models/shared_scaler.pkl", ISOLATION_FOREST_PATH,
             "results/isolation_forest_results.csv", "results/isolation_forest_predictions.csv",
             "results/federated_final_results.csv", "models/registry/version_index.json"]
    for seed in cfg.MULTI_SEEDS:
        for mode in cfg.SCENARIO_MODES:
            paths += [os.path.join(classifier_dir(seed, mode), "federated_global_sgd.pkl"),
                      os.path.join(classifier_results_dir(seed, mode), "federated_final_results.csv")]
    return {p: sha256(p) for p in paths if os.path.exists(p)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", help=argparse.SUPPRESS)
    parser.add_argument("--iterations", type=int, default=cfg.BOOTSTRAP_ITERATIONS)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--seeds", type=int, nargs="+", default=cfg.MULTI_SEEDS)
    parser.add_argument("--fed-run-id", default="")
    args = parser.parse_args()
    if args.worker:
        return run_worker(args.run_dir, args.iterations)

    protected_before = protected_files()
    run_id = datetime.now(timezone.utc).strftime("anomaly_ae_%Y%m%dT%H%M%SZ")
    run_dir = os.path.join(OUT_ROOT, run_id)
    os.makedirs(run_dir)
    print(f"Run {run_id} -> {run_dir}", flush=True)
    jobs = [(s, m) for s in args.seeds for m in cfg.SCENARIO_MODES]
    started = []
    for seed, mode in jobs:
        while sum(p.poll() is None for p, _ in started) >= args.parallel:
            next(p for p, _ in started if p.poll() is None).wait()
        env = {k: v for k, v in os.environ.items()
               if k not in ("EXP_SEED", "FL_SCENARIO", "FL_RUN_TAG", "MODEL_FAMILY", "AE_BOTTLENECK", "FL_STRATEGY")}
        env.update({"EXP_SEED": str(seed), "FL_SCENARIO": mode, "RUN_ID": run_id, "PYTHONIOENCODING": "utf-8"})
        log = open(os.path.join(run_dir, f"worker_seed{seed}_{SHORT[mode]}.log"), "w", encoding="utf-8")
        started.append((subprocess.Popen(
            [sys.executable, "-m", "src.experiments.anomaly_ae_experiment", "--worker", "--run-dir", run_dir,
             "--iterations", str(args.iterations)], env=env, stdout=log, stderr=subprocess.STDOUT), log))
    for process, log in started:
        process.wait()
        log.close()
    failed = [f"seed {s} {SHORT[m]}" for s, m in jobs
              if not os.path.exists(os.path.join(run_dir, f"seed_{s}", SHORT[m], "inputs.json"))]
    if failed:
        raise SystemExit(f"Workers failed: {failed} - see {run_dir}/worker_*.log")
    summarise(run_dir, run_id, args.seeds, args.fed_run_id, protected_before)


if __name__ == "__main__":
    main()
