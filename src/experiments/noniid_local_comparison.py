"""
Non-IID local-comparison experiment: Objective 2 (Federated vs Local-only)
under every existing scenario (IID, quantity, label, feature, combined skew)
and seed (42, 43, 44), with Local, Centralized and Federated SGD all built
on the SAME scenario-specific partition and federated scaler.

Design (decided before any result was seen):
  training       each scenario's existing bank partitions, unchanged
  validation     the shared validation.csv for every model - epoch, round
                 and threshold selection follow the existing protocol
  test           bank-specific test populations: the scenario's own
                 partition rule applied to common_test.csv with every
                 parameter (Amount boundaries, class shares) taken from the
                 training partition (src/experiments/heldout_partitions.py);
                 common_test as a whole is a supplementary population
  Local SGD      one model per bank, trained only on that bank's partition,
                 evaluated on that bank's test population
  Centralized    one model on the union of the scenario's bank partitions
                 (context only - never the Objective 2 denominator)
  Federated      the already-trained, validation-selected federated model
                 of that seed/scenario (models/scenarios_multiseed/...),
                 reused unchanged - not retrained
  pooled Local   micro-pooled confusion counts of each bank's model on its
                 own test population (TP_A + TP_B + TP_C, ...); Federated
                 pooled = the global model on the same three populations
  SGD settings   SGD_BASE_PARAMS, dampened class weights, MAX_EPOCHS, best
                 validation PR-AUC epoch, PR-curve thresholds on log-odds,
                 matched recall at MATCHED_RECALL_TARGET - all unchanged

Nothing existing is overwritten: outputs go to
results/noniid_local_comparison/<run_id>/ only.

    python -m src.experiments.noniid_local_comparison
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
from sklearn.metrics import average_precision_score

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config import config as cfg
from src.experiments.heldout_partitions import build_bank_tests, heldout_dir
from src.models.sgd_training import CENTRALIZED_STREAM, bank_stream, train_with_validation
from src.preprocessing.preprocessing import load_scaler, transform
from src.utils.evaluation import (
    fpr_from_counts,
    fpr_reduction_percent,
    fraud_scores,
    metrics_from_predictions,
    select_best_threshold,
    select_threshold_for_recall,
)
from src.utils.imbalance import compute_dampened_class_weight

# FedProx extension runs (FL_STRATEGY=fedprox) get their own root, so the
# official comparison the dashboard reads is never mistaken for them.
OUT_ROOT = os.path.join("results", f"noniid_local_comparison{cfg.STRATEGY_SUFFIX}")
SHORT = {"iid": "iid", "non_iid_quantity": "quantity", "non_iid_label": "label",
         "non_iid_feature": "feature", "non_iid_combined": "combined"}
POINTS = ("official", "matched recall")
TARGET_FPR_REDUCTION = cfg.TARGET_FPR_REDUCTION_PERCENT
CONFUSION = ["TP", "TN", "FP", "FN"]


# ============================================================
# Worker: one seed and one scenario (EXP_SEED / FL_SCENARIO set)
# ============================================================

def _thresholds(model, X_val, y_val):
    score = fraud_scores(model, X_val)
    return {"official": select_best_threshold(y_val, score),
            "matched recall": select_threshold_for_recall(y_val, score)}


def _metrics_row(y, score, threshold, **labels):
    row = metrics_from_predictions(y, score, threshold)
    row["False Positive Rate"] = fpr_from_counts(row["FP"], row["TN"])
    return {**labels, **row}


def _pooled_row(rows, **labels):
    counts = {k: int(sum(r[k] for r in rows)) for k in CONFUSION}
    tp, tn, fp, fn = (counts[k] for k in CONFUSION)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {**labels, **counts, "Precision": precision, "Recall": recall,
            "F1-score": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "False Positive Rate": fpr_from_counts(fp, tn), "Accuracy": (tp + tn) / sum(counts.values())}


def _weighted(y, score, threshold, w):
    pred = score >= threshold
    pos = y == 1
    tp, fp = w @ (pred & pos), w @ (pred & ~pos)
    fn, tn = w @ (~pred & pos), w @ (~pred & ~pos)
    return tp, fp, fn, tn


def _f1_fpr(tp, fp, fn, tn):
    return (2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0), (fp / (fp + tn) if fp + tn else 0.0)


def _ci(draws, observed):
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"Observed difference": observed, "CI 2.5%": float(low), "CI 97.5%": float(high),
            "CI excludes 0": bool(low > 0 or high < 0), "Share of resamples > 0": float((draws > 0).mean())}


def _bootstrap(bank_data, local_scores, fed_scores, thresholds, rng, iterations):
    """
    Paired bootstrap of Federated - Local. Bank level: resample that bank's
    test rows and score both models on the same resample. Pooled: resample
    each bank's rows independently (stratified by bank) and micro-pool.
    """
    rows = []
    draws = {(b, p, m): [] for b in [*bank_data, "pooled"] for p in POINTS for m in ("F1-score", "FPR", "PR-AUC")}

    def evaluate(weights):
        out = {}
        for point in POINTS:
            pooled_local, pooled_fed = np.zeros(4), np.zeros(4)
            for bank, (_, y) in bank_data.items():
                w = weights[bank]
                loc = np.array(_weighted(y, local_scores[bank], thresholds[f"local_{bank}"][point], w))
                fed = np.array(_weighted(y, fed_scores[bank], thresholds["federated"][point], w))
                pooled_local += loc
                pooled_fed += fed
                (lf1, lfpr), (ff1, ffpr) = _f1_fpr(*loc), _f1_fpr(*fed)
                out[(bank, point, "F1-score")] = ff1 - lf1
                out[(bank, point, "FPR")] = ffpr - lfpr
                if point == "official":
                    out[(bank, point, "PR-AUC")] = (
                        average_precision_score(y, fed_scores[bank], sample_weight=w)
                        - average_precision_score(y, local_scores[bank], sample_weight=w))
            (lf1, lfpr), (ff1, ffpr) = _f1_fpr(*pooled_local), _f1_fpr(*pooled_fed)
            out[("pooled", point, "F1-score")] = ff1 - lf1
            out[("pooled", point, "FPR")] = ffpr - lfpr
        return out

    observed = evaluate({bank: np.ones(len(y)) for bank, (_, y) in bank_data.items()})
    for _ in range(iterations):
        weights = {bank: np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
                   for bank, (_, y) in bank_data.items()}
        for key, value in evaluate(weights).items():
            draws[key].append(value)

    for (bank, point, metric), value in observed.items():
        rows.append({"level": "pooled" if bank == "pooled" else "bank", "bank": bank,
                     "operating point": point, "metric": f"Delta {metric} (Federated - Local)",
                     **_ci(np.asarray(draws[(bank, point, metric)]), value)})
    return rows


def run_worker(run_dir, iterations):
    seed, mode = cfg.RANDOM_STATE, cfg.FL_SCENARIO
    out = os.path.join(run_dir, f"seed_{seed}", SHORT[mode])
    os.makedirs(out, exist_ok=True)
    labels = {"seed": seed, "scenario": SHORT[mode]}

    scaler = load_scaler(cfg.SHARED_SCALER_PATH)
    X_val, y_val = transform(pd.read_csv(cfg.VALIDATION_PATH), scaler)
    X_common, y_common = transform(pd.read_csv(cfg.COMMON_TEST_PATH), scaler)
    bank_tests, heldout_manifest = build_bank_tests(mode)
    bank_data = {bank: transform(df, scaler) for bank, df in bank_tests.items()}

    # ---- models -------------------------------------------------
    models, histories, train_stats = {}, [], {}
    train_frames = []
    for bank in cfg.BANK_NAMES:
        df = pd.read_csv(cfg.BANK_TRAIN_PATHS[bank])
        train_frames.append(df)
        X, y = transform(df, scaler)
        model, epoch, history = train_with_validation(
            compute_dampened_class_weight(y), X, y, X_val, y_val, stream=bank_stream(bank))
        models[f"local_{bank}"] = model
        histories += [{**labels, "model": f"Local {bank}", **h, "Selected": h["Epoch"] == epoch} for h in history]
        train_stats[bank] = {"records": int(len(y)), "fraud": int(y.sum()), "selected_epoch": epoch}

    union = pd.concat(train_frames, ignore_index=True)
    X, y = transform(union, scaler)
    model, epoch, history = train_with_validation(
        compute_dampened_class_weight(y), X, y, X_val, y_val, stream=CENTRALIZED_STREAM)
    models["centralized"] = model
    histories += [{**labels, "model": "Centralized", **h, "Selected": h["Epoch"] == epoch} for h in history]
    train_stats["centralized"] = {"records": int(len(y)), "fraud": int(y.sum()), "selected_epoch": epoch}

    federated_path = os.path.join(cfg.FL_MODELS_DIR, "federated_global_sgd.pkl")
    models["federated"] = joblib.load(federated_path)

    thresholds = {name: _thresholds(m, X_val, y_val) for name, m in models.items()}
    display = {"federated": "Federated", "centralized": "Centralized",
               **{f"local_{b}": f"Local {b}" for b in cfg.BANK_NAMES}}

    # ---- evaluation ---------------------------------------------
    bank_rows, pooled_rows, common_rows = [], [], []
    scores_on_bank = {name: {bank: fraud_scores(m, Xb) for bank, (Xb, _) in bank_data.items()}
                      for name, m in models.items()}
    for point in POINTS:
        per_model_bank = {}
        for bank, (_, yb) in bank_data.items():
            for name in (f"local_{bank}", "federated", "centralized"):
                row = _metrics_row(yb, scores_on_bank[name][bank], thresholds[name][point],
                                   **labels, bank=bank, model=display[name] if name != f"local_{bank}" else "Local",
                                   **{"operating point": point})
                bank_rows.append(row)
                per_model_bank.setdefault(name if not name.startswith("local") else "local", []).append(row)

        for name, rows in per_model_bank.items():
            pooled = _pooled_row(rows, **labels, model={"local": "Local (each bank on own test)",
                                                        "federated": "Federated", "centralized": "Centralized"}[name],
                                 **{"operating point": point})
            if name != "local":
                score = np.concatenate([scores_on_bank[name][b] for b in bank_data])
                y_all = np.concatenate([yb for _, yb in bank_data.values()])
                pooled.update({"PR-AUC": average_precision_score(y_all, score),
                               "ROC-AUC": metrics_from_predictions(y_all, score, 0)["ROC-AUC"]})
            pooled_rows.append(pooled)

        common_scores = {name: fraud_scores(m, X_common) for name, m in models.items()}
        legacy = []
        for name in models:
            row = _metrics_row(y_common, common_scores[name], thresholds[name][point], **labels,
                               model=display[name], **{"operating point": point})
            common_rows.append(row)
            if name.startswith("local"):
                legacy.append(row)
        common_rows.append(_pooled_row(legacy, **labels, model="Local (each model on full common test, summed)",
                                       **{"operating point": point}))

    # FPR reduction / Delta F1 of Federated vs the matching Local result.
    for rows, key in ((bank_rows, "bank"), (pooled_rows, None)):
        for row in rows:
            match = [r for r in rows if r["operating point"] == row["operating point"]
                     and r["model"].startswith("Local") and (key is None or r["bank"] == row["bank"])]
            if row["model"] == "Federated" and match:
                row["FPR reduction vs Local (%)"] = fpr_reduction_percent(match[0], row)
                row["Delta F1 vs Local"] = row["F1-score"] - match[0]["F1-score"]

    # ---- consistency checks ---------------------------------------
    checks = []
    stored_dir = os.path.join(cfg.SCENARIO_RESULTS_DIR, mode)
    stored_fed = pd.read_csv(os.path.join(cfg.FL_RESULTS_DIR, "federated_final_results.csv")).iloc[0]
    fed_common = next(r for r in common_rows if r["model"] == "Federated" and r["operating point"] == "official")
    checks.append({**labels, "check": "reused federated model reproduces stored threshold and common-test counts",
                   "pass": bool(np.isclose(thresholds["federated"]["official"], stored_fed["Threshold"])
                                and all(int(fed_common[k]) == int(stored_fed[k]) for k in CONFUSION))})
    if mode == "iid":
        stored_local = pd.read_csv(os.path.join(stored_dir, "local_sgd_results.csv"))
        for bank in cfg.BANK_NAMES:
            ref = stored_local[stored_local["Model"] == f"{bank} Local SGD"].iloc[0]
            checks.append({**labels, "check": f"Local {bank} reproduces batch-2 epoch and threshold",
                           "pass": bool(int(ref["Selected Epoch"]) == train_stats[bank]["selected_epoch"]
                                        and np.isclose(float(ref["Threshold"]), thresholds[f"local_{bank}"]["official"]))})

    # ---- bootstrap ------------------------------------------------
    rng = np.random.default_rng(seed)
    bootstrap_rows = [{**labels, **r} for r in _bootstrap(
        bank_data, {b: scores_on_bank[f"local_{b}"][b] for b in bank_data},
        scores_on_bank["federated"], thresholds, rng, iterations)]

    # ---- save -----------------------------------------------------
    pd.DataFrame(bank_rows).to_csv(os.path.join(out, "bank_level_results.csv"), index=False)
    pd.DataFrame(pooled_rows).to_csv(os.path.join(out, "pooled_results.csv"), index=False)
    pd.DataFrame(common_rows).to_csv(os.path.join(out, "common_test_results.csv"), index=False)
    pd.DataFrame(bootstrap_rows).to_csv(os.path.join(out, "bootstrap_results.csv"), index=False)
    pd.DataFrame(histories).to_csv(os.path.join(out, "epoch_history.csv"), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(out, "consistency_checks.csv"), index=False)
    with open(os.path.join(out, "inputs.json"), "w") as f:
        json.dump({
            **labels, "mode": mode,
            "bank_train_files": cfg.BANK_TRAIN_PATHS, "scaler": cfg.SHARED_SCALER_PATH,
            "scaler_sha256": _sha256(cfg.SHARED_SCALER_PATH),
            "federated_model": federated_path, "federated_model_sha256": _sha256(federated_path),
            "validation": cfg.VALIDATION_PATH, "bank_test_dir": heldout_dir(seed, mode),
            "bank_test_populations": heldout_manifest["per_bank"], "training": train_stats,
            "thresholds_log_odds": thresholds,
        }, f, indent=2)
    print(f"seed {seed} {SHORT[mode]}: done; checks pass: {all(c['pass'] for c in checks)}")


# ============================================================
# Driver: all seeds and scenarios, then the summaries
# ============================================================

def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ms(values):
    values = pd.Series(values, dtype=float).dropna()
    if values.empty:
        return np.nan, np.nan
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def _fmt(values, digits=4, pct=False):
    mean, std = _ms(values)
    if np.isnan(mean):
        return "n/a"
    return f"{mean:.1f}% ± {std:.1f}" if pct else f"{mean:.{digits}f} ± {std:.{digits}f}"


def _collect(run_dir, name):
    frames = [pd.read_csv(os.path.join(run_dir, f"seed_{s}", SHORT[m], name))
              for s in cfg.MULTI_SEEDS for m in cfg.SCENARIO_MODES]
    return pd.concat(frames, ignore_index=True)


def _interpretation(reductions, f1s, ci_favour):
    met = sum(r >= TARGET_FPR_REDUCTION for r in reductions if not np.isnan(r))
    mean = float(np.nanmean(reductions))
    f1_ok = all(f >= cfg.TARGET_F1 for f in f1s)
    if not f1_ok:
        verdict = "F1 criterion not met in every seed"
    elif met == len(reductions):
        verdict = f"15% FPR-reduction criterion met in all {met} seeds"
    elif mean >= TARGET_FPR_REDUCTION:
        verdict = f"mean meets 15% but only {met}/{len(reductions)} seeds do"
    else:
        verdict = f"15% criterion not met (mean {mean:.1f}%, {met}/{len(reductions)} seeds >= 15%)"
    return f"{verdict}; Federated FPR significantly lower in {ci_favour}/{len(reductions)} seeds (bootstrap CI excludes 0)"


def summarise(run_dir, run_id):
    summary = os.path.join(run_dir, "summary")
    os.makedirs(summary, exist_ok=True)

    bank = _collect(run_dir, "bank_level_results.csv")
    pooled = _collect(run_dir, "pooled_results.csv")
    common = _collect(run_dir, "common_test_results.csv")
    boot = _collect(run_dir, "bootstrap_results.csv")
    checks = _collect(run_dir, "consistency_checks.csv")

    bank.to_csv(os.path.join(summary, "bank_level_results.csv"), index=False)
    pooled.to_csv(os.path.join(summary, "pooled_results.csv"), index=False)
    common.to_csv(os.path.join(summary, "common_test_results.csv"), index=False)
    boot.to_csv(os.path.join(summary, "bootstrap_results.csv"), index=False)
    checks.to_csv(os.path.join(summary, "consistency_checks.csv"), index=False)
    pd.concat([bank[bank["operating point"] == "matched recall"].assign(level="bank"),
               pooled[pooled["operating point"] == "matched recall"].assign(level="pooled")],
              ignore_index=True).to_csv(os.path.join(summary, "matched_recall_results.csv"), index=False)

    order = [SHORT[m] for m in cfg.SCENARIO_MODES]
    metrics = ["F1-score", "Recall", "False Positive Rate", "FP", "PR-AUC", "ROC-AUC",
               "FPR reduction vs Local (%)", "Delta F1 vs Local"]

    def mean_sd(df, keys):
        rows = []
        for key, sub in df.groupby(keys, sort=False):
            row = dict(zip(keys, key))
            row["seeds"] = sub["seed"].nunique()
            for metric in metrics:
                if metric in sub:
                    row[f"{metric} mean"], row[f"{metric} sd"] = _ms(sub[metric])
            rows.append(row)
        return pd.DataFrame(rows)

    mean_sd(pooled, ["scenario", "operating point", "model"]).to_csv(
        os.path.join(summary, "multiseed_pooled_mean_sd.csv"), index=False)
    mean_sd(bank, ["scenario", "operating point", "bank", "model"]).to_csv(
        os.path.join(summary, "multiseed_bank_mean_sd.csv"), index=False)

    def favour(level, point, bank_name=None):
        sub = boot[(boot["level"] == level) & (boot["operating point"] == point)
                   & (boot["metric"] == "Delta FPR (Federated - Local)")]
        if bank_name:
            sub = sub[sub["bank"] == bank_name]
        return sub

    scenario_rows = []
    for scenario in order:
        for point in POINTS:
            fed = pooled[(pooled["scenario"] == scenario) & (pooled["operating point"] == point) & (pooled["model"] == "Federated")].sort_values("seed")
            loc = pooled[(pooled["scenario"] == scenario) & (pooled["operating point"] == point) & (pooled["model"].str.startswith("Local"))].sort_values("seed")
            cen = pooled[(pooled["scenario"] == scenario) & (pooled["operating point"] == point) & (pooled["model"] == "Centralized")].sort_values("seed")
            ci = favour("pooled", point)
            ci = ci[ci["scenario"] == scenario]
            n_favour = int(((ci["CI 97.5%"] < 0)).sum())
            red = fed["FPR reduction vs Local (%)"].tolist()
            scenario_rows.append({
                "Scenario": scenario, "Operating point": point,
                "Comparison": "Federated vs pooled Local (each bank on its own test population)",
                "Federated F1 (mean ± SD)": _fmt(fed["F1-score"]), "Local F1": _fmt(loc["F1-score"]),
                "Centralized F1 (context)": _fmt(cen["F1-score"]),
                "F1 >= 0.60 (all seeds)": bool((fed["F1-score"] >= cfg.TARGET_F1).all()),
                "Federated FPR": _fmt(fed["False Positive Rate"], 6), "Local FPR": _fmt(loc["False Positive Rate"], 6),
                "Federated recall": _fmt(fed["Recall"]), "Local recall": _fmt(loc["Recall"]),
                "FPR reduction (mean ± SD)": _fmt(red, pct=True),
                "FPR reduction per seed": " / ".join(f"{r:.1f}%" for r in red),
                ">= 15% (seeds)": f"{sum(r >= TARGET_FPR_REDUCTION for r in red)}/{len(red)}",
                "Delta FPR CI excludes 0 in favour of Federated (seeds)": f"{n_favour}/{len(red)}",
                "Interpretation": _interpretation(red, fed["F1-score"].tolist(), n_favour),
            })
    pd.DataFrame(scenario_rows).to_csv(os.path.join(summary, "objective2_by_scenario.csv"), index=False)

    bank_rows = []
    for scenario in order:
        for point in POINTS:
            for bank_name in cfg.BANK_NAMES:
                sel = bank[(bank["scenario"] == scenario) & (bank["operating point"] == point) & (bank["bank"] == bank_name)]
                fed, loc = sel[sel["model"] == "Federated"].sort_values("seed"), sel[sel["model"] == "Local"].sort_values("seed")
                ci = favour("bank", point, bank_name)
                ci = ci[ci["scenario"] == scenario]
                red = fed["FPR reduction vs Local (%)"].tolist()
                bank_rows.append({
                    "Scenario": scenario, "Operating point": point, "Bank": bank_name,
                    "Test frauds (mean)": round(float((loc["TP"] + loc["FN"]).mean()), 1),
                    "Local F1": _fmt(loc["F1-score"]), "Fed F1": _fmt(fed["F1-score"]),
                    "Delta F1 (Fed - Local)": _fmt(fed["Delta F1 vs Local"]),
                    "Local FPR": _fmt(loc["False Positive Rate"], 6), "Fed FPR": _fmt(fed["False Positive Rate"], 6),
                    "Local FP": _fmt(loc["FP"], 1), "Fed FP": _fmt(fed["FP"], 1),
                    "FPR reduction (mean ± SD)": _fmt(red, pct=True),
                    "FPR reduction per seed": " / ".join("n/a" if np.isnan(r) else f"{r:.1f}%" for r in red),
                    ">= 15% (seeds)": f"{sum(r >= TARGET_FPR_REDUCTION for r in red if not np.isnan(r))}/{len(red)}",
                    "Fed FPR significantly lower (seeds)": f"{int((ci['CI 97.5%'] < 0).sum())}/{len(red)}",
                    "Fed FPR significantly higher (seeds)": f"{int((ci['CI 2.5%'] > 0).sum())}/{len(red)}",
                })
    pd.DataFrame(bank_rows).to_csv(os.path.join(summary, "objective2_by_bank.csv"), index=False)

    with open(os.path.join(summary, "experiment_manifest.json"), "w") as f:
        json.dump({
            "run_id": run_id,
            "finished": datetime.now(timezone.utc).isoformat(),
            "code": {"git_commit": _git("rev-parse", "HEAD"), "uncommitted_changes": bool(_git("status", "--porcelain"))},
            "seeds": cfg.MULTI_SEEDS, "scenarios": cfg.SCENARIO_MODES,
            "design": {
                "training": "existing scenario bank partitions (unchanged)",
                "validation": "shared validation.csv for every model (existing protocol)",
                "test": "bank-specific populations from the scenario rule applied to common_test; common_test supplementary",
                "federated": "existing validation-selected models reused, not retrained",
                "pooled_local": "micro-pooled counts, each bank's model on its own test population",
                "objective2_denominator": "pooled Local (Centralized is context only)",
            },
            "configuration": {
                "federated_strategy": cfg.FL_STRATEGY, "fedprox_mu": cfg.FEDPROX_MU,
                "sgd_hyperparameters": cfg.SGD_BASE_PARAMS, "class_weight_method": cfg.CLASS_WEIGHT_METHOD,
                "max_epochs": cfg.MAX_EPOCHS, "selection": f"best validation {cfg.CHECKPOINT_SELECTION_METRIC}",
                "threshold": "validation F1-optimal on the PR curve, log-odds",
                "matched_recall_target": cfg.MATCHED_RECALL_TARGET,
                "bootstrap_iterations": cfg.BOOTSTRAP_ITERATIONS,
                "target_f1": cfg.TARGET_F1, "target_fpr_reduction_percent": TARGET_FPR_REDUCTION,
            },
            "consistency_checks_all_pass": bool(checks["pass"].all()),
            "outputs": sorted(os.listdir(summary)),
        }, f, indent=2, default=str)
    print(f"Summary written to {summary}; consistency checks all pass: {bool(checks['pass'].all())}")


def _git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", help=argparse.SUPPRESS)
    parser.add_argument("--iterations", type=int, default=cfg.BOOTSTRAP_ITERATIONS)
    parser.add_argument("--parallel", type=int, default=3)
    args = parser.parse_args()

    if args.worker:
        return run_worker(args.run_dir, args.iterations)

    run_id = datetime.now(timezone.utc).strftime("noniid_%Y%m%dT%H%M%SZ")
    run_dir = os.path.join(OUT_ROOT, run_id)
    os.makedirs(run_dir)
    print(f"Run {run_id} -> {run_dir}", flush=True)

    jobs = [(s, m) for s in cfg.MULTI_SEEDS for m in cfg.SCENARIO_MODES]
    started = []
    for seed, mode in jobs:
        # At most --parallel workers at once; wait for the oldest still running.
        while sum(p.poll() is None for p, _ in started) >= args.parallel:
            next(p for p, _ in started if p.poll() is None).wait()
        env = {k: v for k, v in os.environ.items()
               if k not in ("EXP_SEED", "FL_SCENARIO", "FL_RUN_TAG", "CLASS_WEIGHT_MODE", "MODEL_FAMILY",
                            "EXPERIMENT_OUTPUT_ROOT", "FL_NUM_ROUNDS")}
        env.update({"EXP_SEED": str(seed), "FL_SCENARIO": mode, "RUN_ID": run_id, "PYTHONIOENCODING": "utf-8"})
        log = open(os.path.join(run_dir, f"worker_seed{seed}_{SHORT[mode]}.log"), "w", encoding="utf-8")
        started.append((subprocess.Popen(
            [sys.executable, "-m", "src.experiments.noniid_local_comparison", "--worker",
             "--run-dir", run_dir, "--iterations", str(args.iterations)],
            env=env, stdout=log, stderr=subprocess.STDOUT), log))

    for process, log in started:
        process.wait()
        log.close()

    failed = []
    for seed, mode in jobs:
        if not os.path.exists(os.path.join(run_dir, f"seed_{seed}", SHORT[mode], "consistency_checks.csv")):
            failed.append(f"seed {seed} {SHORT[mode]}")
    if failed:
        raise SystemExit(f"Workers failed: {failed} - see {run_dir}/worker_*.log")
    summarise(run_dir, run_id)


if __name__ == "__main__":
    main()
