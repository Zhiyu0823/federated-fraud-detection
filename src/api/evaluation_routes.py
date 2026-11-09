"""
Read-only endpoints for the evaluation pages (Overview, Model Comparison).

Evaluation framing: the four non-IID scenarios are the primary evaluation
setting; IID is the controlled baseline. Every number is read from result
files and derived here - nothing is hard-coded:

  /evaluation/noniid         results/noniid_local_comparison/<latest run>/summary/
                             (Local vs Federated vs Centralized, every scenario
                             and seed, bank-level and pooled, bootstrap CIs)
  /evaluation/iid-paradigms  batch-2 IID multi-seed results (three paradigms)
  /evaluation/mlp            MLP extension results (IID, post-hoc extension)
  /evaluation/anomaly        federated autoencoder vs Local / Central AE vs central
                             Isolation Forest (post-hoc design change)
  /evaluation/privacy        communication log + security test evidence
  /evaluation/anomaly-local  per-bank Isolation Forest vs the central
                             Isolation Forest (deployment decision)
  /evaluation/metadata       evaluation protocol, run ids and the research
                             objective evaluation (Audit Logs page only)

FPR reductions are recomputed per seed from raw FP/TN counts, then
summarised as mean ± SD (sample SD) over the seeds.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from fastapi import APIRouter
from fastapi.responses import JSONResponse

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    BANK_NAMES,
    BOOTSTRAP_ITERATIONS,
    COMMUNICATION_LOG_PATH,
    MATCHED_RECALL_TARGET,
    MULTI_SEEDS,
    NON_IID_FEATURE_SKEW_COLUMN,
    NON_IID_LABEL_FRAUD_RATES,
    NON_IID_SIZE_RATIOS,
    OBJECTIVE_VALIDATION_PATH,
    RESULTS_DIR,
    TARGET_F1,
    TARGET_FPR_REDUCTION_PERCENT,
)

router = APIRouter(prefix="/evaluation")

NONIID_ROOT = os.path.join(RESULTS_DIR, "noniid_local_comparison")
MULTISEED_ROOT = os.path.join(RESULTS_DIR, "scenarios_multiseed")
SECURITY_TESTS_PATH = os.path.join(RESULTS_DIR, "security_test_results.json")
SECURE_AGGREGATION_TEST_PATH = os.path.join(RESULTS_DIR, "secure_aggregation_test.json")


SECURE_AGGREGATION_MODULE = os.path.join("src", "utils", "secure_aggregation.py")

# How secure_aggregation_enabled_official_run is determined. The official
# run manifests (results/run_manifest.json, run_20261017T085942Z; and the
# reproducibility rerun run_20261024T063407Z that wrote the communication
# log) have NO secure-aggregation field, so none is invented here. Instead:
#   runtime check  - the communication log of the official training: when
#                    SECURE_AGGREGATION is on, the server records every model
#                    update with payload_check "PASS (masked)"
#                    (src/federated/flwr_server.py); no masked update => off.
#   corroboration  - checked once by the provenance audit, not at runtime:
#                    the manifests record the code commits used (cf5c3da,
#                    bdbd8b1), whose flwr_server.py has no secure-aggregation
#                    code path. Limitation: both manifests also record
#                    uncommitted changes in the working tree at run time.
SECURE_AGGREGATION_OFFICIAL_BASIS = (
    "Derived from the official communication log: no model update carries the server's masked-update "
    "marker. The official run manifest has no secure-aggregation field; the server code recorded in "
    "the manifest has no secure-aggregation path."
)


def official_run_used_secure_aggregation():
    """True only if the official communication log records masked model updates."""
    if not os.path.exists(COMMUNICATION_LOG_PATH):
        return False
    log = pd.read_csv(COMMUNICATION_LOG_PATH)
    updates = log[log["event_type"] == "MODEL_UPDATE_SENT"]
    return bool(updates.get("payload_check", pd.Series(dtype=str)).astype(str).str.contains("masked").any())


def secure_aggregation_state():
    """
    Availability, test evidence and official-run usage of secure aggregation,
    each from its own source (module on disk, test evidence file, official
    communication log). The UI only displays these fields.
    """
    evidence = None
    if os.path.exists(SECURE_AGGREGATION_TEST_PATH):
        with open(SECURE_AGGREGATION_TEST_PATH) as f:
            evidence = json.load(f)
    available = os.path.exists(SECURE_AGGREGATION_MODULE)
    tested = bool(evidence and evidence.get("passed"))
    enabled_official = official_run_used_secure_aggregation()
    if enabled_official:
        label, detail = "Enabled in official run", "Masked updates recorded in the official training log"
    elif available and tested:
        label, detail = "Available (opt-in)", "Implemented and tested · Not enabled for official SGD training"
    elif available:
        label, detail = "Available (opt-in)", "Implemented · test evidence missing or failed · Not enabled for official SGD training"
    else:
        label, detail = "Not implemented", None
    return {
        "label": label,
        "detail": detail,
        "available": available,
        "tested": tested,
        "enabled_official_run": enabled_official,
        "basis": SECURE_AGGREGATION_OFFICIAL_BASIS,
        "evidence": evidence,
    }


def secure_aggregation_status():
    """(status label, evidence or None), kept for the existing callers."""
    state = secure_aggregation_state()
    return state["label"], state["evidence"]
PARTITION_MANIFEST = os.path.join("data", "dataset1", "scenarios_multiseed", "seed_{seed}", "{mode}", "manifest.json")

SCENARIOS = [
    ("iid", "iid", "IID", "baseline"),
    ("quantity", "non_iid_quantity", "Quantity skew", "primary"),
    ("label", "non_iid_label", "Label skew", "primary"),
    ("feature", "non_iid_feature", "Feature skew", "primary"),
    ("combined", "non_iid_combined", "Combined skew", "primary"),
]
POINTS = {"official": "official", "matched": "matched recall"}

# Rule constants for the bank-level verdicts (not metrics): a mean F1 change
# of at least this size counts as a gain; at most -NO_GAIN as a loss.
GAIN_F1 = 0.02
NO_GAIN_F1 = -0.005
# Two seeds out of three is the bar for "consistent" bootstrap evidence.
CONSISTENT_SEEDS = 2


def _file_sha256(path):
    import hashlib

    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _unavailable(message):
    return JSONResponse(status_code=503, content={"success": False, "error": message})


def _clean(value):
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def _ms(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not values:
        return {"mean": None, "sd": None, "n": 0}
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return {"mean": float(np.mean(values)), "sd": sd, "n": len(values)}


def _fpr(fp, tn):
    fp, tn = float(fp), float(tn)
    return fp / (fp + tn) if fp + tn > 0 else np.nan


def _reduction(local_row, fed_row):
    local, fed = _fpr(local_row["FP"], local_row["TN"]), _fpr(fed_row["FP"], fed_row["TN"])
    return (local - fed) / local * 100 if local and np.isfinite(local) and local > 0 else np.nan


def latest_noniid_run():
    if not os.path.isdir(NONIID_ROOT):
        return None
    runs = sorted(d for d in os.listdir(NONIID_ROOT) if os.path.isdir(os.path.join(NONIID_ROOT, d, "summary")))
    return runs[-1] if runs else None


# ------------------------------------------------------------
# Partition descriptions (from config and the training manifests)
# ------------------------------------------------------------

def _scenario_description(key):
    sizes = "/".join(f"{r * 100:.0f}" for r in NON_IID_SIZE_RATIOS)
    rates = "/".join(f"{r * 100:.2f}".rstrip("0").rstrip(".") for r in NON_IID_LABEL_FRAUD_RATES)
    column = NON_IID_FEATURE_SKEW_COLUMN
    return {
        "iid": ("Random equal thirds", "Banks have approximately similar data sizes, fraud prevalence and feature distributions."),
        "quantity": (f"{sizes}% data split", "Banks differ in training-data volume while fraud prevalence remains similar."),
        "label": (f"Fraud rate {rates}%", "Banks differ primarily in fraud prevalence."),
        "feature": (f"Split by {column}", f"Banks differ primarily in transaction-{column.lower()} distribution."),
        "combined": ("All three skews", "Banks experience multiple distribution shifts simultaneously."),
    }[key]


# Operational labels for the checks recorded in the partition manifests.
PARTITION_CHECK_LABELS = {
    "size shares match": "Size distribution verified",
    "fraud rates match": "Fraud prevalence follows the configured rates",
    "Amount median increases": "Transaction amounts increase from Bank A to Bank C",
    "fraud rates stay close": "Fraud prevalence remains similar across institutions",
}
# Spread (percentage points) within which IID shares and fraud rates count as
# equal / similar; the fraud-rate value is the quantity-skew manifest check's.
IID_SHARE_SPREAD_PP = 1.0
IID_FRAUD_SPREAD_PP = 0.05


def _partition_checks(key, manifest):
    """The manifest's recorded checks with operational labels; IID records none, so its two are computed here."""
    checks = []
    for c in manifest.get("verification", []):
        label = next((v for k, v in PARTITION_CHECK_LABELS.items() if c["check"].startswith(k)), c["check"])
        checks.append({"label": label, "pass": bool(c["pass"])})
    if key == "iid" and not checks:
        banks = manifest["per_bank"].values()
        shares = [v["share_of_used_rows_percent"] for v in banks]
        rates = [v["fraud_rate_percent"] for v in banks]
        checks = [{"label": "Approximately equal institution sizes", "pass": max(shares) - min(shares) <= IID_SHARE_SPREAD_PP},
                  {"label": "Similar fraud prevalence", "pass": max(rates) - min(rates) <= IID_FRAUD_SPREAD_PP}]
    return checks


def _bank_profiles(mode):
    """One-line description of each bank from the seed's training manifest."""
    path = PARTITION_MANIFEST.format(seed=MULTI_SEEDS[0], mode=mode)
    if not os.path.exists(path):
        return {bank: None for bank in BANK_NAMES}
    with open(path) as f:
        per_bank = json.load(f)["per_bank"]
    total = sum(v["records"] for v in per_bank.values())
    overall_rate = sum(v["fraud_records"] for v in per_bank.values()) / total * 100
    medians = [v["amount"]["median"] for v in per_bank.values()]
    typical_median = float(np.median(medians))
    shares = [v["records"] / total * 100 for v in per_bank.values()]
    # "medium data share" only means something when another bank is small or large.
    size_skew = any(s < 25 or s > 40 for s in shares)
    profiles = {}
    for bank, v in per_bank.items():
        share = v["records"] / total * 100
        words = []
        if share < 25:
            words.append("small data share")
        elif share > 40:
            words.append("large data share")
        elif size_skew:
            words.append("medium data share")
        median = v["amount"]["median"]
        if median < typical_median / 3:
            words.append("low-value")
        elif median > typical_median * 3:
            words.append("high-value")
        if v["fraud_rate_percent"] < overall_rate * 0.6:
            words.append("few frauds")
        elif v["fraud_rate_percent"] > overall_rate * 1.3:
            words.append("many frauds")
        profiles[bank] = {
            "description": ", ".join(words),
            "share_percent": share, "fraud_rate_percent": v["fraud_rate_percent"],
            "training_frauds": v["fraud_records"], "amount_median": median,
        }
    return profiles


# ------------------------------------------------------------
# /evaluation/noniid
# ------------------------------------------------------------

def _boot_counts(boot, metric, point, level, bank=None):
    sub = boot[(boot["metric"] == metric) & (boot["operating point"] == point) & (boot["level"] == level)]
    if bank is not None:
        sub = sub[sub["bank"] == bank]
    return {
        "favours_federated": int((sub["CI 2.5%"] > 0).sum()) if "F1" in metric or "PR-AUC" in metric else int((sub["CI 97.5%"] < 0).sum()),
        "favours_local": int((sub["CI 97.5%"] < 0).sum()) if "F1" in metric or "PR-AUC" in metric else int((sub["CI 2.5%"] > 0).sum()),
        "includes_zero": int(((sub["CI 2.5%"] <= 0) & (sub["CI 97.5%"] >= 0)).sum()),
        "seeds": int(len(sub)),
    }


def _pooled_point(pooled, boot, point):
    rows = pooled[pooled["operating point"] == point]
    fed = rows[rows["model"] == "Federated"].set_index("seed").sort_index()
    loc = rows[rows["model"].str.startswith("Local")].set_index("seed").sort_index()
    cen = rows[rows["model"] == "Centralized"].set_index("seed").sort_index()
    seeds = list(fed.index)
    reductions = [_reduction(loc.loc[s], fed.loc[s]) for s in seeds]
    delta_f1 = [fed.loc[s, "F1-score"] - loc.loc[s, "F1-score"] for s in seeds]

    def model(frame, with_auc):
        out = {
            "f1": _ms(frame["F1-score"]), "recall": _ms(frame["Recall"]), "precision": _ms(frame["Precision"]),
            "fpr": _ms([_fpr(r["FP"], r["TN"]) for _, r in frame.iterrows()]), "fp": _ms(frame["FP"]),
        }
        if with_auc:
            out.update({"pr_auc": _ms(frame["PR-AUC"]), "roc_auc": _ms(frame["ROC-AUC"])})
        return out

    return {
        "federated": model(fed, True), "local": model(loc, False), "centralized": model(cen, True),
        "fpr_reduction": {**_ms(reductions), "per_seed": [{"seed": int(s), "value": r} for s, r in zip(seeds, reductions)]},
        "seeds_meeting_target": int(sum(r >= TARGET_FPR_REDUCTION_PERCENT for r in reductions if np.isfinite(r))),
        "delta_f1": _ms(delta_f1),
        "ci_fpr": _boot_counts(boot, "Delta FPR (Federated - Local)", point, "pooled"),
        "ci_f1": _boot_counts(boot, "Delta F1-score (Federated - Local)", point, "pooled"),
    }


def _bank_point(bank_rows, boot, bank, point):
    rows = bank_rows[(bank_rows["bank"] == bank) & (bank_rows["operating point"] == point)]
    fed = rows[rows["model"] == "Federated"].set_index("seed").sort_index()
    loc = rows[rows["model"] == "Local"].set_index("seed").sort_index()
    seeds = list(fed.index)
    reductions = [_reduction(loc.loc[s], fed.loc[s]) for s in seeds]
    ci_f1 = _boot_counts(boot, "Delta F1-score (Federated - Local)", point, "bank", bank)
    ci_fpr = _boot_counts(boot, "Delta FPR (Federated - Local)", point, "bank", bank)
    delta_f1 = _ms(fed["F1-score"] - loc["F1-score"])
    local_fp, fed_fp = _ms(loc["FP"]), _ms(fed["FP"])

    gain = delta_f1["mean"] is not None and delta_f1["mean"] >= GAIN_F1
    more_alarms = ci_fpr["favours_local"] >= 1 or (fed_fp["mean"] or 0) > (local_fp["mean"] or 0) + 0.5
    if ci_f1["favours_federated"] >= CONSISTENT_SEEDS and not more_alarms:
        verdict = "Significant gain"
    elif gain and more_alarms:
        verdict = "Gain, more alarms"
    elif gain:
        verdict = "Gain"
    elif delta_f1["mean"] is not None and delta_f1["mean"] <= NO_GAIN_F1:
        verdict = "No material gain"
    else:
        verdict = "Not significant"

    return {
        "test_frauds": _ms(loc["TP"] + loc["FN"]),
        "local_f1": _ms(loc["F1-score"]), "federated_f1": _ms(fed["F1-score"]), "delta_f1": delta_f1,
        "local_fp": local_fp, "federated_fp": fed_fp,
        "fpr_reduction": {**_ms(reductions), "per_seed": [{"seed": int(s), "value": r} for s, r in zip(seeds, reductions)]},
        "ci_f1": ci_f1, "ci_fpr": ci_fpr, "verdict": verdict,
    }


def _matched_badge(official, matched):
    """
    Reading of the matched-recall result. Returns (label, reason).
      Higher FPR persists        Federated has more false alarms even at equal
                                 recall: every run negative with a mean at or
                                 below -target, or the bootstrap favours Local
                                 in most runs.
      Detection–alert trade-off  a significant FPR cost at the validation-
                                 selected threshold that disappears at equal
                                 recall: the extra alerts come with extra
                                 detection.
      No consistent difference   otherwise.
    """
    per_seed = [p["value"] for p in matched["fpr_reduction"]["per_seed"] if p["value"] is not None and np.isfinite(p["value"])]
    mean = matched["fpr_reduction"]["mean"]
    boot = matched["ci_fpr"]
    persists = ("FPR remains higher even at matched recall, indicating that the additional false positives "
                "are not explained only by higher recall.")
    if boot["favours_local"] >= CONSISTENT_SEEDS:
        return "Higher FPR persists", persists
    if per_seed and all(v < 0 for v in per_seed) and mean <= -TARGET_FPR_REDUCTION_PERCENT:
        return "Higher FPR persists", persists
    if official["ci_fpr"]["favours_local"] >= 1 and boot["favours_local"] == 0:
        return "Detection–alert trade-off", ("FPR is higher at the validation-selected threshold, while the difference "
                                             "is near zero at matched recall. The additional alerts are accompanied by "
                                             "higher fraud detection.")
    return "No consistent difference", ""


@router.get("/noniid")
def noniid():
    run = latest_noniid_run()
    if run is None:
        return _unavailable("Non-IID comparison results not found (results/noniid_local_comparison/).")
    summary = os.path.join(NONIID_ROOT, run, "summary")
    try:
        pooled = pd.read_csv(os.path.join(summary, "pooled_results.csv"))
        bank_rows = pd.read_csv(os.path.join(summary, "bank_level_results.csv"))
        boot = pd.read_csv(os.path.join(summary, "bootstrap_results.csv"))
        checks = pd.read_csv(os.path.join(summary, "consistency_checks.csv"))
    except FileNotFoundError as error:
        return _unavailable(f"Non-IID summary file missing: {os.path.basename(error.filename)}")

    scenarios = []
    for key, mode, label, role in SCENARIOS:
        p = pooled[pooled["scenario"] == key]
        b = bank_rows[bank_rows["scenario"] == key]
        bt = boot[boot["scenario"] == key]
        if p.empty:
            continue
        official = _pooled_point(p, bt, "official")
        matched = _pooled_point(p, bt, "matched recall")
        profiles = _bank_profiles(mode)
        banks = []
        for bank in BANK_NAMES:
            banks.append({
                "bank": bank, "profile": profiles.get(bank),
                "official": _bank_point(b, bt, bank, "official"),
                "matched": _bank_point(b, bt, bank, "matched recall"),
            })
        split, description = _scenario_description(key)
        badge, badge_reason = _matched_badge(official, matched)
        scenarios.append({
            "key": key, "mode": mode, "label": label, "role": role,
            "split": split, "description": description,
            "official": official, "matched": matched,
            "matched_badge": badge,
            "matched_badge_reason": badge_reason,
            "meets_fpr_target": bool(
                official["fpr_reduction"]["mean"] is not None
                and official["fpr_reduction"]["mean"] >= TARGET_FPR_REDUCTION_PERCENT
                and official["seeds_meeting_target"] == official["fpr_reduction"]["n"]
            ),
            "f1_target_all_seeds": bool((p[(p["operating point"] == "official") & (p["model"] == "Federated")]["F1-score"] >= TARGET_F1).all()),
            "banks": banks,
        })

    return _clean({
        "success": True,
        "run_id": run,
        "seeds": sorted(int(s) for s in pooled["seed"].unique()),
        "targets": {"f1": TARGET_F1, "fpr_reduction_percent": TARGET_FPR_REDUCTION_PERCENT,
                    "matched_recall": MATCHED_RECALL_TARGET},
        "consistency_checks": {"passed": int(checks["pass"].sum()), "total": int(len(checks))},
        "scenarios": scenarios,
    })


# ------------------------------------------------------------
# /evaluation/metadata (Audit Logs page, for reference only)
# ------------------------------------------------------------

def _objective_2(scenarios):
    f1_ok = all(s["f1_target_all_seeds"] for s in scenarios)
    reached = sum(s["meets_fpr_target"] for s in scenarios)
    fed_means = [s["official"]["federated"]["f1"]["mean"] for s in scenarios]
    return {
        "f1_benchmark": {"value": TARGET_F1, "status": "Met" if f1_ok else "Not met",
                         "federated_f1_min": min(fed_means), "federated_f1_max": max(fed_means)},
        "fpr_reference": {"value": TARGET_FPR_REDUCTION_PERCENT,
                          "status": "Met" if reached == len(scenarios) else "Not met",
                          "scenarios_reached": reached, "scenarios_total": len(scenarios),
                          "rule": "mean over seeds and every seed at or above the reference, pooled Local denominator"},
        "overall": "Achieved" if f1_ok and reached == len(scenarios) else "Partially achieved" if f1_ok or reached else "Not achieved",
    }


def _objective_3():
    if not os.path.exists(OBJECTIVE_VALIDATION_PATH):
        return {"status": "Not available", "details": "Payload check results not found.", "run_id": None}
    row = pd.read_csv(OBJECTIVE_VALIDATION_PATH).iloc[0]
    return {
        "status": "Verified by payload checks" if bool(row["Objective 3 Data Locality Pass"]) else "Not verified",
        "details": row["Objective 3 Details"],
        "scope": "Payload checks validate the format of what is sent; they do not prove that model parameters reveal nothing about the training data.",
        "run_id": row["Run ID"],
    }


def _official_run_id():
    path = os.path.join(RESULTS_DIR, "run_manifest.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f).get("run_id")


@router.get("/metadata")
def experiment_metadata():
    results = noniid()
    if isinstance(results, JSONResponse):
        return results
    objective_3 = _objective_3()
    from src.api.phase1_routes import _deployment_pointer

    run_ids = [
        ("Official training run", _official_run_id()),
        ("Non-IID comparison", results["run_id"]),
        ("Payload check run", objective_3["run_id"]),
        ("Anomaly detector evaluation", (_deployment_pointer() or {}).get("run_id")),
    ]
    return _clean({
        "success": True,
        "protocol": {
            "name": ("Controlled comparison protocol: models use consistent data partitions, preprocessing and "
                     "evaluation procedures within each comparison"),
            "seeds": results["seeds"],
            "threshold_selection": "Chosen on the validation set; the test set is scored once",
            "confidence_intervals": f"Paired bootstrap 95% CIs ({BOOTSTRAP_ITERATIONS:,} resamples)",
            "run_ids": [{"label": label, "run_id": run_id} for label, run_id in run_ids if run_id],
        },
        "objective_evaluation": {
            "objective_2": _objective_2(results["scenarios"]),
            "objective_3": objective_3,
        },
        "note": "For reference only. The formal evaluation is in the dissertation.",
    })


# ------------------------------------------------------------
# /evaluation/iid-paradigms and /evaluation/mlp (batch 2 + extension)
# ------------------------------------------------------------

def _paradigms(family_suffix, label):
    path = os.path.join(MULTISEED_ROOT, f"baseline_comparison_by_seed{family_suffix}.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    out = {}
    for point_key, point in POINTS.items():
        rows = df[df["operating point"] == point]
        fed = rows[rows["model"] == f"Federated {label}"].set_index("seed").sort_index()
        cen = rows[rows["model"] == f"Centralized {label}"].set_index("seed").sort_index()
        loc = rows[rows["model"] == f"Local {label} (pooled)"].set_index("seed").sort_index()
        out[point_key] = {
            name: {"f1": _ms(frame["F1-score"]), "fp": _ms(frame["FP"]), "recall": _ms(frame["Recall"]),
                   "pr_auc": _ms(frame["PR-AUC"]), "roc_auc": _ms(frame["ROC-AUC"])}
            for name, frame in (("federated", fed), ("centralized", cen), ("local_pooled", loc))
        }
        # Batch-2 definition: each local model on the full common test, summed (FP is per three test sets).
        out[point_key]["local_pooled"]["fp_per_test_set"] = _ms(loc["FP"] / len(BANK_NAMES))
        # Computed from raw FP/TN counts by multiseed_report.py (this file has no TN column).
        out[point_key]["fpr_reduction_vs_local"] = _ms(loc["FPR reduction of Federated vs this (%)"])
    seeds = sorted(int(s) for s in df["seed"].unique())

    significance = {}
    folder = "iid" + family_suffix
    for seed in seeds:
        boot_path = os.path.join(MULTISEED_ROOT, f"seed_{seed}", folder, "bootstrap_differences.csv")
        if not os.path.exists(boot_path):
            continue
        boot = pd.read_csv(boot_path)
        for _, r in boot[boot["Operating point"] == "official"].iterrows():
            key = f"{r['Comparison']} | {r['Metric']}"
            entry = significance.setdefault(key, {"seeds": 0, "excludes_zero": 0, "observed": [],
                                                  "higher_seeds": [], "lower_seeds": []})
            entry["seeds"] += 1
            entry["excludes_zero"] += int(str(r["CI excludes 0"]) == "True")
            entry["observed"].append(float(r["Observed difference"]))
            # Direction of a significant difference (first model minus second).
            if r["CI 2.5%"] > 0:
                entry["higher_seeds"].append(seed)
            elif r["CI 97.5%"] < 0:
                entry["lower_seeds"].append(seed)
    for entry in significance.values():
        entry["observed"] = _ms(entry["observed"])
    return {"seeds": seeds, "results": out, "bootstrap": significance}


@router.get("/iid-paradigms")
def iid_paradigms():
    data = _paradigms("", "SGD")
    if data is None:
        return _unavailable("IID multi-seed results not found (results/scenarios_multiseed/).")
    return _clean({"success": True, **data})


@router.get("/mlp")
def mlp_extension():
    data = _paradigms("_mlp", "MLP")
    if data is None:
        return _unavailable("MLP extension results not found.")
    return _clean({
        "success": True, **data,
        "status": "Post-hoc extension",
        "note": "Added after the SGD evaluation; reported separately and not used to re-assess the original SGD result.",
    })


# ------------------------------------------------------------
# /evaluation/partitions (Institutions page)
# ------------------------------------------------------------

RANK_WORDS = ["Lower", "Middle", "Higher"]


def _ranked(values, words):
    """Map each bank to a word by the rank of its value (ties share the lower word)."""
    order = sorted(set(values))
    if len(order) == 1:
        return [None] * len(values)
    return [words[min(int(round(order.index(v) / (len(order) - 1) * 2)), 2)] for v in values]


def _characteristics(key, per_bank):
    banks = list(per_bank)
    shares = [per_bank[b]["share_of_used_rows_percent"] for b in banks]
    rates = [per_bank[b]["fraud_rate_percent"] for b in banks]
    medians = [per_bank[b]["amount"]["median"] for b in banks]
    lines = {b: [] for b in banks}
    if key in ("quantity", "combined"):
        for b, w in zip(banks, _ranked(shares, ["Smallest", "Middle", "Largest"])):
            lines[b].append(f"{w} share of training data")
    if key in ("label", "combined"):
        for b, w in zip(banks, _ranked(rates, ["Lowest", "Middle", "Highest"])):
            lines[b].append(f"{w} fraud prevalence")
    if key in ("feature", "combined"):
        for b, w in zip(banks, _ranked(medians, RANK_WORDS)):
            lines[b].append(f"{w} transaction-value distribution")
    if key == "iid":
        for b in banks:
            lines[b].append("Representative random sample")
    return lines


@router.get("/partitions")
def partitions():
    """Bank partitions of every scenario and seed, from the existing partition manifests."""
    scenarios = []
    for key, mode, label, role in SCENARIOS:
        by_seed = {}
        for seed in MULTI_SEEDS:
            path = PARTITION_MANIFEST.format(seed=seed, mode=mode)
            if not os.path.exists(path):
                continue
            with open(path) as f:
                manifest = json.load(f)
            per_bank = manifest["per_bank"]
            traits = _characteristics(key, per_bank)
            by_seed[str(seed)] = {
                "banks": {
                    bank: {
                        "records": v["records"], "fraud_records": v["fraud_records"],
                        "legitimate_records": v["legitimate_records"], "fraud_rate_percent": v["fraud_rate_percent"],
                        "share_percent": v["share_of_used_rows_percent"], "amount": v["amount"],
                        "characteristics": traits[bank],
                    }
                    for bank, v in per_bank.items()
                },
                "total_records": manifest["total_rows_used"],
                "verification": _partition_checks(key, manifest),
            }
        if not by_seed:
            continue
        # Counts are fixed by design in several scenarios, so the Amount
        # statistics are included: they differ whenever the rows differ.
        signatures = {
            json.dumps({b: (v["records"], v["fraud_records"], v["amount"]) for b, v in s["banks"].items()}, sort_keys=True)
            for s in by_seed.values()
        }
        split, description = _scenario_description(key)
        scenarios.append({
            "key": key, "label": label, "role": role, "split": split, "description": description,
            "identical_across_seeds": len(signatures) == 1, "seeds": by_seed,
        })
    if not scenarios:
        return _unavailable("Partition manifests not found (data/dataset1/scenarios_multiseed/).")
    return _clean({"success": True, "seeds": MULTI_SEEDS, "scenarios": scenarios})


# ------------------------------------------------------------
# /evaluation/training-curves and /evaluation/active-model
# ------------------------------------------------------------

@router.get("/training-curves")
def training_curves():
    """Per-round validation curve of every scenario's federated run, mean ± SD over seeds."""
    scenarios = []
    for key, mode, label, role in SCENARIOS:
        frames = []
        for seed in MULTI_SEEDS:
            path = os.path.join(MULTISEED_ROOT, f"seed_{seed}", mode, "federated_results.csv")
            if os.path.exists(path):
                frames.append(pd.read_csv(path).assign(seed=seed))
        if not frames:
            continue
        df = pd.concat(frames, ignore_index=True)
        rounds = []
        for number, sub in df.groupby("Round"):
            rounds.append({"round": int(number), "pr_auc": _ms(sub["PR-AUC"]), "loss": _ms(sub["Loss"])})
        selected = df[df["Selected"].astype(str) == "True"][["seed", "Round"]]
        scenarios.append({
            "key": key, "label": label, "role": role, "rounds": rounds,
            "selected_rounds": [{"seed": int(r.seed), "round": int(r.Round)} for r in selected.itertuples()],
        })
    if not scenarios:
        return _unavailable("No per-round validation curves found (results/scenarios_multiseed/).")
    return _clean({"success": True, "seeds": MULTI_SEEDS, "metric": "validation PR-AUC", "scenarios": scenarios})


@router.get("/active-model")
def active_model():
    """The registry's selected model: which partition it was trained on and its threshold."""
    from config.config import VERSION_INDEX_PATH

    if not os.path.exists(VERSION_INDEX_PATH):
        return _unavailable("Model registry not found.")
    with open(VERSION_INDEX_PATH) as f:
        index = json.load(f)
    selected = index.get("selected_best_version")
    record = next((v for v in index["versions"] if v["version"] == selected), None)
    if record is None:
        return _unavailable("No model selected in the registry.")

    # The label is only trustworthy if the file the prediction API loads is
    # byte-identical to the registry's selected version.
    deployed_path = os.path.join("models", "federated_global_sgd.pkl")
    registry_path = record["model_path"].replace("\\", os.sep)
    deployed_matches = (
        os.path.exists(deployed_path) and os.path.exists(registry_path)
        and _file_sha256(deployed_path) == _file_sha256(registry_path)
    )
    return _clean({
        "success": True,
        "deployed_model_matches_registry": deployed_matches,
        "version": f"Federated {record['algorithm'].replace('Classifier', '')} {record['version']}",
        "trained_on": f"{record['partition_mode'].upper()} partition (controlled baseline), seed {record['random_state']}",
        "training_condition": ("IID baseline" if record["partition_mode"] == "iid"
                               else f"{record['partition_mode'].capitalize()} skew"),
        "evaluation_protocol": record.get("evaluation_protocol"),
        "selected_round": record.get("selected_round"),
        "threshold": record["threshold"],
        "threshold_scale": record.get("threshold_scale", "probability"),
        "threshold_probability": record.get("threshold_probability", record["threshold"]),
        "f1_score": record["f1_score"],
        "false_positive_rate": record["false_positive_rate"],
        "reproducibility_checks": [r.get("within_tolerance") for r in record.get("rerun_history", [])[1:]],
    })


# ------------------------------------------------------------
# /evaluation/dp (differential-privacy extension experiment)
# ------------------------------------------------------------

DP_ROOT = os.path.join(RESULTS_DIR, "dp")


@router.get("/dp")
def differential_privacy():
    """Latest privacy-utility run (scripts/run_dp.py): F1 and FPR per epsilon, mean ± SD over seeds."""
    runs = sorted(d for d in os.listdir(DP_ROOT) if os.path.exists(os.path.join(DP_ROOT, d, "dp_summary.csv"))) \
        if os.path.isdir(DP_ROOT) else []
    if not runs:
        return _unavailable("Differential-privacy results not found (python -m scripts.run_dp).")
    folder = os.path.join(DP_ROOT, runs[-1])
    summary = pd.read_csv(os.path.join(folder, "dp_summary.csv"))
    with open(os.path.join(folder, "manifest.json")) as f:
        manifest = json.load(f)

    def ms_of(row, metric):
        return {"mean": row[f"{metric} mean"], "sd": row[f"{metric} sd"]}

    points = []
    for _, row in summary.iterrows():
        points.append({
            "epsilon": None if row["epsilon"] == "no DP" else float(row["epsilon"]),
            "noise_multiplier": None if pd.isna(row["noise multiplier z"]) else float(row["noise multiplier z"]),
            "f1": ms_of(row, "F1-score"), "recall": ms_of(row, "Recall"), "fpr": ms_of(row, "False Positive Rate"),
            "fp": ms_of(row, "FP"), "pr_auc": ms_of(row, "PR-AUC"),
            "rejected_updates": None if pd.isna(row.get("Rejected updates (total)", np.nan)) else int(row["Rejected updates (total)"]),
        })
    return _clean({
        "success": True, "run_id": runs[-1], "status": "Extension experiment",
        "scenario": manifest["scenario"], "seeds": manifest["seeds"], "delta": manifest["delta"],
        "clip_norm": manifest["clip_norm"], "rounds": manifest["rounds"],
        "privacy_unit": manifest["privacy_unit"], "points": points,
        "note": "Not used by the deployed model; record-level (per-transaction) DP would need DP-SGD and is future work.",
    })


# ------------------------------------------------------------
# /evaluation/anomaly (federated autoencoder, post-hoc design change)
# ------------------------------------------------------------

ANOMALY_AE_ROOT = os.path.join(RESULTS_DIR, "anomaly_ae")
ANOMALY_DETECTORS = ["Federated AE", "Local AE", "Central AE", "Central IF"]


def _autoencoder_deployment_note(run_id, boot):
    """
    Whether this autoencoder run was deployed and which detector is deployed now,
    both from models/anomaly/deployed_detector.json (the run's own record, or its
    history entry once a later run replaced it); None when the pointer does not
    mention the run. The reason is counted from the run's bootstrap.
    """
    from src.api.phase1_routes import _deployment_pointer

    pointer = _deployment_pointer() or {}
    earlier = pointer.get("previous_evaluation") or {}
    if pointer.get("run_id") == run_id:
        deployed = bool((pointer.get("decision") or {}).get("deploy_federated_ae"))
    elif earlier.get("run_id") == run_id:
        deployed = bool(earlier.get("deployed"))
    else:
        deployed = None
    rule = boot[(boot["comparison"] == "Federated AE - Central IF") & (boot["metric"] == "PR-AUC")
                & (boot["scenario"] != "iid")]
    return {"autoencoder_deployed": deployed,
            "pr_auc_significantly_lower": int((rule["CI 97.5%"] < 0).sum()), "non_iid_runs": int(len(rule)),
            "deployed_kind": pointer.get("active"), "deployed_detector": pointer.get("detector")}


@router.get("/anomaly")
def anomaly_detection():
    """
    Federated AE vs Local AE vs Central AE vs the central Isolation Forest
    (src/experiments/anomaly_ae_experiment.py, plan results/anomaly_ae/PLAN.md),
    pooled over the bank test slices, mean ± SD over seeds, the pre-registered
    deployment decision and the active detector.
    """
    from src.api.phase1_routes import _detector_summary, active_anomaly_detector

    latest = os.path.join(ANOMALY_AE_ROOT, "latest.json")
    if not os.path.exists(latest):
        return _unavailable("Federated autoencoder results not found (python -m scripts.run_anomaly_ae).")
    with open(latest) as f:
        run_dir = json.load(f)["run_dir"]
    summary = os.path.join(run_dir, "summary")
    with open(os.path.join(run_dir, "run_manifest.json")) as f:
        manifest = json.load(f)
    results = pd.read_csv(os.path.join(summary, "detector_results.csv"))
    tiers = pd.read_csv(os.path.join(summary, "review_priority.csv"))
    boot = pd.read_csv(os.path.join(summary, "bootstrap_pooled.csv"))
    merged = results.merge(tiers, on=["seed", "scenario", "detector", "bank"])

    scenarios = []
    for key, _, label, role in SCENARIOS:
        pooled = merged[(merged["scenario"] == key) & (merged["bank"] == "pooled")]
        detectors = []
        for name in ANOMALY_DETECTORS:
            sub = pooled[pooled["detector"] == name]
            detectors.append({
                "detector": name, "seeds": int(sub["seed"].nunique()),
                "pr_auc": _ms(sub["PR-AUC"]), "roc_auc": _ms(sub["ROC-AUC"]),
                "critical_precision": _ms(sub["Critical precision"]), "flag_rate": _ms(sub["Flag rate"]),
                "recall": _ms(sub["Recall"]), "fpr": _ms(sub["False Positive Rate"]),
                "critical_frauds": _ms(sub["Critical frauds"]), "critical_false_alarms": _ms(sub["Critical false alarms"]),
            })
        comparisons = []
        for (comparison, metric), sub in boot[boot["scenario"] == key].groupby(["comparison", "metric"], sort=False):
            comparisons.append({
                "comparison": comparison, "metric": metric, "observed": _ms(sub["Observed difference"]),
                "ci_lower": [float(v) for v in sub["CI 2.5%"]], "ci_upper": [float(v) for v in sub["CI 97.5%"]],
                "seeds_better": int((sub["CI 2.5%"] > 0).sum()), "seeds_worse": int((sub["CI 97.5%"] < 0).sum()),
                "seeds": int(len(sub)),
            })
        banks = []
        for bank in BANK_NAMES:
            rows = merged[(merged["scenario"] == key) & (merged["bank"] == bank)]
            banks.append({"bank": bank, "test_frauds": _ms(rows[rows["detector"] == "Local AE"]["Frauds"]),
                          **{name: _ms(rows[rows["detector"] == name]["PR-AUC"]) for name in ANOMALY_DETECTORS}})
        scenarios.append({"key": key, "label": label, "role": role, "detectors": detectors,
                          "comparisons": comparisons, "banks": banks})

    detector = active_anomaly_detector()
    curve = None
    curve_path = (manifest.get("deployed") or {}).get("monitor_curve")
    if curve_path and os.path.exists(curve_path):
        curve = pd.read_csv(curve_path).to_dict(orient="records")
    return _clean({
        "success": True, "run_id": manifest["run_id"], "seeds": manifest["seeds"],
        "deployment_note": _autoencoder_deployment_note(manifest["run_id"], boot),
        "alert_budget": manifest["configuration"]["target_flag_rate"],
        "labels": manifest["labels"], "decision": manifest["deployment_decision"],
        "integrity": manifest["integrity"], "active_detector": _detector_summary(detector),
        "deployed_selected_round": (manifest.get("deployed") or {}).get("selected_round"),
        "monitor_curve": curve, "scenarios": scenarios,
    })


# ------------------------------------------------------------
# /evaluation/privacy
# ------------------------------------------------------------

@router.get("/privacy")
def privacy():
    if not os.path.exists(COMMUNICATION_LOG_PATH):
        return _unavailable("Communication log not found.")
    log = pd.read_csv(COMMUNICATION_LOG_PATH)
    # Scaler statistics (sent once per bank before training) are reported on their own.
    scaler = log[log["payload_type"] == "scaler_statistics"]
    log = log[log["payload_type"] != "scaler_statistics"]
    updates = log[log["event_type"] == "MODEL_UPDATE_SENT"]
    validated = "payload_check" in log.columns
    accepted = log[log["event_type"].isin(["MODEL_UPDATE_SENT", "EVALUATION_METRICS_SENT"])]
    raw_sent = int((accepted["raw_records_shared"].astype(str).str.lower() == "true").sum())

    secure_state = secure_aggregation_state()
    security = None
    if os.path.exists(SECURITY_TESTS_PATH):
        with open(SECURITY_TESTS_PATH) as f:
            tests = json.load(f)
        security = {"run": tests.get("run"), "passed": sum(t["passed"] for t in tests["tests"]),
                    "total": len(tests["tests"]), "tests": tests["tests"]}

    return _clean({
        "success": True,
        "raw_records_sent": raw_sent,
        "raw_records_basis": (
            "verified: every accepted payload passed server-side validation"
            if validated and accepted["payload_check"].astype(str).str.startswith("PASS").all() else "by design"
        ),
        "payload_validation_logged": validated,
        "rejected_payloads": int((~log["event_type"].isin(["MODEL_UPDATE_SENT", "EVALUATION_METRICS_SENT"])).sum()),
        "parameters_per_update": int(updates["parameter_count"].max()) if not updates.empty else None,
        "parameters_basis": "measured from the communication log",
        "scaler_statistics_messages": int(len(scaler)),
        "scaler_statistics_passed": int(scaler["payload_check"].astype(str).str.startswith("PASS").sum()),
        "server_authentication": "TLS (one-way)",
        "client_authentication": "HMAC-SHA256",
        "secure_aggregation": secure_state["label"],
        "secure_aggregation_detail": secure_state["detail"],
        "secure_aggregation_evidence": secure_state["evidence"],
        "secure_aggregation_available": secure_state["available"],
        "secure_aggregation_tested": secure_state["tested"],
        # Derived from the official communication log (see SECURE_AGGREGATION_OFFICIAL_BASIS).
        "secure_aggregation_enabled_official_run": secure_state["enabled_official_run"],
        "secure_aggregation_official_run_basis": secure_state["basis"],
        # Older name of the same derived value, kept for existing consumers.
        "secure_aggregation_in_official_runs": secure_state["enabled_official_run"],
        "differential_privacy": "Evaluated, not enabled" if os.path.isdir(os.path.join(RESULTS_DIR, "dp")) else "Future work",
        "security_tests": security,
        "anomaly_detector": _anomaly_privacy(),
    })


def _anomaly_privacy():
    """How the active anomaly detector was trained and what each bank shares for it."""
    from src.api.phase1_routes import _detector_summary, active_anomaly_detector

    detector = _detector_summary(active_anomaly_detector())
    if detector["kind"] == "federated_ae":
        shared = ["autoencoder weights and biases each round (HMAC-authenticated, payload-validated)",
                  "monitor reconstruction-loss sum and row count each round",
                  "one histogram of reconstruction-error counts on fixed bins (for the threshold)"]
        not_shared = ["transaction rows", "fraud labels (the autoencoder never reads them)", "individual errors"]
    elif detector["kind"] == "local_if":
        detector.update({"name": "Isolation Forest (local, one per bank)",
                         "training": "Each bank trains its own Isolation Forest on its own training data only"})
        shared = ["nothing: each bank trains and uses its own Isolation Forest (it reuses the federated scaler "
                  "statistics the classifier already uses)"]
        not_shared = ["transaction rows", "fraud labels (the Isolation Forest never reads them)",
                      "the trained model", "anomaly scores"]
    else:
        shared = ["not federated: the baseline is trained centrally on the pooled training data"]
        not_shared = []
    return {**detector, "shared": shared, "not_shared": not_shared}


# ------------------------------------------------------------
# /evaluation/anomaly-local (per-bank Isolation Forest vs the central IF)
# ------------------------------------------------------------

ANOMALY_LOCAL_ROOT = os.path.join(RESULTS_DIR, "anomaly_local_if")
LOCAL_IF_DETECTORS = ["Local IF", "Central IF"]


@router.get("/anomaly-local")
def anomaly_local():
    """
    Local (per-bank) Isolation Forest vs the central Isolation Forest
    (src/experiments/anomaly_local_if_experiment.py), pooled over the bank test
    slices, mean ± SD over seeds, at both operating points, with the paired
    bootstrap and the deployment decision.
    """
    latest = os.path.join(ANOMALY_LOCAL_ROOT, "latest.json")
    if not os.path.exists(latest):
        return _unavailable("Local Isolation Forest results not found (python -m src.experiments.anomaly_local_if_experiment).")
    with open(latest) as f:
        run_dir = json.load(f)["run_dir"]
    summary = os.path.join(run_dir, "summary")
    with open(os.path.join(run_dir, "run_manifest.json")) as f:
        manifest = json.load(f)
    results = pd.read_csv(os.path.join(summary, "detector_results.csv"))
    tiers = pd.read_csv(os.path.join(summary, "review_priority.csv"))
    boot = pd.read_csv(os.path.join(summary, "bootstrap_results.csv"))
    merged = results.merge(tiers, on=["seed", "scenario", "detector", "operating point", "bank"])

    scenarios = []
    for key, _, label, role in SCENARIOS:
        rows = merged[merged["scenario"] == key]
        points = []
        for point in ("default", "budget"):
            pooled = rows[(rows["operating point"] == point) & (rows["bank"] == "pooled")]
            points.append({"point": point, "detectors": [{
                "detector": name, "pr_auc": _ms(sub["PR-AUC"]), "roc_auc": _ms(sub["ROC-AUC"]),
                "critical_precision": _ms(sub["Critical precision"]), "flag_rate": _ms(sub["Flag rate"]),
                "recall": _ms(sub["Recall"]), "fpr": _ms(sub["False Positive Rate"]),
            } for name, sub in ((n, pooled[pooled["detector"] == n]) for n in LOCAL_IF_DETECTORS)]})
        comparisons = []
        for metric, sub in boot[(boot["scenario"] == key) & (boot["level"] == "pooled")].groupby("metric", sort=False):
            comparisons.append({
                "metric": metric, "observed": _ms(sub["Observed difference"]),
                "ci_lower": [float(v) for v in sub["CI 2.5%"]], "ci_upper": [float(v) for v in sub["CI 97.5%"]],
                "seeds_better": int((sub["CI 2.5%"] > 0).sum()), "seeds_worse": int((sub["CI 97.5%"] < 0).sum()),
                "seeds": int(len(sub)),
            })
        banks = []
        for bank in BANK_NAMES:
            sel = rows[(rows["bank"] == bank) & (rows["operating point"] == "default")]
            ci = boot[(boot["scenario"] == key) & (boot["bank"] == bank) & (boot["metric"] == "PR-AUC")]
            banks.append({"bank": bank, "test_frauds": _ms(sel[sel["detector"] == "Local IF"]["Frauds"]),
                          **{name: _ms(sel[sel["detector"] == name]["PR-AUC"]) for name in LOCAL_IF_DETECTORS},
                          "local_flag_rate": _ms(sel[sel["detector"] == "Local IF"]["Flag rate"]),
                          "seeds_local_lower": int((ci["CI 97.5%"] < 0).sum()), "seeds": int(len(ci))})
        scenarios.append({"key": key, "label": label, "role": role, "points": points,
                          "comparisons": comparisons, "banks": banks})

    return _clean({
        "success": True, "run_id": manifest["run_id"], "seeds": manifest["seeds"],
        "alert_budget": manifest["configuration"]["alert_budget"], "labels": manifest["labels"],
        "bank_level_note": manifest["bank_level_note"], "decision": manifest["deployment_decision"],
        "integrity": manifest["integrity"], "scenarios": scenarios,
    })
