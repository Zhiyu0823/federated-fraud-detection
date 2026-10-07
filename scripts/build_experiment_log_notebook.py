"""
Builds notebook/experiment_log.ipynb: a single, runnable record of every
experiment run in this project (controlled comparison, non-IID scenarios,
multi-seed study, robustness experiments, and the two rejected Dataset 2
candidates). Code cells read the actual result files on disk, so re-running
the notebook re-verifies the numbers rather than just displaying them.

Run:  venv/Scripts/python.exe scripts/build_experiment_log_notebook.py
Then (optionally) execute it to populate outputs:
  venv/Scripts/python.exe -m nbconvert --to notebook --execute --inplace notebook/experiment_log.ipynb
"""

import os

import nbformat as nbf

OUTPUT_PATH = "notebook/experiment_log.ipynb"

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


# ============================================================
md("""\
# Experiment Log — Privacy-Preserving Federated Fraud Detection

A single, runnable record of every experiment run in this project. Code
cells load the actual result files on disk, so re-running this notebook
re-verifies the numbers rather than just displaying a frozen copy.

This notebook is a reference log for the report, not part of the live
prototype — the React frontend shows the official, final results only.

**Contents**
1. Setup
2. Dataset 1 overview
3. Controlled comparison: Local vs Centralized vs Federated (official)
4. Anomaly detection (Isolation Forest)
5. Federated reproducibility fix (methodology note)
6. Non-IID scenario study (single seed)
7. Multi-seed scenario study (3 seeds, mean ± std)
8. Robustness experiment: global class weight
9. Robustness experiment: per-bank threshold calibration
10. Rejected Dataset 2 candidates
11. Summary and recommendations
""")

# ============================================================
md("## 1. Setup")
code("""\
import json
import os
import glob

import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 140)

# Walk up until we find the project root, then work from there - makes
# this notebook runnable both from notebook/ and from the project root.
while not os.path.exists("config/config.py"):
    parent = os.path.dirname(os.getcwd())
    if parent == os.getcwd():
        raise RuntimeError("Could not find the project root (config/config.py).")
    os.chdir(parent)
print("Working directory:", os.getcwd())
""")

# ============================================================
md("""\
## 2. Dataset 1 overview

The PCA-based credit card fraud benchmark: Time, V1–V28 (anonymised PCA
features), Amount, and the label Class.
""")
code("""\
cleaned = pd.read_csv("data/dataset1/processed/cleaned_creditcard.csv")
fraud_rate = cleaned["Class"].mean() * 100

print(f"Rows: {len(cleaned):,}")
print(f"Features: {cleaned.shape[1] - 1}")
print(f"Fraud cases: {int(cleaned['Class'].sum()):,} ({fraud_rate:.4f}%)")
print(f"Legitimate: {int((cleaned['Class'] == 0).sum()):,}")
""")

# ============================================================
md("""\
## 3. Controlled comparison (official results)

Local, Centralized and Federated SGD use the same algorithm, preprocessing,
fixed splits and validation-only threshold selection, so differences
reflect the training paradigm, not the model. Random Forest is an
additional benchmark, not part of the controlled comparison.
""")
code("""\
comparison = pd.read_csv("results/final_model_comparison_v2.csv")
comparison
""")
code("""\
objective = pd.read_csv("results/objective_validation.csv")
objective.T
""")

# ============================================================
md("## 4. Anomaly detection (Isolation Forest)")
code("""\
iso_results = pd.read_csv("results/isolation_forest_results.csv")
iso_results.T
""")

# ============================================================
md("""\
## 5. Federated reproducibility fix (methodology note)

Early federated runs were non-deterministic: the same configuration
produced different F1 scores across reruns (0.8156, 0.8249, 0.8111 were
all observed for an unchanged configuration). Two causes were found and
fixed in `src/federated/flwr_server.py`:

1. **Client aggregation order.** FedAvg summed client updates in whatever
   order their results arrived over the network, which is not fixed
   across runs. Fix: sort results by `client_id` before aggregating.
2. **Non-deterministic initial parameters.** Round 1 started from
   whichever client answered the server's parameter request first — a
   race condition. Fix: the server now builds its own deterministic
   zero-initialised seed.

After both fixes, three independent training runs produced **bit-identical
models** (coefficient difference of exactly 0.0). This was verified by
training three times and diffing the saved model's `coef_`/`intercept_`
arrays directly, not just comparing the final metric. The model registry
(`models/registry/version_index.json`) also flags any future rerun whose
F1 drifts by more than 0.0005 from a matching configuration, as an
automatic reproducibility check.
""")

# ============================================================
md("""\
## 6. Non-IID scenario study (single seed, seed 42)

Five conditions, same source data, splits, preprocessing, model family and
federated setup — only the institutional partition changes.
""")
code("""\
scenario_comparison = pd.read_csv("results/scenarios/comparison_table.csv")
scenario_comparison
""")
code("""\
convergence = pd.read_csv("results/scenarios/convergence_by_round.csv")

fig, ax = plt.subplots(figsize=(8, 4.5))
for mode, group in convergence.groupby("mode"):
    ax.plot(group["round"], group["F1-score"], label=mode, linewidth=2 if mode == "iid" else 1.3)
ax.set_xlabel("Federated round")
ax.set_ylabel("F1-score (monitor threshold 0.5)")
ax.set_title("Round-by-round F1 by scenario (seed 42)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()
""")

# ============================================================
md("""\
## 7. Multi-seed scenario study (seeds 42, 43, 44)

Repeats the five scenarios across three seeds, reporting mean ± standard
deviation, so single-seed noise is not mistaken for a real effect.
""")
code("""\
multiseed_summary = pd.read_csv("results/scenarios_multiseed/summary_mean_std.csv")
multiseed_summary
""")
code("""\
import glob as _glob

frames = []
for f in _glob.glob("results/scenarios_multiseed/seed_*/comparison_table.csv"):
    seed = os.path.basename(os.path.dirname(f))
    frames.append(pd.read_csv(f).assign(seed=seed))
all_seeds = pd.concat(frames, ignore_index=True)

fig, ax = plt.subplots(figsize=(8, 4.5))
modes = all_seeds["mode"].unique()
means = [all_seeds[all_seeds["mode"] == m]["F1-score"].mean() for m in modes]
stds = [all_seeds[all_seeds["mode"] == m]["F1-score"].std(ddof=1) for m in modes]
ax.bar(modes, means, yerr=stds, capsize=4, color="#375A7F")
ax.set_ylabel("F1-score (mean ± std across 3 seeds)")
ax.set_title("F1 by scenario across seeds")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.show()
""")
md("""\
**Reading:** the IID baseline itself varies across seeds (F1 0.789–0.811).
Quantity skew does not hurt performance. Feature skew causes a small,
consistent drop. Label skew and the combined stress test have the largest
mean drops, but also the largest seed-to-seed variance — the label-skew
effect is not stable across seeds and should be reported as such, not as
a clean, repeatable effect.
""")

# ============================================================
md("""\
## 8. Robustness experiment: global class weight

Each bank originally computed its own fraud-class weight from its own
local fraud rate. Under label skew, this means banks optimise slightly
different objectives before their updates are averaged. This experiment
gives every bank the same weight, computed from the federation-wide fraud
rate, and reuses the same scenario partitions (no retraining of data,
only the training objective changes).
""")
code("""\
class_weight_experiment = pd.read_csv("results/scenarios_multiseed/class_weight_experiment.csv")
class_weight_experiment
""")
code("""\
summary = class_weight_experiment.groupby("mode")[
    ["F1_per_bank", "F1_global", "PRAUC_per_bank", "PRAUC_global"]
].agg(["mean", "std"]).round(4)
summary
""")
md("""\
**Reading:** F1 does not improve, and its variance across seeds is
slightly worse. PR-AUC (ranking quality, independent of the decision
threshold) does improve and becomes much more stable under label skew
(its standard deviation drops from ~0.107 to ~0.030). The global weight
makes the underlying model more consistent, but that gain is not fully
reaching the threshold-based F1 metric — hence the next experiment.
""")

# ============================================================
md("""\
## 9. Robustness experiment: per-bank threshold calibration

Tests whether letting each bank choose its own decision threshold (on its
own local holdout, never on the shared test set) recovers the stability
seen in PR-AUC above. Uses the already-trained global-weight models from
Section 8 — no retraining.

**Leakage/non-IID safety, by construction:**
- Each threshold is selected only on that bank's own local monitor split:
  the same `train_test_split(test_size=0.2, stratify=y)` already used
  inside the Flower client, applied to that bank's own training file.
- The shared common test set is scored exactly once per threshold and
  never used to choose anything.
- No row overlap is possible between a bank's monitor split and the
  common test set: they come from disjoint partitions created before any
  bank assignment exists.
""")
code("""\
rows = []
for seed_dir in sorted(_glob.glob("results/scenarios_multiseed/seed_*")):
    seed = os.path.basename(seed_dir)
    for mode_dir in sorted(_glob.glob(os.path.join(seed_dir, "*_globalweight"))):
        mode = os.path.basename(mode_dir).replace("_globalweight", "")
        metrics_path = os.path.join(mode_dir, "federated_final_metrics.json")
        per_bank_path = os.path.join(mode_dir, "per_bank_threshold_results.csv")
        if not (os.path.exists(metrics_path) and os.path.exists(per_bank_path)):
            continue
        baseline = json.load(open(metrics_path))
        per_bank = pd.read_csv(per_bank_path)
        rows.append({
            "seed": seed,
            "mode": mode,
            "baseline_shared_threshold_F1": baseline["F1-score"],
            "per_bank_min_F1": per_bank["F1-score"].min(),
            "per_bank_mean_F1": round(per_bank["F1-score"].mean(), 4),
            "per_bank_max_F1": per_bank["F1-score"].max(),
            "threshold_spread": per_bank["threshold_spread_across_banks"].iloc[0],
        })

per_bank_summary = pd.DataFrame(rows)
per_bank_summary["worst_case_regression"] = (
    per_bank_summary["baseline_shared_threshold_F1"] - per_bank_summary["per_bank_min_F1"]
)
per_bank_summary
""")
code("""\
per_bank_summary.groupby("mode")["worst_case_regression"].agg(["mean", "max"]).round(4)
""")
md("""\
**Reading:** not recommended as implemented. Under the combined stress
test, some banks have very few fraud cases in their local calibration
holdout, so the threshold search overfits noise — one seed produced a
worst-case F1 drop of 0.449 against the shared-threshold baseline. The
global class weight (Section 8) is worth keeping; naive per-bank
threshold calibration is not, unless guarded by a minimum fraud-count
floor that falls back to the shared threshold when a bank's local sample
is too small.
""")

# ============================================================
md("""\
## 10. Rejected Dataset 2 candidates

Two candidate secondary-validation datasets were investigated and
excluded. Their raw files were moved outside the project after rejection,
so the tables below are reconstructed from the investigation log rather
than loaded from disk.

### 10.1 Interpretable transactions dataset (5,000,000 rows)

Profiling showed every feature had a univariate AUC near 0.50, and fraud
rate was flat across hour-of-day and every categorical field. Leakage-safe
behavioural features (sender transaction history, recency, velocity) were
engineered and tested, but account history was extremely sparse (896,513
distinct senders across 5,000,000 transactions, at most 20 transactions
per sender), so they added no signal.

| Feature set | Best model | ROC-AUC | PR-AUC | PR-AUC ÷ base rate |
|---|---|---|---|---|
| Original 34 features | Random Forest | 0.546 | 0.042 | 1.16 |
| + cyclical time features | Random Forest | 0.546 | 0.041 | 1.15 |
| + sender behavioural history | Random Forest | 0.507 | 0.037 | 1.02 |

**Verdict:** excluded. No feature set reached ROC-AUC 0.60; adding history
features made results slightly worse.

### 10.2 PaySim mobile-money simulation (6,362,620 rows)

The opposite problem: near-perfect separability, which indicates a
simulator artifact rather than a realistic signal.

| Feature set | Best model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|---|
| Pre-transaction features only | Random Forest | 1.000 | 0.9995 | 0.994 |
| + post-transaction balances | Random Forest | 1.000 | 1.000 | 0.998 |

The single strongest feature was the post-transaction balance arithmetic
error, which is a simulator artifact: fraudulent transactions in PaySim
do not balance correctly, which gives the label away almost perfectly.
Fraud rate also shifted sharply over time (0.08% in training, 0.44% in
the test period).

**Verdict:** excluded. Near-perfect scores on a simulated dataset are not
evidence of a working fraud detector; they indicate the dataset is too
easy and not representative of real fraud difficulty.
""")

# ============================================================
md("""\
## 11. Summary and recommendations

**What is established:**
- The official controlled comparison and objective validation pass on the
  IID baseline (F1 0.811, FPR reduction 75%), and the federated pipeline
  is now verified bit-for-bit reproducible.
- Across three seeds, the IID baseline's own F1 varies by about ±0.012 —
  report the mean, not a single run, when comparing to non-IID results.

**What is fragile:**
- Label skew and the combined stress test cause the largest average F1
  drops, but with high seed-to-seed variance — report this as evidence of
  heterogeneity effects, not as a stable, precise number.

**What helped, partially:**
- A global (federation-wide) class weight stabilises PR-AUC under label
  skew substantially, without hurting the IID case.

**What did not help:**
- Naive per-bank threshold calibration, due to too few fraud cases in
  some banks' local calibration holdouts.

**Suggested next steps:**
- Guard per-bank threshold calibration with a minimum-fraud-count floor.
- Try FedProx-style regularisation to limit client drift under label skew.
- Repeat the local-only baseline across seeds too, so the FPR-reduction
  comparison does not rest on a single baseline run.
- Find and validate a replacement Dataset 2 before writing the
  generalisation section of the report.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python (venv)", "language": "python", "name": "venv"},
    "language_info": {"name": "python"},
}

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Wrote {OUTPUT_PATH} with {len(cells)} cells")
