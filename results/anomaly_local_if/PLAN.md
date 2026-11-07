# Local (per-bank) Isolation Forest anomaly detector — pre-registered plan

Written 2026-11-07 05:57 UTC, before any local Isolation Forest (IF) was trained or
evaluated (no `models/anomaly/local_if/` or `results/anomaly_local_if/` output existed).
This plan must not be changed after results are seen; any later change is added
below as a dated note with its reason.

**Status: post-hoc design change.** The deployed anomaly detector is the central IF,
trained on the pooled training data of all banks (`models/isolation_forest.pkl`).
The federated autoencoder evaluated as its privacy-preserving replacement
(run `anomaly_ae_20261025T102227Z`, `results/anomaly_ae/PLAN.md`) did not meet its
deployment rule: pooled PR-AUC about 0.025 against 0.084 for the central IF. This
change keeps the IF algorithm and changes only where it is trained: one IF per bank,
trained on that bank's own training file and used only for that bank's transactions.
No data and no model is shared between banks or with the server. The central IF is
kept unchanged as the comparison baseline.

## 1. Model (unchanged IF settings)

- `src/models/anomaly.py` pipeline: the shared feature engineering, then the shared
  scaler `models/shared_scaler.pkl` (the same file the central IF uses), then
  `IsolationForest(n_estimators=200, contamination="auto", n_jobs=-1)`.
- Seed handling as in every multi-seed run: `random_state` = the run seed (42, 43, 44).
  The central IF was trained with `random_state` = 42 and is not retrained.
- The shared scaler holds the federated aggregate means and variances already used by
  the whole framework (no rows). Using the same file as the central IF keeps the two
  detectors' inputs identical, so only the training data differ.
- Anomaly score: `-decision_function` (higher = more unusual).

## 2. Training (no labels)

- Scenarios: IID baseline, quantity skew, label skew, feature skew, combined skew.
  **Seeds: 42, 43, 44.** 5 × 3 × 3 banks = 45 models.
- Each bank reads only its own training file
  `data/dataset1/scenarios_multiseed/seed_<n>/<scenario>/<bank>_train.csv`, and only
  `FEATURE_COLUMNS` (`usecols`), so the `Class` column never reaches training code.
  Rows are not filtered (filtering by label would use labels).
- Saved to `models/anomaly/local_if/<scenario>/seed_<n>/<bank>_iforest.pkl`;
  `models/anomaly/local_if/manifest.json` records scenario, bank, seed, training rows,
  training-file SHA-256, model SHA-256 and the two cutoffs below.
- Only the deployed models (`iid/seed_42`) and the manifest are committed to git.

## 3. Operating points (no labels, no test data)

- **Default:** each model's own `contamination="auto"` rule (flag when
  `decision_function < 0`, i.e. score > 0). Each bank's flag rate is reported.
- **Same alert budget:** r = **3.7301%**, the central IF's default flag rate on
  `train.csv` (measured 2026-10-25 for the autoencoder plan, `AE_TARGET_FLAG_RATE`).
  Each detector's cutoff is the (1 − r) quantile of its own training scores: each
  local IF on its own bank's training file, the central IF on `train.csv`. A
  transaction is flagged when its score exceeds the cutoff. Cutoffs are computed and
  stored at training time, before any test file is read.

## 4. Evaluation (labels used only here)

- Test rows: each bank's held-out slice from `src/experiments/heldout_partitions.py`
  (`data/dataset1/noniid_local_comparison/seed_<n>/<scenario>/<bank>_test.csv`).
  Each slice is scored by (a) that bank's local IF and (b) the central IF.
- Pooled = the union of the three slices; for the local IF each row keeps the score of
  its own bank's model.
- Metrics per bank and pooled, at both operating points: flag rate, fraud recall,
  precision, FPR, ROC-AUC, PR-AUC.
- Review priority with the scenario's federated SGD classifier at its
  validation-selected log-odds threshold: Critical = fraud and anomaly, High = fraud
  only, Medium = anomaly only. Per tier: frauds and false alarms; Critical-tier precision.
- Paired bootstrap, stratified by bank, **2,000 resamples, 95% CI**, per scenario and
  seed: local IF − central IF for pooled PR-AUC, ROC-AUC, Critical-tier precision
  (at both operating points), and per-bank PR-AUC.
- Mean ± SD over seeds. Bank test slices hold as few as 8–10 frauds (label skew Bank A,
  feature skew Bank B, combined skew Bank A), so bank-level metrics are noisy; the
  decision uses pooled metrics only.
- Outputs in `results/anomaly_local_if/<run_id>/`: per-cell CSVs, summary CSVs (pooled
  and per bank), `run_manifest.json`.

## 5. Deployment decision

- **Deploy the local IF if, in each of the four non-IID scenarios, in at least 2 of the
  3 seeds, the 95% bootstrap CI lower bound of pooled PR-AUC (local IF − central IF) is
  above −0.02.**
- If deployed: the local IFs trained on the official IID partition, seed 42 (the
  partition and seed of the deployed classifier), each bank's model scoring only that
  bank's transactions, with the **default** operating point (`contamination="auto"`,
  the rule the central IF uses today).
- Otherwise: the central IF stays deployed, labelled "central baseline", and the local
  IF is reported as evaluated but weaker.
- `models/anomaly/deployed_detector.json` is updated with the decision, the per-scenario
  rule result and the run id either way; the outcome is reported either way.

## 6. Integrity

- The federated fraud classifier, its results, threshold, registry entry and all official
  SGD outputs stay byte-identical (SHA-256 before and after the run, recorded in the
  manifest). The central IF and the autoencoder files are not changed or deleted.
- Reproducibility: after the run, the official federated SGD pipeline is rerun into a
  scratch output folder (so the registry is not written) and its F1, FPR, threshold and
  selected round are compared with registry v1; it must pass the registry tolerance.

## Notes added after this plan

- 2026-11-07 (after training, before the full evaluation): the 45 models were trained
  (`local_if_train_*`, `models/anomaly/local_if/manifest.json`). One cell (seed 42,
  combined skew) was evaluated with 5 bootstrap resamples into a scratch folder outside the
  project, only to check the pipeline end to end; its numbers were not used and nothing in
  this plan was changed. The central IF's same-budget cutoff on `train.csv` is −0.0000,
  i.e. its default rule, as expected since the budget is its own training flag rate.
