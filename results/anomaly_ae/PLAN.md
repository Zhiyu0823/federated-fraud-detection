# Federated autoencoder anomaly detector — pre-registered plan

Written 2026-10-25 08:55 UTC, before any autoencoder (AE) training or evaluation run.
This plan must not be changed after results are seen; any later change is added
below as a dated note with its reason.

**Status: post-hoc design change.** The anomaly detector was originally a central
Isolation Forest (IF) trained on the pooled training data. Objective 1 requires the
unsupervised component to be privacy-preserving too, so a federated AE is added.
The central IF is kept unchanged as the baseline.

## Measurements taken before this plan (training data only, no labels, no test data)

| Quantity | Value | Used for |
| --- | --- | --- |
| Central IF default flag rate on `train.csv` (features only) | **3.7301%** | AE alert budget |
| AE one-epoch update norm, from initialisation | ≤ 3.3 | payload size limit |
| AE one-epoch update norm, later epochs | ≤ 2.6 | payload size limit |
| AE per-transaction reconstruction error range | 0.066 – 161 | histogram bin range |

## 1. Model

- `sklearn.neural_network.MLPRegressor` trained to reconstruct its input (X → X),
  reusing the MLP federated infrastructure (parameter get/set, one `partial_fit`
  epoch per round, FedAvg, secure aggregation, HMAC signing of every layer array).
- Input: `FEATURE_COLUMNS` from `config/config.py` (30 features) after the shared
  feature engineering and the scenario's federated scaler — the same as every model.
- Architecture: 30 → 16 → b → 16 → 30, ReLU hidden layers, linear (identity) output.
- **Candidate grid: bottleneck b ∈ {4, 8}, hidden width 16.**
- Loss: mean squared reconstruction error. Optimiser Adam, **learning rate 0.001,
  batch size 256**, L2 penalty alpha = 0.0001 (sklearn default), `random_state` = seed.
- Anomaly score: per-transaction mean squared reconstruction error.

## 2. Data and labels

- Each bank reads **only its own training file, and only `FEATURE_COLUMNS`**: the
  `Class` column is never loaded in any training, selection or threshold code path.
- Training data are **not** filtered to legitimate transactions (that would use labels).
- Each bank splits its own rows, seeded, into **80% training / 20% monitor**
  (unlabelled). The same split is used by every AE paradigm.

## 3. Training and selection (no labels)

| Paradigm | Training data | Budget | Selection |
| --- | --- | --- | --- |
| Federated AE | each bank's 80%, FedAvg weighted by sample count, Flower + TLS + HMAC + payload validation | up to **40 rounds**, 1 local epoch per round | round **and** architecture with the lowest pooled monitor MSE (each bank reports its monitor-loss sum and count; the server pools them) |
| Local AE | one bank's 80% only | up to 40 epochs | epoch and architecture with the lowest monitor MSE on that bank's own 20% |
| Central AE (upper reference, not deployable) | union of the banks' 80% | up to 40 epochs | epoch and architecture with the lowest pooled monitor MSE |
| Central IF (baseline) | existing `models/isolation_forest.pkl`, trained on pooled `train.csv` | unchanged | unchanged |

The selection is made separately for every scenario and seed. Payload validation
uses the expected parameter shapes of the AE itself and the existing size limit
`MAX_UPDATE_DELTA_NORM` = 25 (measured AE updates ≤ 3.3).

## 4. Threshold (unsupervised, federated, no raw errors shared)

- Target flag rate r = **3.7301%**, the central IF's default flag rate on the training
  data, so every detector is compared at the same alert budget.
- Fixed, pre-agreed bins: **1,601 log-spaced edges from 1e-4 to 1e4 (200 per decade)**,
  plus one underflow and one overflow bin.
- Each bank sends only the **histogram counts** of the reconstruction errors of its own
  training rows (80% + 20%). The server sums them and sets the threshold t to the
  upper edge of the first bin at which the cumulative count reaches (1 − r) · N.
  A transaction is flagged when its error exceeds t. The counts sent are logged.
- Local AE: the same rule on the bank's own histogram. Central AE: the same rule on
  the pooled histogram. IF: its built-in rule (decision function < 0).
- Threshold-free metrics (ROC-AUC, PR-AUC) are reported as well.

## 5. Evaluation (labels used only here)

- Scenarios: IID baseline, quantity skew, label skew, feature skew, combined skew.
  **Seeds: 42, 43, 44.**
- Test rows: each bank's held-out test slice from `src/experiments/heldout_partitions.py`
  and their union (pooled). Every detector scores the same rows.
- Metrics per bank and pooled: flag rate, fraud recall, precision, FPR, ROC-AUC, PR-AUC.
  For the local AE, pooled scores are each bank's own model on its own slice.
- Review priority with the federated SGD classifier of the same scenario and seed
  (its validation-selected log-odds threshold): Critical = fraud and anomaly, High =
  fraud only, Medium = anomaly only. Per tier: frauds and false alarms; Critical-tier
  precision.
- Paired bootstrap, stratified by bank, 2,000 resamples, 95% CI, per scenario and seed:
  federated AE − central IF and federated AE − local AE for PR-AUC, ROC-AUC and
  Critical-tier precision.
- Mean ± SD over seeds. Outputs in `results/anomaly_ae/<run_id>/`: summary CSV,
  per-bank CSV, `run_manifest.json`.

## 6. Deployment decision

- **Deploy the federated AE as the dashboard's anomaly detector if, in each of the four
  non-IID scenarios, in at least 2 of the 3 seeds, the 95% bootstrap CI lower bound of
  pooled PR-AUC (federated AE − central IF) is above −0.02.**
- If deployed: the federated AE trained on the official IID partition (seed 42, the
  partition of the deployed classifier), with its histogram threshold.
- Otherwise: the central IF stays in the dashboard, labelled "central baseline", and
  the federated AE is reported as evaluated but weaker.
- The outcome is reported either way.

## 7. Integrity

- The federated fraud classifier, its results, threshold, registry entry and all
  official SGD outputs stay byte-identical; the reproducibility check is rerun at the end.
- The central IF model and its results are not changed or deleted.
- Secure aggregation: a masked AE run must give the same global AE as an unmasked one.

## Notes added after this plan

- 2026-10-25 (before the full run): a 2-round smoke test (seed 42, scratch folder outside the
  project, 20 bootstrap resamples) was run only to check the pipeline end to end; its numbers were
  not used and nothing in this plan was changed. The full run used exactly the settings above.
- 2026-10-25 (after the full run, observation only, no change): every federated run reached its
  lowest monitor loss at round 40, the pre-registered budget, and b = 8 was selected in all 15
  scenario-seed cells. The budget was not extended.
