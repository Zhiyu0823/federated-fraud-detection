# Privacy-Preserving Fraud Detection with Cross-Institutional Federated Learning

Final Year Project prototype. Three simulated banks train a shared fraud classifier with
federated learning (Flower, FedAvg) without sending transaction records to each other or to
the server. Each bank also runs its own unsupervised anomaly detector. A FastAPI backend
and a React dashboard show the results, score new transactions and display the privacy and
audit evidence.

- **Fraud classifier:** federated SGD logistic regression (registry version `v1`), compared
  with local-only and centralized models under IID and four non-IID scenarios, 3 seeds.
- **Anomaly detector:** one Isolation Forest per bank, trained only on that bank's data
  (`results/anomaly_local_if/PLAN.md`). The central Isolation Forest is kept as a baseline.
- **Security:** TLS between banks and server, HMAC-signed model updates, server-side payload
  validation, opt-in secure aggregation (pairwise masking with X25519 keys).

## Requirements

- Python 3.14
- Node.js 20.19+ or 22.12+ (required by Vite; developed with Node 26)
- About 4 GB of free disk space for the dataset and generated partitions

Commands below are for Windows (PowerShell). On macOS or Linux, use `source venv/bin/activate`
and `python3` instead.

## 1. Install

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
cd frontend
npm install
cd ..
```

`requirements-notebook.txt` adds the optional packages for the experiment-log notebook.

On Windows, keep the project in a short folder path (for example `C:\fyp`) or enable long
path support: some packages fail to install when the full path exceeds 260 characters.

## 2. Get the dataset

The `data/` folder is not in the repository (it is about 3 GB once processed).

1. Download `creditcard.csv` from the Kaggle "Credit Card Fraud Detection" dataset:
   https://www.kaggle.com/datasets/mlg-ulb/creditcard
2. Save it as `data/dataset1/raw/creditcard.csv`.

## 3. Create keys and certificates

These files are secret, so they are not in the repository. Run once:

```powershell
python scripts/generate_certs.py        # self-signed CA and server certificate for TLS
python scripts/generate_client_keys.py  # one HMAC signing key per bank
python scripts/generate_dh_keys.py      # only needed for secure aggregation
```

## 4. Reproduce the results

The trained models and result files are already in the repository, so this step is only
needed to regenerate them. Each command writes only its own outputs.

```powershell
# Splits, official models, single-seed scenarios and the 3-seed study (seeds 42, 43, 44)
python -m scripts.run_all_experiments --description "protocol v2"

# Non-IID comparison: federated vs local models on bank-specific test populations
python -m src.experiments.noniid_local_comparison

# Anomaly detector: one Isolation Forest per bank, then the evaluation and deployment rule
python -m src.models.train_local_iforest
python -m src.experiments.anomaly_local_if_experiment

# Check that the official classifier reproduces (writes to a scratch folder only)
python -m scripts.check_classifier_reproducibility
```

Extension experiments, reported separately from the main results:

```powershell
python -m scripts.run_fedprox      # FedProx
python -m scripts.run_dp           # bank-level differential privacy
python -m scripts.run_anomaly_ae   # federated autoencoder (evaluated, not deployed)
```

The two anomaly detector experiments have a pre-specified plan with their evaluation and
deployment rule (`results/anomaly_local_if/PLAN.md`, `results/anomaly_ae/PLAN.md`), and
every run writes a manifest file with its run id, code version and settings. To try the pipeline without touching any official output, add
`--output-root <scratch folder>` to `run_all_experiments`.

## 5. Run the dashboard

The backend and the frontend must both be running. Use two terminals from the project folder.

```powershell
# Terminal 1: backend API on port 8000
venv\Scripts\activate
python -m uvicorn src.api.main:app --reload --port 8000
```

```powershell
# Terminal 2: dashboard on port 5173
cd frontend
npm run dev
```

Open http://localhost:5173. If a page says "Service temporarily unavailable", the backend in
terminal 1 is not running. The Predictions page includes sample CSV files and a blank
template for uploads.

## 6. Run the tests

The tests use Python's built-in `unittest`; no extra package is needed.

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

- `test_security_integration.py` and `test_secure_aggregation.py` start a live federated
  run on port 8080 (stop any other federated run first). They rewrite their evidence files in
  `results/` (`security_test_results.json`, `secure_aggregation_test.json`), which the
  dashboard displays.
- The live secure-aggregation test of the autoencoder is skipped unless
  `RUN_LIVE_AE_TEST=1` is set.

## Using a different dataset

The published results, models and dashboard figures use the Kaggle credit card dataset only.
Switching datasets means rerunning the whole pipeline; nothing reported here carries over.

The input features are defined once, in the `DATASET` block of `config/config.py`. Every
part of the pipeline, the API and the dashboard reads them from there.

1. **Describe the data** in `DATASET`:
   - `name` and `target_column` (a 0/1 fraud label).
   - `feature_groups`: the input columns in model order, with a display `label`, an optional
     `role` (`"time"` or `"amount"`, shown in the test-set demonstration) and an `anonymised`
     flag (true for features without business meaning, such as PCA components).
   - `transforms`: per-column steps applied before scaling (`divide`, `log1p`; add new
     operations to `TRANSFORMS` in `src/preprocessing/preprocessing.py`).
2. **Point to the file and dataset-specific settings** in `config/config.py`:
   `RAW_DATA_PATH`; `NON_IID_FEATURE_SKEW_COLUMN` (a numeric column used for the feature-skew
   partition); `NON_IID_LABEL_FRAUD_RATES` (bank fraud rates for label skew); and
   `AE_TARGET_FLAG_RATE` (the anomaly alert budget, re-measured as the central Isolation
   Forest's flag rate on the new training data).
3. **Rerun, in order**, everything in section 4: `run_all_experiments` (splits, scaler,
   tuning, all models), the non-IID comparison and the anomaly detector scripts. Rerun
   `python -m src.models.tune_sgd`, because the SGD settings were tuned for this dataset.
4. **Replace the sample files** `frontend/public/sample_transactions*.csv` with rows of the
   new dataset.

The backend refuses to start when a deployed model or the scaler was fitted on a different
number of features than `DATASET` defines, so a stale model cannot score the new inputs.

## Project structure

```
config/        settings (config.py); keys and certificates are generated (step 3), never committed
src/
  preprocessing/  splits, bank partitions, federated scaler
  models/         local and centralized models, Isolation Forests, autoencoder
  federated/      Flower server and bank clients, payload validation, evaluation
  experiments/    non-IID comparison, anomaly detector evaluations, FedProx comparison
  utils/          evaluation, registry, secure aggregation, differential privacy, logging
  api/            FastAPI backend
scripts/       pipeline runners, key generation, reproducibility check
tests/         unit and live integration tests
models/        trained models, model registry, deployed anomaly detector
results/       result files, plans and run manifests
frontend/      React dashboard (Vite)
```

## Notes and limitations

- The three banks are simulated by partitioning one public dataset. The features are
  anonymised PCA components, so ordinary bank transactions cannot be scored directly.
- The shared feature scaler is computed from each bank's summary statistics (row count, mean
  and sum of squared deviations per feature); no raw data is pooled. Each bank's message is
  validated and logged in the communication log (payload type `scaler_statistics`) when the
  scaler is built. The log included in the repository comes from the reproducibility rerun,
  which reused the existing scaler, so it contains only training-round events. In this
  prototype that exchange runs in one process rather than over the network.
- TLS authenticates the server only (one-way). The server holds every bank's HMAC
  verification key.
- Secure aggregation is opt-in (`SECURE_AGGREGATION=1`); the reported results were trained
  without it.
