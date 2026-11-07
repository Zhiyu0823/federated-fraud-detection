"""
Central configuration for the credit-card federated fraud detection project.

Every script (preprocessing, local/centralized/federated training,
evaluation, dashboard) should import settings from here instead of
hardcoding values, so experiments stay reproducible and comparable.
"""

import os

# ============================================================
# Reproducibility
# ============================================================

# Set EXP_SEED to run a multi-seed experiment. Unset keeps the official seed 42.
EXP_SEED_ENV = os.environ.get("EXP_SEED")
RANDOM_STATE = int(EXP_SEED_ENV) if EXP_SEED_ENV else 42
SEED_TAG = f"seed_{RANDOM_STATE}" if EXP_SEED_ENV else None

# Seeds of the repeated multi-seed evaluation. A seed changes the bank
# partitioning and the models' training randomness (shuffling); the
# train / validation / common test split is the same for every seed.
MULTI_SEEDS = [42, 43, 44]

# ============================================================
# Paths
# ============================================================

RAW_DATA_PATH = "data/dataset1/raw/creditcard.csv"
CLEANED_DATA_PATH = "data/dataset1/processed/cleaned_creditcard.csv"

DATASET1_DIR = "data/dataset1/processed"
TRAIN_PATH = "data/dataset1/processed/train.csv"
VALIDATION_PATH = "data/dataset1/processed/validation.csv"
COMMON_TEST_PATH = "data/dataset1/processed/common_test.csv"

OFFICIAL_BANK_DIR = "data/dataset1/processed"

# EXPERIMENT_OUTPUT_ROOT redirects every result/model/log write to a
# separate folder (e.g. a dry run of scripts/run_all_experiments.py), so
# the official outputs the dashboard reads are never touched by tests.
OUTPUT_ROOT = os.environ.get("EXPERIMENT_OUTPUT_ROOT", "")


def _out(path):
    return os.path.join(OUTPUT_ROOT, path) if OUTPUT_ROOT else path


RESULTS_DIR = _out("results")
MODELS_DIR = _out("models")
LOGS_DIR = _out("logs")

OBJECTIVE_VALIDATION_PATH = f"{RESULTS_DIR}/objective_validation.csv"

# Identifies one invocation of scripts/run_all_experiments.py; every log
# row, result manifest and registry entry written during it carries it.
RUN_ID = os.environ.get("RUN_ID", "")

# ============================================================
# Institutional partitioning and experimental scenarios
# ============================================================

NUM_CLIENTS = 3
BANK_NAMES = ["bank_a", "bank_b", "bank_c"]

# Scenario modes. Only the partition differs between them; the source data,
# splits, preprocessing, model family, seed, rounds, aggregation, threshold
# procedure and final common test set are shared.
#   iid              - controlled baseline (official partitions, unchanged)
#   non_iid_quantity - unequal institutional sizes (20%, 50%, 30%)
#   non_iid_label    - different fraud prevalences (0.05%, 0.17%, 0.25%)
#   non_iid_feature  - Amount-based feature skew across institutions
#   non_iid_combined - quantity + label + feature skew together; a deliberate
#                      stress test, not the only definition of non-IID
SCENARIO_MODES = [
    "iid",
    "non_iid_quantity",
    "non_iid_label",
    "non_iid_feature",
    "non_iid_combined",
]

# Used by make_splits.py for the official IID partitions.
PARTITION_MODE = "iid"

NON_IID_SIZE_RATIOS = [0.20, 0.50, 0.30]
NON_IID_LABEL_FRAUD_RATES = [0.0005, 0.0017, 0.0025]
NON_IID_FEATURE_SKEW_COLUMN = "Amount"

# Which federated run is being executed:
#   "official" (default) - the existing official run; writes to results/,
#                          models/, logs/ and the model registry, unchanged.
#   a scenario name      - writes only to that scenario's folders.
#                          The registry is never touched by scenario runs.
FL_SCENARIO = os.environ.get("FL_SCENARIO", "official")
if FL_SCENARIO != "official" and FL_SCENARIO not in SCENARIO_MODES:
    raise ValueError(f"Unknown FL_SCENARIO {FL_SCENARIO!r}")

SCENARIO_DATA_DIR = f"data/dataset1/scenarios_multiseed/{SEED_TAG}" if SEED_TAG else "data/dataset1/scenarios"
SCENARIO_RESULTS_DIR = _out(f"results/scenarios_multiseed/{SEED_TAG}" if SEED_TAG else "results/scenarios")
SCENARIO_MODELS_DIR = _out(f"models/scenarios_multiseed/{SEED_TAG}" if SEED_TAG else "models/scenarios")
SCENARIO_LOGS_DIR = _out(f"logs/scenarios_multiseed/{SEED_TAG}" if SEED_TAG else "logs/scenarios")

if FL_SCENARIO == "official" or (FL_SCENARIO == "iid" and not SEED_TAG):
    BANK_DATA_DIR = OFFICIAL_BANK_DIR
else:
    BANK_DATA_DIR = f"{SCENARIO_DATA_DIR}/{FL_SCENARIO}"

BANK_TRAIN_PATHS = {
    bank: f"{BANK_DATA_DIR}/{bank}_train.csv" for bank in BANK_NAMES
}

# Class-weight strategy for the robustness experiments:
#   "per_bank" (default) - each bank computes its own weight, as in the
#                           official and scenario runs.
#   "global"              - all banks use one weight computed from the
#                           federation-wide fraud rate. Tests whether
#                           inconsistent local objectives under label skew
#                           explain the fragility seen in the scenario study.
CLASS_WEIGHT_MODE = os.environ.get("CLASS_WEIGHT_MODE", "per_bank")

# Tags a run's output folders so experiment variants (e.g. global class
# weight) never overwrite the scenario or official results they are
# compared against. The underlying bank partitions are reused unchanged.
FL_RUN_TAG = os.environ.get("FL_RUN_TAG")
RUN_SUFFIX = f"_{FL_RUN_TAG}" if FL_RUN_TAG else ""

# "1" enables pairwise-masking secure aggregation (src/utils/secure_aggregation.py):
# banks send fixed-point, modulo-2^64 masked sample-weighted updates and the
# server only ever sees their sum, which is the same FedAvg weighted average
# (to ~1e-11). Requires all banks in every round. Off by default; the
# official and scenario results were produced without it.
SECURE_AGGREGATION = os.environ.get("SECURE_AGGREGATION") == "1"

# Model family of the controlled Local / Centralized / Federated comparison:
#   "sgd" (default) - SGD logistic regression; the official model.
#   "mlp"           - small MLP extension experiment (added after the SGD
#                     results were known and reported in full, never as a
#                     replacement). Writes only to its own folders, so the
#                     SGD results, logs and registry are never touched.
#   "ae"            - federated autoencoder anomaly detector (post-hoc design
#                     change, results/anomaly_ae/PLAN.md); unsupervised, run
#                     with AE_BOTTLENECK set, writes to "<scenario>_ae_b<k>".
MODEL_FAMILY = os.environ.get("MODEL_FAMILY", "sgd")
if MODEL_FAMILY not in ("sgd", "mlp", "ae"):
    raise ValueError(f"Unknown MODEL_FAMILY {MODEL_FAMILY!r}")
FAMILY_LABEL = MODEL_FAMILY.upper()
AE_BOTTLENECK = int(os.environ["AE_BOTTLENECK"]) if MODEL_FAMILY == "ae" else None
FAMILY_SUFFIX = "" if MODEL_FAMILY == "sgd" else (
    f"_ae_b{AE_BOTTLENECK}" if MODEL_FAMILY == "ae" else f"_{MODEL_FAMILY}")

# Autoencoder settings, fixed in results/anomaly_ae/PLAN.md before any AE run.
AE_HIDDEN = 16
AE_BOTTLENECK_GRID = [4, 8]
AE_PARAMS = dict(activation="relu", solver="adam", learning_rate_init=0.001, batch_size=256, alpha=0.0001)
AE_MAX_ROUNDS = 40
AE_MONITOR_SHARE = 0.2
# Alert budget: the central Isolation Forest's default flag rate on train.csv.
AE_TARGET_FLAG_RATE = 0.037301
AE_HISTOGRAM_EDGES = (1e-4, 1e4, 1601)  # log-spaced, 200 per decade

# Federated optimisation strategy:
#   "fedavg" (default) - the official runs.
#   "fedprox"          - extension experiment: each bank adds the proximal
#                        term mu/2 * ||w - w_global||^2 to its local objective
#                        (src/models/sgd_training.py). Aggregation is still
#                        FedAvg. Writes only to its own "_fedprox_mu<mu>"
#                        folders; mu is chosen on validation by
#                        scripts/run_fedprox.py from FEDPROX_MU_GRID.
FL_STRATEGY = os.environ.get("FL_STRATEGY", "fedavg")
if FL_STRATEGY not in ("fedavg", "fedprox"):
    raise ValueError(f"Unknown FL_STRATEGY {FL_STRATEGY!r}")
FEDPROX_MU_GRID = [0.001, 0.01, 0.1]
FEDPROX_MU = float(os.environ["FEDPROX_MU"]) if FL_STRATEGY == "fedprox" else 0.0
# Rows per partial_fit chunk between proximal pulls (see train_one_epoch_proximal).
FEDPROX_CHUNK_ROWS = 256
STRATEGY_SUFFIX = "" if FL_STRATEGY == "fedavg" else f"_fedprox_mu{FEDPROX_MU:g}"

# Differential-privacy extension experiment (src/utils/differential_privacy.py):
# set DP_EPSILON to clip each bank's update to DP_CLIP_NORM and add Gaussian
# noise calibrated to (DP_EPSILON, DP_DELTA) over all rounds - a bank-level
# guarantee, not record-level. Grid and constants fixed before any DP run;
# DP_CLIP_NORM sits above the measured typical one-round update (~0.5).
DP_EPSILON = float(os.environ["DP_EPSILON"]) if os.environ.get("DP_EPSILON") else None
DP_DELTA = 1e-5
DP_CLIP_NORM = 1.0
DP_EPSILON_GRID = [1, 3, 10, 30, 100, 300, 1000]
if DP_EPSILON is not None:
    STRATEGY_SUFFIX += f"_dp_eps{DP_EPSILON:g}"

if FL_SCENARIO == "official" and (FL_STRATEGY != "fedavg" or DP_EPSILON is not None or MODEL_FAMILY == "ae"):
    # FedProx is a scenario-run extension; a process without a scenario (e.g.
    # an experiment driver) gets isolated folders so nothing official is touched.
    FL_RESULTS_DIR = f"{RESULTS_DIR}/official{STRATEGY_SUFFIX}"
    FL_MODELS_DIR = f"{MODELS_DIR}/official{STRATEGY_SUFFIX}"
    FL_LOGS_DIR = f"{LOGS_DIR}/official{STRATEGY_SUFFIX}"
elif FL_SCENARIO == "official":
    FL_RESULTS_DIR = RESULTS_DIR if MODEL_FAMILY == "sgd" else f"{RESULTS_DIR}/{MODEL_FAMILY}"
    FL_MODELS_DIR = MODELS_DIR if MODEL_FAMILY == "sgd" else f"{MODELS_DIR}/{MODEL_FAMILY}"
    FL_LOGS_DIR = LOGS_DIR if MODEL_FAMILY == "sgd" else f"{LOGS_DIR}/{MODEL_FAMILY}"
else:
    FL_RESULTS_DIR = f"{SCENARIO_RESULTS_DIR}/{FL_SCENARIO}{RUN_SUFFIX}{FAMILY_SUFFIX}{STRATEGY_SUFFIX}"
    FL_MODELS_DIR = f"{SCENARIO_MODELS_DIR}/{FL_SCENARIO}{RUN_SUFFIX}{FAMILY_SUFFIX}{STRATEGY_SUFFIX}"
    FL_LOGS_DIR = f"{SCENARIO_LOGS_DIR}/{FL_SCENARIO}{RUN_SUFFIX}{FAMILY_SUFFIX}{STRATEGY_SUFFIX}"

COMMUNICATION_LOG_PATH = f"{FL_LOGS_DIR}/communication_log.csv"
AUDIT_LOG_PATH = f"{FL_LOGS_DIR}/audit_log.csv"

# Every federated round's global model is kept (global_round_01.pkl ...),
# so the final model can be selected on validation data and traced.
FL_CHECKPOINT_DIR = f"{FL_MODELS_DIR}/checkpoints"

# The shared scaler is built from per-bank aggregate statistics (see
# src/preprocessing/federated_scaler.py), so each partition set has its
# own. Run tags (e.g. globalweight) reuse their scenario's scaler.
if FL_SCENARIO == "official":
    SHARED_SCALER_PATH = f"{MODELS_DIR}/shared_scaler.pkl"
    COORDINATION_DIR = f"{MODELS_DIR}/coordination"
else:
    SHARED_SCALER_PATH = f"{SCENARIO_MODELS_DIR}/{FL_SCENARIO}/shared_scaler.pkl"
    COORDINATION_DIR = f"{SCENARIO_MODELS_DIR}/{FL_SCENARIO}/coordination"

# Server-published federation-wide class weight, built from per-bank
# label counts only (src/federated/class_weight_coordination.py).
GLOBAL_CLASS_WEIGHT_PATH = f"{COORDINATION_DIR}/global_class_weight.json"
SCALER_STATISTICS_PATH = f"{COORDINATION_DIR}/scaler_statistics.json"

# ============================================================
# Data splitting
# ============================================================

# Fractions are of the ORIGINAL full dataset.
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.15
# Remaining ~0.65 becomes the training portion, which is then
# partitioned across the simulated banks.

# ============================================================
# Dataset and feature schema (Dataset 1 - Kaggle creditcard.csv)
# The one place the input features are defined; everything else reads
# FEATURE_COLUMNS / TARGET_COLUMN / DATASET. For another dataset, see the
# README section "Using a different dataset".
# ============================================================

DATASET = {
    "name": "Credit Card Fraud Dataset",
    # One line under the name on the Dataset page.
    "summary": "PCA-based transaction features",
    "target_column": "Class",
    # The model's input order is these columns, group by group.
    #   role        the column the dashboard shows as a transaction's time or amount
    #   anonymised  True when the values carry no business meaning (here PCA
    #               components): explanations then describe model influence only
    "feature_groups": [
        {"label": "Time", "columns": ["Time"], "role": "time", "anonymised": False,
         "description": "Seconds elapsed since the first transaction in the dataset"},
        {"label": "V1–V28", "columns": [f"V{i}" for i in range(1, 29)], "role": None, "anonymised": True,
         "description": "Anonymised PCA components"},
        {"label": "Amount", "columns": ["Amount"], "role": "amount", "anonymised": False,
         "description": "Transaction amount (currency not stated)"},
    ],
    # Applied in this order before scaling (src/preprocessing/preprocessing.py).
    "transforms": [
        # Time into roughly [0, 1]: the dataset spans about two days (172,800 s).
        {"column": "Time", "op": "divide", "value": 172800},
        # Amount is heavily right-skewed.
        {"column": "Amount", "op": "log1p"},
    ],
}

FEATURE_COLUMNS = [column for group in DATASET["feature_groups"] for column in group["columns"]]
TARGET_COLUMN = DATASET["target_column"]
DATASET_NAME = DATASET["name"]
# {"time": "Time", "amount": "Amount"}: columns the dashboard shows by name.
FEATURE_ROLES = {group["role"]: group["columns"][0] for group in DATASET["feature_groups"] if group["role"]}

# ============================================================
# Federated learning
# ============================================================

# FL_NUM_ROUNDS shortens a dry run; official runs use 20.
NUM_ROUNDS = int(os.environ.get("FL_NUM_ROUNDS", "20"))
SERVER_ADDRESS = "127.0.0.1:8080"

# Training budget shared by the controlled SGD comparison: Local and
# Centralized SGD train for up to MAX_EPOCHS passes over their data, the
# federated model for NUM_ROUNDS rounds of one local pass each. All three
# keep the epoch/round with the best validation CHECKPOINT_SELECTION_METRIC.
MAX_EPOCHS = NUM_ROUNDS
CHECKPOINT_SELECTION_METRIC = "PR-AUC"

# Fixed threshold for the in-sample training metrics each bank reports
# per round (telemetry only). Official thresholds are chosen on
# VALIDATION_PATH after training (see src/utils/evaluation.py).
FEDERATED_MONITOR_THRESHOLD = 0.5

# TLS certificate paths for secure Flower client/server communication
# (NFR-02). Generated by scripts/generate_certs.py.
TLS_CA_CERT_PATH = "config/certs/ca.crt"
TLS_SERVER_CERT_PATH = "config/certs/server.pem"
TLS_SERVER_KEY_PATH = "config/certs/server.key"
USE_TLS = True  # certificates generated via scripts/generate_certs.py

# Payload validation (src/federated/payload_validation.py): the largest
# accepted L2 distance between a bank's returned parameters and the global
# model it started the round from. Measured one-round updates are <= ~2
# (first round from initialisation ~5), so 25 only stops extreme or
# malformed updates - a basic safeguard, not poisoning protection.
MAX_UPDATE_DELTA_NORM = 25.0

# ============================================================
# Model hyperparameters
# ============================================================

# Chosen by the predetermined 6-configuration validation grid in
# src/models/tune_sgd.py (best validation PR-AUC; results/tuning/sgd_grid.csv).
# The top four configurations were within 0.003 PR-AUC of each other.
SGD_BASE_PARAMS = dict(
    loss="log_loss",
    penalty="l2",
    alpha=0.0001,
    learning_rate="constant",
    eta0=0.001,
    random_state=RANDOM_STATE,
)
# class_weight is intentionally NOT set here - it must be computed per
# dataset via src.utils.imbalance.compute_dampened_class_weight(y_train)
# and merged in, so each model corrects for its own local imbalance.

# MLP extension (MODEL_FAMILY="mlp"). Architecture fixed BEFORE any test
# result was seen, by a validation-only check (one seed): centralized
# validation PR-AUC was 0.872 for (16,) and 0.873 for (32, 16). The rule
# declared in advance - differences under 0.005 count as a tie, ties go to
# the smaller model (fewer parameters to transmit) - selects (16,).
# Class imbalance uses the same dampened weights as SGD, as sample weights.
MLP_PARAMS = dict(
    hidden_layer_sizes=(16,),
    activation="relu",
    solver="adam",
    alpha=0.0001,
    learning_rate_init=0.001,
    random_state=RANDOM_STATE,
)

RF_PARAMS = dict(
    n_estimators=100,
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1,
)

ISOLATION_FOREST_PARAMS = dict(
    n_estimators=200,
    contamination="auto",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

# ============================================================
# Threshold selection (validation-only, never on test)
# ============================================================

# Candidate thresholds come from the validation precision-recall curve
# (every distinct score), so no fixed list can cap the choice. The
# official threshold maximises validation F1. The matched-recall
# analysis instead takes, for every model, the highest threshold whose
# validation recall is at least MATCHED_RECALL_TARGET, so false-positive
# rates are compared at (approximately) the same fraud detection rate.
MATCHED_RECALL_TARGET = 0.75

# Bump when the training/evaluation procedure changes in a way that makes
# results incomparable with earlier ones. v2: PR-curve thresholds,
# validation-selected epoch/round, equal data and epoch budget.
EVALUATION_PROTOCOL_VERSION = "v2"

BOOTSTRAP_ITERATIONS = 2000

# ============================================================
# Official success criteria (frozen - do not change casually)
# ============================================================

TARGET_F1 = 0.60
TARGET_FPR_REDUCTION_PERCENT = 15.0

# ============================================================
# Model versioning / registry (see src/utils/model_registry.py)
# ============================================================

# Bump this manually whenever preprocessing.py's logic changes in a
# way that affects the trained features (new engineered feature,
# different scaling, etc.) - it is part of what defines a "version".
PREPROCESSING_VERSION = "v1"

# Describes the imbalance-handling METHOD (see src/utils/imbalance.py).
# The actual computed class_weight values differ per dataset/bank, but
# the method is a fixed part of the model's configuration.
CLASS_WEIGHT_METHOD = "sqrt_dampened_balanced"

MODEL_REGISTRY_DIR = f"{MODELS_DIR}/registry"
VERSION_INDEX_PATH = f"{MODEL_REGISTRY_DIR}/version_index.json"

# Two training runs with an identical config fingerprint are treated
# as the SAME version (no new files created). If their F1 differs by
# more than this, it is logged as a reproducibility warning - a fixed
# RANDOM_STATE means identical configs should give near-identical
# results, so a large gap signals real non-determinism to investigate.
REPRODUCIBILITY_F1_TOLERANCE = 0.0005
