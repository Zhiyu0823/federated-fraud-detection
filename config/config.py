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

RESULTS_DIR = "results"
MODELS_DIR = "models"
LOGS_DIR = "logs"

SHARED_SCALER_PATH = "models/shared_scaler.pkl"
OBJECTIVE_VALIDATION_PATH = "results/objective_validation.csv"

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
SCENARIO_RESULTS_DIR = f"results/scenarios_multiseed/{SEED_TAG}" if SEED_TAG else "results/scenarios"
SCENARIO_MODELS_DIR = f"models/scenarios_multiseed/{SEED_TAG}" if SEED_TAG else "models/scenarios"
SCENARIO_LOGS_DIR = f"logs/scenarios_multiseed/{SEED_TAG}" if SEED_TAG else "logs/scenarios"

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

# "1" enables hand-rolled pairwise-masking secure aggregation (see
# src/utils/secure_aggregation.py). The server then averages banks
# equally instead of by sample count - see that module's docstring for
# why. Off by default; the official and scenario runs are unaffected.
SECURE_AGGREGATION = os.environ.get("SECURE_AGGREGATION") == "1"

if FL_SCENARIO == "official":
    FL_RESULTS_DIR = RESULTS_DIR
    FL_MODELS_DIR = MODELS_DIR
    FL_LOGS_DIR = LOGS_DIR
else:
    FL_RESULTS_DIR = f"{SCENARIO_RESULTS_DIR}/{FL_SCENARIO}{RUN_SUFFIX}"
    FL_MODELS_DIR = f"{SCENARIO_MODELS_DIR}/{FL_SCENARIO}{RUN_SUFFIX}"
    FL_LOGS_DIR = f"{SCENARIO_LOGS_DIR}/{FL_SCENARIO}{RUN_SUFFIX}"

COMMUNICATION_LOG_PATH = f"{FL_LOGS_DIR}/communication_log.csv"
AUDIT_LOG_PATH = f"{FL_LOGS_DIR}/audit_log.csv"

# ============================================================
# Data splitting
# ============================================================

# Fractions are of the ORIGINAL full dataset.
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.15
# Remaining ~0.65 becomes the training portion, which is then
# partitioned across the simulated banks.

# ============================================================
# Feature schema (Dataset 1 - Kaggle creditcard.csv)
# ============================================================

FEATURE_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)
TARGET_COLUMN = "Class"

# Used to normalize Time into roughly [0, 1] (dataset spans ~2 days).
TIME_NORMALIZATION_SECONDS = 172800

# ============================================================
# Federated learning
# ============================================================

NUM_ROUNDS = 20
SERVER_ADDRESS = "127.0.0.1:8080"

# Fixed threshold used ONLY for per-round monitoring metrics during
# federated training (so round-by-round curves are comparable). The
# OFFICIAL threshold for the final reported score is chosen on
# VALIDATION_PATH after training finishes (see evaluate_federated_final.py).
FEDERATED_MONITOR_THRESHOLD = 0.5

# TLS certificate paths for secure Flower client/server communication
# (NFR-02). Generated by scripts/generate_certs.py.
TLS_CA_CERT_PATH = "config/certs/ca.crt"
TLS_SERVER_CERT_PATH = "config/certs/server.pem"
TLS_SERVER_KEY_PATH = "config/certs/server.key"
USE_TLS = True  # certificates generated via scripts/generate_certs.py

# ============================================================
# Model hyperparameters
# ============================================================

SGD_BASE_PARAMS = dict(
    loss="log_loss",
    penalty="l2",
    alpha=0.0001,
    learning_rate="constant",
    eta0=0.01,
    random_state=RANDOM_STATE,
)
# class_weight is intentionally NOT set here - it must be computed per
# dataset via src.utils.imbalance.compute_dampened_class_weight(y_train)
# and merged in, so each model corrects for its own local imbalance.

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
# Threshold selection (step 10: validation-only, never on test)
# ============================================================

CANDIDATE_THRESHOLDS = sorted(set(
    [round(i / 100, 3) for i in range(5, 100, 5)]
    + [0.96, 0.97, 0.98, 0.99, 0.993, 0.995, 0.997, 0.998, 0.999, 0.9995]
))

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

MODEL_REGISTRY_DIR = "models/registry"
VERSION_INDEX_PATH = "models/registry/version_index.json"

# Two training runs with an identical config fingerprint are treated
# as the SAME version (no new files created). If their F1 differs by
# more than this, it is logged as a reproducibility warning - a fixed
# RANDOM_STATE means identical configs should give near-identical
# results, so a large gap signals real non-determinism to investigate.
REPRODUCIBILITY_F1_TOLERANCE = 0.0005
