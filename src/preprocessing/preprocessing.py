"""
Shared preprocessing for the configured dataset (DATASET in config/config.py).

Every model - local, centralized, federated, and the Random Forest
benchmark - must call `transform()` with the SAME fitted scaler so
that results are comparable and no information leaks from
validation/test into training.

The shared scaler is built federatedly (src/preprocessing/federated_scaler.py):
each bank computes `local_feature_statistics()` on its own training
partition - per-feature count, mean and sum of squared deviations only -
and `scaler_from_statistics()` combines them into the global
StandardScaler. When the banks together hold the whole training portion
this equals `fit_scaler()` on the pooled data, which is kept only as a
verification reference.
"""

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler

import sys
import os

sys.path.insert(
    0,
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)

from config.config import (
    DATASET,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    SHARED_SCALER_PATH,
)

# Transform operations the dataset configuration can name.
TRANSFORMS = {
    "divide": lambda values, value: values / value,
    "log1p": lambda values, value: np.log1p(values),
}


def validate_schema(df):
    missing_columns = [
        col for col in FEATURE_COLUMNS + [TARGET_COLUMN]
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


def engineer_features(df):
    """
    Deterministic feature engineering applied identically everywhere,
    before scaling: the transforms listed in DATASET["transforms"]
    (config/config.py), in order.
    """

    df = df.copy()

    for step in DATASET["transforms"]:
        df[step["column"]] = TRANSFORMS[step["op"]](df[step["column"]], step.get("value"))

    return df


def fit_scaler(train_df):
    """
    Pooled-data StandardScaler. Reference only - the pipeline uses the
    federated scaler from per-bank statistics (see module docstring).
    """

    validate_schema(train_df)

    engineered = engineer_features(train_df)

    scaler = StandardScaler()
    scaler.fit(engineered[FEATURE_COLUMNS])

    return scaler


def local_feature_statistics(df):
    """
    Computed by one bank on its own training partition. Only these
    per-feature aggregates leave the bank: row count, mean and M2 (sum of
    squared deviations from the mean). No row-level values are included.
    """
    validate_schema(df)
    values = engineer_features(df)[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    mean = values.mean(axis=0)
    return {
        "count": int(len(values)),
        "mean": mean.tolist(),
        "m2": ((values - mean) ** 2).sum(axis=0).tolist(),
    }


def scaler_from_statistics(statistics):
    """
    Server side: combines per-bank statistics with the parallel variance
    formula (Chan et al.) into a fitted StandardScaler - population
    variance, exactly as StandardScaler.fit computes it.
    """
    count = 0
    mean = np.zeros(len(FEATURE_COLUMNS))
    m2 = np.zeros(len(FEATURE_COLUMNS))

    for part in statistics:
        n_b = part["count"]
        mean_b = np.asarray(part["mean"], dtype=np.float64)
        m2_b = np.asarray(part["m2"], dtype=np.float64)
        total = count + n_b
        delta = mean_b - mean
        mean = mean + delta * n_b / total
        m2 = m2 + m2_b + delta ** 2 * count * n_b / total
        count = total

    variance = m2 / count
    scale = np.sqrt(variance)
    scale[scale == 0] = 1.0

    scaler = StandardScaler()
    scaler.mean_ = mean
    scaler.var_ = variance
    scaler.scale_ = scale
    scaler.n_samples_seen_ = np.int64(count)
    scaler.n_features_in_ = len(FEATURE_COLUMNS)
    scaler.feature_names_in_ = np.asarray(FEATURE_COLUMNS, dtype=object)
    return scaler


def save_scaler(scaler, path=SHARED_SCALER_PATH):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path=SHARED_SCALER_PATH):
    return joblib.load(path)


def transform(df, scaler):
    """
    Apply feature engineering + the shared fitted scaler.
    Returns (X, y) as float32 / int64 numpy arrays.
    """

    validate_schema(df)

    engineered = engineer_features(df)

    X = scaler.transform(engineered[FEATURE_COLUMNS])
    y = engineered[TARGET_COLUMN].astype(int).values

    return X.astype(np.float32), y.astype(np.int64)


def load_and_transform(file_path, scaler):
    df = pd.read_csv(file_path)
    return transform(df, scaler)
