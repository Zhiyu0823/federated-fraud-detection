"""
Shared preprocessing for Dataset 1 (Kaggle creditcard.csv).

Every model - local, centralized, federated, and the Random Forest
benchmark - must call `transform()` with the SAME fitted scaler
(produced once by `fit_scaler()` on the training portion only) so
that results are comparable and no information leaks from
validation/test/bank partitions into training.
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
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIME_NORMALIZATION_SECONDS,
    SHARED_SCALER_PATH,
)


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
    before scaling:
      - Time -> normalized to roughly [0, 1]
      - Amount -> log1p (heavily right-skewed raw values)
    """

    df = df.copy()

    df["Time"] = df["Time"] / TIME_NORMALIZATION_SECONDS
    df["Amount"] = np.log1p(df["Amount"])

    return df


def fit_scaler(train_df):
    """
    Fit a StandardScaler on the TRAINING portion only.
    Must be called once, before any bank partitioning, and reused
    everywhere else via `load_scaler()` / `transform()`.
    """

    validate_schema(train_df)

    engineered = engineer_features(train_df)

    scaler = StandardScaler()
    scaler.fit(engineered[FEATURE_COLUMNS])

    return scaler


def save_scaler(scaler, path=SHARED_SCALER_PATH):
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
