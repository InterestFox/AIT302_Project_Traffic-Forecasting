
from pathlib import Path

import numpy as np
import pandas as pd


from config import SHARED_5MIN_FILE as DATA_PATH, CONGESTION_SPEED_MPH

TARGET = "target_congested_next15"
SPEED_THRESHOLD = CONGESTION_SPEED_MPH

# Numerical traffic features
NUMERIC_FEATURES = [
    "flow_t0",
    "flow_lag1",
    "flow_lag2",
    "flow_prev15",
    "flow_last60_avg15",
    "speed_t0",
    "speed_last15",
    "occ_t0",
    "occ_last15",
    "up_flow_last15",
    "up_speed_t0",
    "up_occ_t0",
    "down_flow_last15",
    "down_speed_t0",
    "down_occ_t0",
    "tod_sin1",
    "tod_cos1"
]

# Categorical features
CATEGORICAL_FEATURES = [
    "dow"
]

# Binary features
BINARY_FEATURES = [
    "is_holiday",
    "is_rain"
]

FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
    + BINARY_FEATURES
)


def load_data():
    """Load the shared dataset and retain valid modelling rows."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Original dataset shape: {df.shape}")

    required_columns = FEATURES + [
        TARGET,
        "model_row",
        "split",
        "station_id",
        "time_utc",
        "target_speed_next15",
        "target_same_split"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    # Retain the modelling rows defined by Member A
    df = df.loc[df["model_row"] == 1].copy()

    # Convert timestamps and preserve chronological order
    df["time_utc"] = pd.to_datetime(
        df["time_utc"], utc=True
    )

    df = df.sort_values(
        "time_utc"
    ).reset_index(drop=True)

    # Check missing values
    if df[required_columns].isna().any().any():
        raise ValueError(
            "Missing values detected in modelling rows."
        )

    # Check numerical features
    if not np.isfinite(
        df[NUMERIC_FEATURES + BINARY_FEATURES]
        .to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite feature values detected.")

    # Check duplicated prediction origins
    if df.duplicated(
        subset=["station_id", "time_utc"]
    ).any():
        raise ValueError("Duplicate timestamps detected.")

    # Check station consistency
    if set(df["station_id"]) != {1047}:
        raise ValueError("Unexpected station ID.")

    # Check target values
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Invalid classification labels.")

    df[TARGET] = df[TARGET].astype(int)

    # Verify the congestion definition
    expected_labels = (
        df["target_speed_next15"] < SPEED_THRESHOLD
    ).astype(int)

    if not expected_labels.eq(df[TARGET]).all():
        raise ValueError(
            "Congestion labels do not match the threshold."
        )

    # Check that future target windows do not cross splits
    if not df["target_same_split"].eq(1).all():
        raise ValueError("Target window crosses a split boundary.")

    print(f"Valid modelling rows: {len(df)}")
    print(f"Station ID: {df['station_id'].unique()}")

    return df


def check_data_leakage():
    """Check that target-related columns are excluded."""

    forbidden_columns = [
        "time_utc",
        "time_local",
        "date",
        "station_id",
        "model_row",
        "split"
    ]

    unsafe_features = [
        col for col in FEATURES
        if col.startswith("target_")
        or col in forbidden_columns
    ]

    if unsafe_features:
        raise ValueError(
            f"Unsafe features detected: {unsafe_features}"
        )

    print("Feature leakage check passed.")


def split_data(df):
    """Use the fixed chronological split from Member A."""

    if set(df["split"]) != {"train", "val", "test"}:
        raise ValueError("Unexpected split labels.")

    train = df.loc[df["split"] == "train"].copy()
    val = df.loc[df["split"] == "val"].copy()
    test = df.loc[df["split"] == "test"].copy()

    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("One or more datasets are empty.")

    # Verify chronological separation
    if not (
        train["time_utc"].max() < val["time_utc"].min()
        and val["time_utc"].max() < test["time_utc"].min()
    ):
        raise ValueError("Invalid chronological split.")

    print("\nDataset Split")
    print("-" * 40)
    print(f"Training samples:   {len(train)}")
    print(f"Validation samples: {len(val)}")
    print(f"Testing samples:    {len(test)}")

    return train, val, test


def get_xy(dataset):
    """Separate predictor variables and classification labels."""

    X = dataset[FEATURES].copy()
    y = dataset[TARGET].copy()

    return X, y
