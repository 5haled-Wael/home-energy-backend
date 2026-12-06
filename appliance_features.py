"""Shared feature engineering contract for training and app inference."""

import numpy as np
import pandas as pd

UI_RAW_COLS = ["date", "T1", "RH_1", "T2", "RH_2", "T_out", "RH_out"]


def engineer_features(
    df: pd.DataFrame,
    include_raw_env: bool = False,
    include_rh1: bool = True,
) -> pd.DataFrame:
    """Transform raw UI sensor readings and time fields into model features."""
    out = pd.DataFrame(index=df.index)

    out["delta_T_kitchen_out"] = df["T1"] - df["T_out"]
    out["delta_T_living_out"] = df["T2"] - df["T_out"]
    out["delta_T_kitchen_living"] = df["T1"] - df["T2"]
    out["delta_RH_kitchen_out"] = df["RH_1"] - df["RH_out"]
    out["delta_RH_living_out"] = df["RH_2"] - df["RH_out"]
    out["delta_RH_kitchen_living"] = df["RH_1"] - df["RH_2"]

    if include_rh1:
        out["RH_1"] = df["RH_1"]

    if include_raw_env:
        out["T_out"] = df["T_out"]
        out["RH_out"] = df["RH_out"]
        out["T2"] = df["T2"]

    if "date" in df.columns:
        dt = pd.to_datetime(df["date"])
        hour = dt.dt.hour + dt.dt.minute / 60.0
        dow = dt.dt.dayofweek
    else:
        hour = df["hour"].astype(float)
        dow = df["day_of_week"].astype(int)

    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    out["is_weekend"] = (dow >= 5).astype(int)

    return out
