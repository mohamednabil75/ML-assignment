"""features.py - ONE preparation for the notebook (training) AND predict.py.
Optional organisation, not a required file."""

import pandas as pd

ZONE_MAP = {
    "New Cairo": "New Cairo District",
    "Garden City": "Garden City District",
    "Qalyub": "Qalyub District",
}

FARE_SHIFT_DATE = pd.Timestamp("2026-08-30")
FARE_SHIFT_FACTOR = 100.0

def prep(df: pd.DataFrame) -> pd.DataFrame:
  df = df.copy()
  df["request_ts"] = pd.to_datetime(df["request_ts"], errors="coerce")

  # Task 1a: Zone Mapping
  if ZONE_MAP:
    if "pickup_zone" in df.columns:
      df["pickup_zone"] = df["pickup_zone"].replace(ZONE_MAP)
    if "dropoff_zone" in df.columns:
      df["dropoff_zone"] = df["dropoff_zone"].replace(ZONE_MAP)

  # Tasks 1b & 6: Unification of fare values
  if "est_fare" in df.columns:
    mask_shifted = df["request_ts"] >= FARE_SHIFT_DATE
    df.loc[mask_shifted, "est_fare"] = (
        df.loc[mask_shifted, "est_fare"] / FARE_SHIFT_FACTOR
    )

  # Request-time features
  df["hour"] = df["request_ts"].dt.hour
  return df