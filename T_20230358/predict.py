import argparse
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from features import prep

FEATURE_COLS = [
    "pickup_zone",
    "dropoff_zone",
    "distance_km",
    "surge_multiplier",
    "est_fare",
    "eta_estimate_min",
    "weather",
    "payment_method",
    "service_level",
    "rating_avg",
    "weather_is_missing",
    "rating_is_missing",
]


def repair_raw_inputs(df: pd.DataFrame, drivers_df: pd.DataFrame) -> pd.DataFrame:
    out = prep(df)

    if "rating_avg" not in out.columns:
        drivers_clean = drivers_df[["driver_id", "rating_avg"]].drop_duplicates("driver_id")
        out = out.merge(drivers_clean, on="driver_id", how="left")

    out["weather_is_missing"] = out["weather"].isna().astype(int)
    out["rating_is_missing"] = out["rating_avg"].isna().astype(int)

    for col in FEATURE_COLS:
        if col not in out.columns:
            out[col] = np.nan

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate trip failure probabilities.")
    parser.add_argument("--input", required=True, help="Path to input CSV")
    parser.add_argument("--output", required=True, help="Path to output CSV")
    args = parser.parse_args()

    model = joblib.load(REPO_DIR / "model_hgb.joblib")
    drivers_df = pd.read_csv(REPO_DIR / "drivers_lookup.csv")

    df_in = pd.read_csv(args.input)
    df_feat = repair_raw_inputs(df_in, drivers_df)

    probs = model.predict_proba(df_feat[FEATURE_COLS])[:, 1]
    probs = np.clip(np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)

    out_df = pd.DataFrame({
        "trip_id": df_in["trip_id"],
        "p_fail": probs,
    })
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()