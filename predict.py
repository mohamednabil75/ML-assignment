import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ZONE_MAPPING = {
    "New Cairo": "New Cairo District",
    "Garden City": "Garden City District",
    "Qalyub": "Qalyub District",
}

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
    out = df.copy()

    for col in ["pickup_zone", "dropoff_zone"]:
        if col in out.columns:
            out[col] = out[col].replace(ZONE_MAPPING)

    if "est_fare" in out.columns:
        fare_num = pd.to_numeric(out["est_fare"], errors="coerce")
        mask_piasters = fare_num > 1000
        fare_num.loc[mask_piasters] = fare_num.loc[mask_piasters] / 100.0
        out["est_fare"] = fare_num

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

    repo_dir = Path(__file__).resolve().parent
    model = joblib.load(repo_dir / "model_hgb.joblib")
    drivers_df = pd.read_csv(repo_dir / "drivers_lookup.csv")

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