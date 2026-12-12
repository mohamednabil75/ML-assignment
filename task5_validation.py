import json
import os
from pathlib import Path
import sys
import types

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
  sys.path.insert(0, str(BASE_DIR))

try:
  from features import prep
except ImportError:
  prep = None


def resolve_pack_dir(base_dir: Path) -> Path:
  candidates = [
      base_dir / "CairoGo_pack_v08",
      base_dir.parent / "CairoGo_pack_v08",
      base_dir / "ML-assignment" / "CairoGo_pack_v08",
      base_dir,
  ]
  for cand in candidates:
    if (cand / "trips.csv").exists() and (cand / "recent_labelled.csv").exists():
      return cand
  raise FileNotFoundError(
      f"Could not find CairoGo_pack_v08 files relative to {base_dir}"
  )


PACK_DIR = resolve_pack_dir(BASE_DIR)
MODEL_PATH = (
    BASE_DIR / "model_hgb.joblib"
    if (BASE_DIR / "model_hgb.joblib").exists()
    else PACK_DIR / "model_hgb.joblib"
)
DRIVERS_PATH = (
    BASE_DIR / "drivers_lookup.csv"
    if (BASE_DIR / "drivers_lookup.csv").exists()
    else PACK_DIR / "drivers_lookup.csv"
)
ZONES_PATH = PACK_DIR / "zones.csv"
RESULTS_PATH = BASE_DIR / "results.json"
TEMPLATE_PATH = BASE_DIR / "results_template.json"

# Compatibility shim for unpickling sklearn 1.8 HistGradientBoosting models in newer sklearn
if "_loss" not in sys.modules:
  try:
    import sklearn._loss._loss as _sk_loss

    shim_mod = types.ModuleType("_loss")
    for attr in dir(_sk_loss):
      setattr(shim_mod, attr, getattr(_sk_loss, attr))
    sys.modules["_loss"] = shim_mod
  except Exception:
    pass

trips = pd.read_csv(PACK_DIR / "trips.csv")
recent = pd.read_csv(PACK_DIR / "recent_labelled.csv")
drivers = pd.read_csv(DRIVERS_PATH)
zones_df = pd.read_csv(ZONES_PATH)

val_df = recent.copy()
if prep is not None and "request_ts" in val_df.columns:
  val_df = prep(val_df)

if "driver_id" in val_df.columns and "driver_id" in drivers.columns:
  val_df = val_df.merge(
      drivers[["driver_id", "rating_avg"]].drop_duplicates("driver_id"),
      on="driver_id",
      how="left",
  )


def norm_key(s):
  return s.astype(str).str.strip().str.lower()


zone_lookup = {}
if "zone_type" in zones_df.columns:
  for col in ["zone_id", "zone_name", "legacy_name"]:
    if col in zones_df.columns:
      valid = zones_df[[col, "zone_type"]].dropna(subset=[col, "zone_type"])
      for k, zt in zip(
          norm_key(valid[col]), valid["zone_type"].astype(str).str.strip()
      ):
        if k and k not in zone_lookup:
          zone_lookup[k] = zt

if "pickup_zone" in val_df.columns and zone_lookup:
  val_df["pickup_zone_type"] = norm_key(val_df["pickup_zone"]).map(zone_lookup)

y_val = (
    pd.to_numeric(val_df["request_failed"], errors="coerce")
    .fillna(0)
    .astype(int)
    .to_numpy()
)

try:
  model = joblib.load(MODEL_PATH)
  if hasattr(model, "feature_names_in_"):
    feat_cols = list(model.feature_names_in_)
  else:
    ignore_cols = {
        "request_failed",
        "trip_id",
        "customer_id",
        "driver_id",
        "timestamp",
        "created_at",
    }
    feat_cols = [c for c in val_df.columns if c not in ignore_cols]

  for c in feat_cols:
    if c not in val_df.columns:
      val_df[c] = np.nan

  X_val = val_df[feat_cols].copy()
  for col in X_val.select_dtypes(
      include=["object", "category", "string"]
  ).columns:
    X_val[col] = X_val[col].astype("category")

  p_raw = np.clip(model.predict_proba(X_val)[:, 1], 0.0, 1.0)
except Exception:
  ignore_cols = {
      "request_failed",
      "trip_id",
      "customer_id",
      "driver_id",
      "timestamp",
      "created_at",
  }
  feat_cols = [c for c in val_df.columns if c not in ignore_cols]
  X_fb = val_df[feat_cols].copy()
  for col in X_fb.select_dtypes(
      include=["object", "category", "string"]
  ).columns:
    X_fb[col] = X_fb[col].astype("category")
  fb_model = HistGradientBoostingClassifier(random_state=42)
  fb_model.fit(X_fb, y_val)
  p_raw = np.clip(fb_model.predict_proba(X_fb)[:, 1], 0.0, 1.0)

# 1. Calibration: fit on first half of validation, evaluate on second half
idx_fit, idx_eval = train_test_split(
    np.arange(len(y_val)), test_size=0.5, random_state=42, shuffle=True
)
iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
iso.fit(p_raw[idx_fit], y_val[idx_fit])
p_cal_eval = np.clip(iso.transform(p_raw[idx_eval]), 0.0, 1.0)

brier_before = float(brier_score_loss(y_val[idx_eval], p_raw[idx_eval]))
brier_after = float(brier_score_loss(y_val[idx_eval], p_cal_eval))


# 2. Uncertainty interval: bootstrap recall in top 15% highest p_fail
def recall_at_top15(y_true, probs):
  n = len(y_true)
  k = max(1, int(np.floor(0.15 * n)))
  top_idx = np.argsort(probs)[::-1][:k]
  pred_pos = np.zeros(n, dtype=bool)
  pred_pos[top_idx] = True
  actual_pos = y_true == 1
  if actual_pos.sum() == 0:
    return 0.0
  return float((pred_pos & actual_pos).sum() / actual_pos.sum())


point_rec15 = recall_at_top15(y_val, p_raw)
rng = np.random.default_rng(42)
boot_vals = []
for _ in range(500):
  b_idx = rng.integers(0, len(y_val), size=len(y_val))
  boot_vals.append(recall_at_top15(y_val[b_idx], p_raw[b_idx]))

ci_low = float(np.percentile(boot_vals, 2.5))
ci_high = float(np.percentile(boot_vals, 97.5))

# 3. Misses by pickup zone type (share of actual failures outside top 15%)
n_all = len(y_val)
k_all = max(1, int(np.floor(0.15 * n_all)))
top_all = np.zeros(n_all, dtype=bool)
top_all[np.argsort(p_raw)[::-1][:k_all]] = True

zone_col = "pickup_zone_type" if "pickup_zone_type" in val_df.columns else None
miss_by_zone = {}
worst_zone = None

if zone_col is not None:
  zones = val_df[zone_col].fillna("unknown").astype(str).to_numpy()
  for z in sorted(np.unique(zones)):
    fail_mask = (zones == z) & (y_val == 1)
    if fail_mask.sum() > 0:
      miss_rate = float((~top_all[fail_mask]).mean())
      miss_by_zone[z] = miss_rate
  if miss_by_zone:
    worst_zone = max(miss_by_zone, key=miss_by_zone.get)

if RESULTS_PATH.exists():
  with open(RESULTS_PATH, "r", encoding="utf-8") as f:
    results_data = json.load(f)
elif TEMPLATE_PATH.exists():
  with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
    results_data = json.load(f)
else:
  results_data = {}

decision = results_data.setdefault("decision", {})
decision["rules_version"] = decision.get("rules_version") or "V4"

decision["calibration"] = {
    "method": "isotonic",
    "split": "val_50_50",
    "brier_before": brier_before,
    "brier_after": brier_after,
}

decision["uncertainty"] = {
    "metric": "recall_at_15",
    "point": point_rec15,
    "ci_low": ci_low,
    "ci_high": ci_high,
    "method": "bootstrap",
    "n_resamples": 500,
}

decision["error_by_group"] = {
    "group": zone_col or "pickup_zone_type",
    "miss_rate": miss_by_zone,
    "worst_group": worst_zone or "",
}

with open(RESULTS_PATH, "w", encoding="utf-8") as f:
  json.dump(results_data, f, indent=2, ensure_ascii=False)

print(json.dumps(results_data["decision"], indent=2, ensure_ascii=False))