import json
import os

TASK5_PATH = "task5_results.json"
RESULTS_PATH = "results.json"

candidate_templates = [
    "results_template.json",
    "resilt_template.json",
]

template_path = None
for p in candidate_templates:
    if os.path.exists(p):
        template_path = p
        break

if os.path.exists(RESULTS_PATH):
    base_path = RESULTS_PATH
elif template_path is not None:
    base_path = template_path
else:
    raise FileNotFoundError("Could not find results.json, results_template.json, or resilt_template.json")

with open(base_path, "r", encoding="utf-8") as f:
    data = json.load(f)

with open(TASK5_PATH, "r", encoding="utf-8") as f:
    t5 = json.load(f)

decision = data.setdefault("decision", {})
decision["rules_version"] = decision.get("rules_version") or "V4"

decision["calibration"] = {
    "method": t5["calibration"]["method"],
    "split": "recent_labelled_50_50",
    "brier_before": t5["calibration"]["brier_before"],
    "brier_after": t5["calibration"]["brier_after"],
}

decision["uncertainty"] = {
    "metric": t5["uncertainty"]["metric"],
    "point": t5["uncertainty"]["point"],
    "ci_low": t5["uncertainty"]["ci_low"],
    "ci_high": t5["uncertainty"]["ci_high"],
    "method": "bootstrap",
    "n_resamples": t5["uncertainty"]["n_resamples"],
}

decision["error_by_group"] = {
    "group": "pickup_zone_type",
    "miss_rate": t5["error_by_group"]["miss_rate_by_zone"],
    "worst_group": t5["error_by_group"]["worst_zone"] or "",
}

with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)

print(f"Wrote Task 5 results into {RESULTS_PATH} (using {base_path})")