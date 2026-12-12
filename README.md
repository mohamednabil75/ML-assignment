# CairoGo Risk and Decision Project

CairoGo predicts whether a trip request will fail and recommends an operational action while respecting capacity and budget limits.

## Project Overview

The project has three main parts:

1. **Risk prediction** - a HistGradientBoosting model predicts `p_fail` for each trip request.
2. **Decision policy** - each request receives `NO_ACTION`, `CONTACT_CUSTOMER`, `REASSIGN_DRIVER`, or `OFFER_INCENTIVE`.
3. **Deployment** - a FastAPI service serves predictions and decisions, while a Streamlit dashboard summarizes the results.

> Estimated benefits and costs are simulated assumptions, not observed profit.

## Results

- Public holdout requests: 2,958
- Capacity: 443 requests
- Budget: 8,874 EGP
- Actions taken: 340
- Estimated benefit: 10,566 EGP
- Budget used: 8,870 EGP

These values come from `dashboard/summary.json` and `results.json`.

## Project Structure

```text
predict.py                 Generate failure probabilities
policy.py                  Generate operational actions
model_hgb.joblib           Trained HGB model
features.py                Shared input preparation
build_history.py           Build customer history
decisions.csv              Public-holdout decisions
results.json               Validation and policy results

dashboard/
  app.py                   Streamlit dashboard
  summary.json             Dashboard summary

service/
  app.py                   FastAPI service
  Dockerfile               Docker configuration
  requirements.txt         Service dependencies
  test_request.py          Simple API test
```

## Run the Prediction

Use a request CSV as input:

```powershell
python predict.py --input CairoGo_pack_v08\holdout_inputs.csv --output holdout_predictions.csv
```

The output contains:

```text
trip_id,p_fail
```

## Run the Decision Policy

```powershell
python policy.py --input CairoGo_pack_v08\holdout_inputs.csv --predictions holdout_predictions.csv --output decisions.csv --policy proposed --summary dashboard\summary.json
```

The policy respects capacity and budget constraints. Its estimated benefit is stored in `decisions.csv` and `dashboard/summary.json`.

## Run the API

Install the service dependencies:

```powershell
python -m pip install -r service\requirements.txt
uvicorn service.app:app --host 127.0.0.1 --port 8000
```

Test it:

```powershell
python service\test_request.py http://127.0.0.1:8000 CairoGo_pack_v08\holdout_inputs.csv
```

Endpoints:

- `GET /health` - service status
- `POST /predict` - return trip failure probabilities
- `POST /decide` - return actions and the batch summary

Request body:

```json
{
  "records": [
    {
      "trip_id": 123,
      "distance_km": 10.5
    }
  ]
}
```

## Run with Docker

```powershell
docker build -f service\Dockerfile -t cairogo-team .
docker run --rm -p 8000:8000 cairogo-team
```

## Run the Dashboard

Install Streamlit if needed:

```powershell
python -m pip install streamlit
streamlit run dashboard\app.py
```

Open the local URL printed by Streamlit.
