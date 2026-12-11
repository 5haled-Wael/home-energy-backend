# Home Energy Assistant — API

FastAPI service behind the [Home Energy Assistant client](https://github.com/5haled-Wael/EnergyConsumptionPrediction-client). It predicts household appliance energy use from six sensor readings, then turns that into a 24-hour outlook, cost and CO2 estimates, driver attribution and an optional meter check.

`appliance_model_bundle.joblib` and `appliance_features.py` must stay together: the pickled pipeline imports `appliance_features` when it loads, so renaming or moving that module breaks the model.

## Endpoints

- `GET /health` — no input; returns `{"status": "ok"}`.
- `POST /analyze` — input: `T1`, `RH_1`, `T2`, `RH_2`, `T_out`, `RH_out` (kitchen, living room and outdoor temperature in °C and humidity in %), plus `hour` and `day_of_week` or an ISO `timestamp`, and optionally `actual_watts`, `actual_wh_10min`, `tariff_per_kwh`, `peak_tariff_per_kwh`, `co2_kg_per_kwh`; output: `summary` (estimated watts, load band, day percentile, monthly kWh/cost/CO2), `schedule_24h` (hourly outlook, best and peak windows, shift savings), `drivers` (Shapley impact in watts) and `meter_check` when a meter reading is sent.
- `POST /predict` — same input; output: only the core numbers (`typical_wh_10min`, `expected_wh_10min`, `estimated_kw`, `load_band`, `model_name`), kept for older clients.

## Run locally

Needs Python 3.10 or newer (the pinned numpy 2.1 and scikit-learn 1.7 releases require it).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn api:app --reload
```

The API then serves on http://127.0.0.1:8000, with interactive docs at http://127.0.0.1:8000/docs. CORS is open, so the client can call it from any local port.

## Files

- `api.py` — FastAPI app, request model and the three routes.
- `inference.py` — prediction, 24-hour outlook, driver attribution and meter-check logic.
- `appliance_features.py` — the feature-engineering contract shared with training; imported by the model bundle.
- `appliance_model_bundle.joblib` — trained pipeline plus metadata (smearing factor, band thresholds, train/test split dates).
