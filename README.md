# AQIPredictor

24-hour forecast of air quality and weather for Lahore: AQI, temperature, precipitation
(amount and chance of rain), humidity, UV index and wind (speed and direction).

Work in progress. Details, results and known issues are in the [project report](REPORT.md).

## How it works

1. **Data** – every hour a GitHub Actions job pulls weather and pollution data for Lahore
   (Open-Meteo, plus current weather from OpenWeather), builds one row per hour, fills
   short gaps and adds time, lag and rolling features. AQI is calculated with the US EPA
   method from PM2.5 and PM10.
2. **Feature store** – raw readings and features are saved to Hopsworks. About two years of
   past data (from December 2024) was loaded with the same code.
3. **Models** – each metric is forecast 24 hours ahead and compared against a naive
   baseline (the value 24 hours earlier). Models tried: Ridge, Random Forest, SARIMAX and
   an LSTM. The data is split by time, and every model is scored with RMSE, MAE and R².
4. **Model registry** – for each metric the model with the best validation score is used.
   This bundle is saved to the Hopsworks Model Registry, and a newly trained one replaces it
   only if it scores better on the same validation data. Training runs every day.
5. **Explanations** – SHAP shows which inputs each model relies on, and the strongest inputs
   are saved with every forecast.
6. **Agents** – a LangGraph graph runs after each data update. The Forecast
   Agent writes the next 24 hours to a forecast ledger. The Alert Agent checks them against
   fixed hazard rules, and an LLM (Groq) words the warnings for the public, sensitive groups
   and outdoor workers, with fixed texts if it fails. The Weather Report Agent writes a
   short news-style report every morning and after each new alert. The Drift Agent
   compares live data and recent forecast errors with what the model was trained on, logs
   drift, and can start an extra training run. Every LLM call is logged.
7. **Dashboard** – a page in HTML, CSS and JavaScript, served by Streamlit, shows the
   forecasts, the weather report, alerts and agent activity, drift checks, SHAP explanations and the data analysis.

## Results so far

Validation data (18 Aug – 5 Dec 2026), best model per metric:

| Metric | Best model | RMSE | Baseline RMSE | Better than baseline | R² |
|---|---|---|---|---|---|
| AQI | LSTM | 33.3 | 37.6 | 11% | 0.65 |
| Temperature (°C) | Ridge | 1.21 | 1.31 | 8% | 0.96 |
| Humidity (%) | Random Forest | 6.22 | 6.77 | 8% | 0.84 |
| UV index | Random Forest | 0.215 | 0.255 | 16% | 0.99 |
| Wind speed (m/s) | SARIMAX | 0.68 | 0.88 | 23% | 0.09 |
| Wind direction (°) | Ridge | 75.3 | 76.9 | 2% | – |
| Rain amount (mm) | Ridge | 0.40 | 0.55 | 27% | ≈0 |
| Chance of rain | Ridge | 0.19 | 0.26 | 26% | ≈0 |

Temperature, humidity and UV are forecast well. Rain and wind beat the baseline but still
miss most hour-to-hour changes. Chance of rain is scored with the Brier score (shown as RMSE).
Full scores for every model, including the newest 14 days, are written to `artifacts/scores.csv`.

## Project layout

```
src/agentweather/     data sources, AQI, features, Hopsworks storage, models
scripts/              feature_pipeline.py (hourly), backfill.py, train.py, check_setup.py
app/                  dashboard: dashboard.py (Streamlit), page/ (HTML, CSS, JavaScript)
notebooks/eda.ipynb   exploratory analysis of the six metrics
tests/                pytest tests
.github/workflows/    hourly feature pipeline, daily training
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API keys, then check them with
`python scripts/check_setup.py`.

Saving to Hopsworks needs Linux or macOS (or WSL on Windows); GitHub Actions runs on Linux.

## Running

```
python scripts/feature_pipeline.py           # last few days, saved to Hopsworks
python scripts/backfill.py                   # all past data
python scripts/train.py                      # train, score, and update the registry if better
python scripts/explain.py                    # SHAP charts for the model in use
python scripts/run_agents.py                 # run the agents
streamlit run app/dashboard.py               # open the dashboard
python -m pytest                             # tests
```
