# AgentWeather: 24-hour air quality and weather forecasts for Lahore

[![Feature pipeline](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/hourly.yml/badge.svg)](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/hourly.yml)
[![Training](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/train.yml/badge.svg)](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/train.yml)

An automated system that forecasts AQI, temperature, precipitation (amount and chance of
rain), humidity, UV index and wind (speed and direction) for Lahore 24 hours ahead. New data
comes in every hour, the models are retrained every day, and four agents write the
forecasts, alerts and a weather report, and watch for drift.

Method, full results and known issues are in the [project report](REPORT.md).

| Part | Tools |
|---|---|
| Data | Open-Meteo, OpenWeather, AQICN |
| Models | scikit-learn, statsmodels (SARIMAX), PyTorch (LSTM), SHAP |
| Feature store and model registry | Hopsworks |
| Agents | LangGraph, Groq |
| Automation | GitHub Actions |
| Dashboard | Streamlit with HTML, CSS and JavaScript |

## How it works

1. **Data** – every hour a GitHub Actions job pulls weather and pollution data for Lahore
   (Open-Meteo, with OpenWeather as a backup and AQICN as a reference), builds one row per hour, fills
   short gaps and adds time, lag and rolling features. AQI is calculated with the US EPA
   method from PM2.5 and PM10. Ridge and Random Forest also
   get the weather forecast for the next day.
2. **Feature store** – raw readings and features are saved to Hopsworks. About two years of
   past data (from December 2024) was loaded with the same code.
3. **Models** – each metric is forecast 24 hours ahead and compared against a naive
   baseline (the value 24 hours earlier). Models tried: Ridge, Random Forest, SARIMAX and
   an LSTM. The data is split by time, and every model is scored with RMSE, MAE and R².
4. **Model registry** – for each metric the model with the best validation score is used
   (a switch needs at least a 1% better score).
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

## Results

Scores on validation data (23 Aug – 11 Dec 2026) for the model in use per metric:

| Metric | Model | RMSE | Baseline RMSE | Better than baseline | R² |
|---|---|---|---|---|---|
| AQI | Random Forest | 31.8 | 38.1 | 16% | 0.68 |
| Temperature (°C) | Ridge | 1.23 | 1.34 | 8% | 0.96 |
| Humidity (%) | Random Forest | 6.72 | 7.26 | 8% | 0.81 |
| UV index | Random Forest | 0.202 | 0.225 | 10% | 0.99 |
| Wind speed (m/s) | SARIMAX | 0.67 | 0.87 | 22% | 0.08 |
| Wind direction (°) | Ridge | 73.6 | 75.9 | 3% | – |
| Rain amount (mm) | Ridge | 0.32 | 0.44 | 27% | ≈0 |
| Chance of rain | Ridge | 0.19 | 0.27 | 27% | ≈0 |

On average the forecaster beats the baseline by 15.2% on validation and by 18.4% on the 14
test days (12 – 26 Dec 2026). Temperature, humidity and UV are forecast well on validation,
but temperature was 2% worse than the baseline on the test days. Rain and wind beat the
baseline but still miss most hour-to-hour changes, and sudden smog peaks are often missed. Chance of rain is scored with the Brier score (shown as RMSE).
Scores for every model are in the [report](REPORT.md#53-results).

## Project layout

```
src/agentweather/     data sources, AQI, features, Hopsworks storage, models
scripts/              feature_pipeline.py (hourly), backfill.py, train.py, evaluate_agents.py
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
python scripts/evaluate_agents.py alerts     # evaluate the agents (alerts, drift or llm)
streamlit run app/dashboard.py               # open the dashboard
python -m pytest                             # tests
```
