# LahoreHawa: 24-hour air quality and weather forecasts for Lahore

[![Feature pipeline](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/hourly.yml/badge.svg)](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/hourly.yml)
[![Training](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/train.yml/badge.svg)](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/train.yml)

LahoreHawa is the AgentWeather project for Lahore (_hawa_ is Urdu for air and wind).
It is an automated system that forecasts AQI, temperature, precipitation (amount and chance of
rain), humidity, UV index and wind (speed and direction) for Lahore 24 hours ahead. New data
comes in every hour, the models are retrained every day, and four agents write the
forecasts, alerts and a weather report, and watch for drift.

**Live dashboard: [lahorehawa.streamlit.app](https://lahorehawa.streamlit.app)**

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
   forecasts, how accurate past forecasts were, the weather report, alerts and agent activity,
   drift checks, SHAP explanations and the data analysis.

## Results

Scores on validation data (24 Aug – 13 Dec 2026) for the model in use per metric:

| Metric | Model | RMSE | Baseline RMSE | Better than baseline | R² |
|---|---|---|---|---|---|
| AQI | Random Forest | 31.9 | 38.2 | 17% | 0.68 |
| Temperature (°C) | Random Forest | 0.94 | 1.34 | 30% | 0.98 |
| Humidity (%) | Random Forest | 5.21 | 7.30 | 29% | 0.89 |
| UV index | Random Forest | 0.182 | 0.224 | 19% | 0.99 |
| Wind speed (m/s) | Random Forest | 0.59 | 0.87 | 32% | 0.30 |
| Wind direction (°) | Random Forest | 52.6 | 75.5 | 30% | – |
| Rain amount (mm) | Ridge | 0.31 | 0.44 | 30% | 0.04 |
| Chance of rain | Random Forest | 0.18 | 0.27 | 30% | 0.11 |

On average the forecaster beats the baseline by 27.1% on validation and by 33.1% on the 14
test days (14 – 28 Dec 2026). Part of the gain on the weather metrics comes from Open-Meteo's
own forecast, which is an input. Sudden smog peaks and heavy rain are often missed. Chance of
rain is scored with the Brier score (shown as RMSE).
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

## About

Built by Talha Khattak as an internship project at 10Pearls.
