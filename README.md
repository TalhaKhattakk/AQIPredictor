# LahoreHawa: 24-hour air quality and weather forecasts for Lahore

[![Feature pipeline](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/hourly.yml/badge.svg)](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/hourly.yml)
[![Training](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/train.yml/badge.svg)](https://github.com/TalhaKhattakk/AQIPredictor/actions/workflows/train.yml)

**Live dashboard: [lahorehawa.streamlit.app](https://lahorehawa.streamlit.app)** | **Full report: [REPORT.md](REPORT.md)**

![LahoreHawa dashboard with the current AQI and weather in Lahore](docs/images/forecast.jpg)

Lahore has some of its worst air in winter, and it can change within hours. LahoreHawa
(_hawa_ is Urdu for air and wind) forecasts the next 24 hours of air quality and weather for
the city. It is an implementation of the AgentWeather project: the data collection, model
training, forecasts, alerts and reports all run on their own.

**What it forecasts:** AQI, temperature, rain (amount and chance), humidity, UV index and wind
(speed and direction).

**In short**
- Two years of hourly data (18,247 hours from December 2024, none missing) in a Hopsworks Feature Store.
- Four model types compared with a naive baseline. The models in use have a **27% lower error**
  than the baseline on validation data and **33% lower** on the 14 test days.
- Four LangGraph agents that forecast, write alerts, write a weather report and watch for drift.
- GitHub Actions updates the data every hour and retrains the models every day.
- Sudden, extreme smog is still hard to forecast. See [Limitations](#limitations).

## Contents
[How it works](#how-it-works) | [Data](#data) | [Models and results](#models-and-results) |
[Agents](#agents) | [Dashboard](#dashboard) | [Problems and solutions](#problems-and-solutions) |
[Limitations](#limitations) | [Run it yourself](#run-it-yourself) | [Where to find each part](#where-to-find-each-part)

## How it works

```mermaid
flowchart TD
    A["Weather and pollution APIs"] -->|every hour| B["Feature pipeline<br/>GitHub Actions"]
    B --> C[("Hopsworks<br/>Feature Store")]
    C -->|every day| D["Training<br/>5 models compared"]
    D -->|only if better| E[("Hopsworks<br/>Model Registry")]
    C --> F["Four LangGraph agents<br/>Forecast, Alert, Weather Report, Drift"]
    E --> F
    F -.->|drift found| D
    F --> J[("Hopsworks<br/>forecasts, alerts, reports, logs")]
    J --> K["Streamlit dashboard"]
```

| Part | Tools |
|---|---|
| Data | Open-Meteo, OpenWeather, AQICN |
| Models | scikit-learn, statsmodels (SARIMAX), PyTorch (LSTM) |
| Explanations | SHAP |
| Feature Store and Model Registry | Hopsworks |
| Agents | LangGraph, with Groq as the LLM API |
| Automation | GitHub Actions |
| Dashboard | Streamlit, with our own HTML, CSS and JavaScript page |

## Data

| Source | Used for |
|---|---|
| Open-Meteo | weather, UV, pollutants, and weather forecasts made one day ahead |
| OpenWeather | backup for current weather |
| AQICN | reference only: the nearest live station is in Amritsar, 50 km away |

- **One row per hour.** All sources are put on the same hourly grid. If two have a value, the
  first in a fixed order is used.
- **AQI** is calculated from PM2.5 and PM10 with the US EPA method.
- **Missing values** are filled from past values only, so nothing leaks from the future. Every
  filled value is flagged and never used as a training target.
- **Features:** hour, day and month, earlier values (1 to 24 hours back), rate of change, rolling
  averages, and tomorrow's weather as it was forecast the day before.
- **Target:** the value 24 hours later. The newest 24 hours have no target yet and are used only
  for forecasting.

### What the data shows

![Daily AQI over two years, and AQI by hour of the day in each season](notebooks/figures/aqi_time.png)

Air is worst in winter, when AQI averages 193, and best in April, at 99. In winter it peaks
around midnight and is lowest between 3 and 4 PM.

![AQI against wind speed and humidity](notebooks/figures/aqi_drivers.png)

AQI is higher in calm air and, in winter, in humid air. About half of all hours are "unhealthy" or worse, and only
0.2% are "good". The full analysis of all six metrics is in
[notebooks/eda.ipynb](notebooks/eda.ipynb).

## Models and results

Ridge, Random Forest, SARIMAX and an LSTM are compared with the naive baseline, which is the value
24 hours earlier. The data is split by time: training up to 23 August 2026, validation from
24 August to 13 December, and the last 14 days (14 to 28 December) as the test. The best model on
validation is used for each metric.

| Metric | Model in use | RMSE | Baseline RMSE | MAE | R² | Lower error than baseline: validation | Test |
|---|---|---|---|---|---|---|---|
| AQI | Random Forest | 31.9 | 38.2 | 23.0 | 0.68 | 17% | 27% |
| Temperature (°C) | Random Forest | 0.94 | 1.34 | 0.63 | 0.98 | 30% | 33% |
| Humidity (%) | Random Forest | 5.21 | 7.30 | 3.90 | 0.89 | 29% | 29% |
| UV index | Random Forest | 0.18 | 0.22 | 0.07 | 0.99 | 19% | 25% |
| Wind speed (m/s) | Random Forest | 0.59 | 0.87 | 0.41 | 0.30 | 32% | 38% |
| Wind direction (°) | Random Forest | 52.6 | 75.5 | 36.1 | – | 30% | 44% |
| Rain amount (mm) | Ridge | 0.31 | 0.44 | 0.11 | 0.04 | 30% | 29% |
| Chance of rain | Random Forest | 0.18 | 0.27 | 0.06 | 0.11 | 30% | 40% |

RMSE, MAE and R² are on validation data, and percentages are calculated before rounding. These are
the scores of version 4, in use since 29 December 2026. Scores of all five models are in the
[report](REPORT.md#53-results).

- Temperature, humidity and UV are forecast well. Rain amounts are not: R² is close to 0.
- Part of the gain on the weather metrics comes from Open-Meteo's own forecast, which is one of the inputs.
- A new version replaces the current one only if it scores better on the same validation data.

**Live results.** From 24 December to 1 January, 190 live AQI forecasts could be checked. They were
off by 56 points on average, against 78 for the baseline. Most of that error comes from the smog of
24 to 27 December, which was forecast by the first version. Version 4 is at 17 points against 21,
but only over 48 fairly calm hours.

The chart shows the last seven days only, with an average error of 51 points.

![Measured and forecast AQI over the last seven days](docs/images/accuracy.png)

**What the AQI model relies on (SHAP).** Tomorrow's wind matters most, which makes sense because wind
clears smog.

![Ten strongest inputs of the AQI model](docs/images/shap.png)

## Agents

Four agents run as one LangGraph graph after every data update. What they need to remember between
runs is kept in Hopsworks.

| Agent | What it does |
|---|---|
| **Forecast** | Forecasts the next 24 hours for every metric and saves them in the Forecast Ledger. A saved forecast is never changed |
| **Alert** | Fixed rules on all six metrics decide if there is a hazard and how serious it is. An LLM words the message for the public, sensitive groups and outdoor workers |
| **Weather Report** | Writes a short news-style report every morning and after each new alert |
| **Drift** | Compares new data with the training data, and recent forecast errors with the usual ones. Starts an extra training run when drift is too high |

**The LLM is never trusted blindly.** A reply is rejected if it leaves something out or contains a
number that is not in the forecast. Then a backup model is tried, and after that a fixed text is
used, so the alert always goes out.

![Agent activity on the dashboard](docs/images/agents.png)

**How well they work**
- **Alerts:** replayed on 125 past days, the rules caught 47 of 48 days with strong sun, 13 of 16 hot
  days, 19 of 36 rain days and 14 of 26 fog days. None of the 7 heavy rain days were caught. For bad
  air, the alert was there every day, with the right level on 86 of 125.
- **LLM calls:** all 44 logged live calls up to 1 January worked on the first try. Since nothing failed,
  six kinds of failure were caused on purpose, and the alert went out every time.
- **Drift:** of 400 logged checks, 44 were above the limit. The agent started a training run by
  itself on 26 and 27 December, when forecast errors got too high.

![Data drift and model drift on the dashboard](docs/images/drift.png)

Every forecast, LLM call, failed call and drift check is stored in Hopsworks.

## Dashboard

[lahorehawa.streamlit.app](https://lahorehawa.streamlit.app) works on a computer and on a phone. If
nobody has visited for a while, the app is asleep and has to be woken with one click. The first load
can take up to a minute.

| Section | Shows |
|---|---|
| Forecast | current conditions, active alerts, 24-hour forecasts for all six metrics, and the weather report |
| Accuracy | past forecasts against what was measured |
| Agents | what each agent did, all alerts, LLM calls and failed calls |
| Drift | data drift, model drift and past drift events |
| SHAP | the strongest inputs behind each forecast |
| EDA | the main charts of the data analysis |

## Problems and solutions

| Problem | Solution |
|---|---|
| **OpenWeather's pollution history was down** from 19 December, and a download during the outage overwrote the good copy | Switched pollution data to Open-Meteo, then redid the analysis and the scores. The pipeline now stops when its source is missing, and backups are kept |
| **Pollution sources disagree** by up to 3 times in winter | Only one source is used for AQI, in training and live. They are never mixed |
| **No live AQICN station in Lahore.** The old feed still answers, with a reading from February 2025 | AQI is calculated from pollutant data. AQICN is only a reference, and old readings are rejected |
| **GitHub started the "hourly" job only every 4 to 7 hours** | Each run now starts the next one shortly after the next full hour. GitHub's own schedule stays on as a backup |
| **Hourly runs grew from 5 to 40 minutes, and some were stopped** | The Hopsworks library read a table's full save history after every save. It now reads only the newest saves |
| **Hopsworks cannot save tables from Windows** | Saving runs on Linux: on GitHub Actions, or in WSL |
| **Live AQI errors were about four times the validation error** in the late December smog | Tomorrow's weather forecast was added as an input. Validation and test errors fell, but sudden smog is still missed |
| **Rain and fog alerts never fired** | The same weather forecast was added for all metrics, and alert limits were chosen on past forecasts. About half of these days are now caught |
| **The usual drift limit flagged every normal week** | Each metric has its own limit, based on how much past weeks differ |
| **The rain drift check always gave 0 in the dry season** | Dry and wet hours are now counted separately |
| **A model was replaced by an identical one** after six minutes | A new version must now be better by at least 0.1 percentage points |
| **The LLM named the wrong AQI category** in 4 of the first 18 reports | Each category is checked against its AQI value, and wrong replies are rejected |
| **Groq withdrew the Llama models** that were planned | Switched to gpt-oss-120b, with gpt-oss-20b as the backup |
| **The dashboard was slow to open** | Data is kept in memory and refreshed in the background. Later visits open in about a second |

The complete list with dates is in the [report](REPORT.md#11-issues-and-fixes).

## Limitations

- **AQI is an estimate.** It comes from Open-Meteo's pollution model, not from a station in Lahore.
- **Extreme smog is forecast too low.** In live hours above AQI 300, the forecast was worse than the baseline.
- **Rain and fog:** about half of the days are missed, and heavy rain is not recognised.
- **Few live days:** the agents have run since 24 December 2026, so there is little live data to judge them by.
- **Agent log:** when an agent decides that no new alert or report is needed, this is only in the GitHub run log.

## Run it yourself

Needs Python 3.12 and free accounts at Hopsworks and Groq. Keys for OpenWeather and AQICN are optional.

```
git clone https://github.com/TalhaKhattakk/AQIPredictor.git
cd AQIPredictor
python -m venv .venv
.venv\Scripts\activate            # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, add your keys and check them with
`python scripts/check_setup.py --hopsworks`. Saving tables to Hopsworks needs Linux, macOS or WSL.
Run the scripts in this order the first time:

```
python scripts/backfill.py                   # load all past data
python scripts/train.py                      # train, compare and register the models
python scripts/explain.py                    # SHAP explanations of the model in use
python scripts/run_agents.py                 # run the four agents
streamlit run app/dashboard.py               # open the dashboard
```

Other commands:

```
python scripts/feature_pipeline.py           # the hourly update
python scripts/evaluate_agents.py alerts     # evaluate the agents (alerts, drift or llm)
python -m pytest                             # run the tests
```

To run it on GitHub, add `OPENWEATHER_API_KEY`, `AQICN_TOKEN`, `HOPSWORKS_API_KEY`,
`HOPSWORKS_PROJECT` and `GROQ_API_KEY` as repository secrets. The dashboard only needs the two
Hopsworks values.

## Where to find each part

| Part | Where |
|---|---|
| Data sources, cleaning and features | `src/agentweather/sources/`, `pipeline.py`, `features.py`, `aqi.py` |
| Hopsworks tables and model registry | `src/agentweather/store.py`, `registry.py` |
| Past data and hourly update | `scripts/backfill.py`, `scripts/feature_pipeline.py` |
| Models, scores and replacement rule | `src/agentweather/training/`, `scripts/train.py` |
| SHAP explanations | `src/agentweather/explain.py`, `scripts/explain.py` |
| The four agents, alert rules and LLM fallback | `src/agentweather/agents/` |
| Hourly and daily automation | `.github/workflows/hourly.yml`, `train.yml` |
| Dashboard | `app/` |
| Data analysis | `notebooks/eda.ipynb` |
| Tests | `tests/` |
| Settings | `config.yaml` |
| Full report | [REPORT.md](REPORT.md) |

## About

Built by Talha Khattak as an internship project at 10Pearls.
