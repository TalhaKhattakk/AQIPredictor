# LahoreHawa: Project Report

_Work in progress, last updated 1 January 2027._

LahoreHawa is the AgentWeather project for Lahore, built by Talha Khattak as an internship project at 10Pearls. _Hawa_ is Urdu for air and wind.

**Repository:** https://github.com/TalhaKhattakk/AQIPredictor
**Dashboard:** https://lahorehawa.streamlit.app
**City:** Lahore, Pakistan (31.52° N, 74.36° E, Asia/Karachi)

---

## 1. Summary
LahoreHawa forecasts AQI, temperature, rain, humidity, UV index and wind for Lahore 24 hours ahead. GitHub Actions collects the data, trains the models daily and runs four LangGraph agents. Data, logs and models are kept in Hopsworks.

The model in use beats the naive baseline (the value 24 hours ago) by 27.1% on average on validation and 33.1% on the 14 test days. Temperature, humidity and UV are forecast well, AQI and wind moderately, and rain amounts poorly. Extreme smog is still hard to forecast: over the first 190 live hours the AQI forecast was off by 56 points on average, against 78 for the baseline (5.8). In an evaluation of the agents, alerts for unhealthy air and strong sun worked, alerts for rain and fog had to be fixed and now catch about half of the days, and every LLM failure caused on purpose was handled. The dashboard is online at https://lahorehawa.streamlit.app.

## 2. Data sources
| Source | Used for | Live / history | Notes |
|---|---|---|---|
| OpenWeather Current Weather | backup for temperature, humidity, wind, precipitation | live | free tier has no weather history |
| OpenWeather Air Pollution | not used now; can be switched on in `config.yaml` | live + history | history service down since at least 19 Dec 2026 |
| AQICN | reference AQI from the nearest ground station | live | no live Lahore station, nearest is Amritsar (50 km) |
| Open-Meteo | weather, UV and pollutants (PM2.5, PM10, O₃, NO₂, SO₂, CO → US EPA AQI) | live + history | no key |

## 3. Feature pipeline
### 3.1 Fusion and time alignment
All sources go onto one UTC hourly grid. For each field the first source that has a value wins:

- **Pollutants:** Open-Meteo only, for both history and live data. If it is missing the run stops, because switching source would change the AQI (see below).
- **Weather and UV:** Open-Meteo, then OpenWeather's current reading (no UV). Open-Meteo leads because OpenWeather has no free weather history, and training and live data should come from the same place.
- **AQICN:** kept separate and never mixed into the Lahore AQI, because the station is 50 km away.

**Why the pollution sources are not mixed.** They disagree strongly in winter. Monthly mean PM2.5 (µg/m³):

| Month | OpenWeather | Open-Meteo |
|---|---|---|
| Jan 2025 | 372 | 128 |
| Jul 2025 | 38 | 53 |
| Jan 2026 | 289 | 152 |
| Jul 2026 | 48 | 66 |

OpenWeather was the first choice, but its history service failed from 19 December (HTTP 502/504). On 21 December pollution was switched to Open-Meteo, which has the full 2 years without gaps.

There is no live Lahore ground station in AQICN to say which source is closer to the truth. The AQI here is a modelled estimate, and its winter values are much lower than OpenWeather's.

AQI is the US EPA index (2024 breakpoints) from PM2.5 and PM10 after NowCast averaging, capped at 500.
### 3.2 Imputation strategy
Used only when no source has a value:

1. Rain is set to 0.
2. The first 3 hours of a gap take the last known value (not UV, which changes too fast).
3. After that, the same hour on the previous day, then the last known value.

Only past values are used, so nothing leaks from the future and live runs fill gaps the same way as history. Every filled value is flagged, and filled values are never used as targets.

This order was tested while OpenWeather was the source, by hiding known values in 484 gaps of 6 to 48 hours. Mean absolute error for PM2.5 was 35.8 with this method, against 43.6 for scaled and 62.7 for raw Open-Meteo values.

The current 2-year history has no gaps, so nothing in it is filled in. The rules matter for live runs.
### 3.3 Engineered features
- **Time (local):** hour, day, month, day of week, sin/cos of hour and day of year.
- **Lags:** 1, 2, 3, 6, 12 and 24 hours.
- **Rate of change:** 1 and 3 hours.
- **Rolling mean and standard deviation:** 3, 6 and 24 hours; 24-hour rain total.
- **Wind:** stored as u/v parts so direction has no jump at 359° to 0°.
### 3.4 Weather outlook
Ridge and Random Forest also see tomorrow's weather as it was forecast a day ahead (temperature, humidity, rain, wind, pressure and cloud cover, from Open-Meteo's archive of earlier forecast runs). Smog builds up in calm air and clears with wind and rain, which today's readings alone cannot show.

- **Inputs:** the value at the forecast hour, and the average of the 24 hours up to it.
- **No leaking:** past hours use the forecast made the day before, never the weather that really came. One small difference remains: a forecast run is published a few hours after it starts, so past data can be a few hours fresher than live data. Using forecasts that are a full day older changed the error by less than 2 AQI points.
- **If it is missing:** today's weather is used instead, so the forecast still runs.
- **Storage:** table `weather_outlook`, one row per hour.
- **Used for:** AQI since 27 December, and all metrics since 28 December (5.6, 5.7). SARIMAX and the LSTM do not use it.
### 3.5 Backfill and targets
The backfill covers 1 Dec 2024 to 21 Dec 2026 with the same code as the hourly run: 17,985 hourly rows with no gaps, missing features or duplicates. Each target is the value 24 hours later. The newest 24 rows have no target and are used only for forecasting.

## 4. Exploratory data analysis
Full analysis with charts: `notebooks/eda.ipynb`. Figures are saved in `notebooks/figures/`.

| Metric | Main pattern | Correlation with value 24 h later | Naive MAE |
|---|---|---|---|
| AQI | Winter average 193, May–Sep 138, lowest in April (99). In winter it peaks around midnight and is lowest at 15:00–16:00. Worse with calm wind and high humidity | 0.70 | 30.0 |
| Temperature | Smooth daily and yearly cycles, from 12 °C (Jan) to 33 °C (Jun) | 0.97 | 1.39 °C |
| Rain | 5.3% of hours, mostly in the Jul–Aug monsoon; amounts very skewed | 0.09 | 0.16 mm |
| Humidity | High in monsoon and winter fog, low in Apr–May; opposite of temperature through the day | 0.90 | 7.2 % |
| UV index | Set by the sun: 0 at night, noon peak from about 4 (Dec) to 8.5 (Jun) | 0.96 | 0.19 |
| Wind | Light (1–2 m/s), calmest in winter; mostly from E and WNW | 0.36 (speed) | 0.79 m/s |

Other findings:

- **AQI levels:** about half of all hours are "unhealthy" or worse, and only 0.2% are "good". AQI is at the 500 cap in 0.2% of hours.
- **Two kinds of extreme day:** winter peaks come from PM2.5 (smog). Every hour above 300 in May–July comes from PM10, most likely dust.
- **What drives AQI:** AQI 24 hours ahead is most linked to current PM2.5 (0.72) and AQI (0.70). It rises with humidity (0.38) and pressure (0.36) and falls with temperature (−0.47) and wind speed (−0.30).

What this means for modelling:

- **Baseline:** the naive baseline is hard to beat for temperature, humidity and UV.
- **Hard targets:** AQI, wind speed and rain are where models can add the most. They are also the hardest.
- **Rain:** forecast it as a probability with a classifier, judged by Brier score and ROC AUC.

## 5. Models
### 5.1 Model choices
| Family | Model | Why |
|---|---|---|
| Baseline | value 24 h ago | required reference |
| Statistical | SARIMAX (1,1,1) with yesterday's weather as inputs | one daily series per hour of the day, so 24 hours ahead is one step |
| Classical ML | Ridge, Random Forest | fast, strong on lag features |
| Deep learning | LSTM (PyTorch), 64 units, reads the last 48 h | learns from the recent sequence instead of hand-made lags |

### 5.2 Evaluation protocol
- **Split:** by time. The newest 14 days are the test set, the last 15% before that is validation, and the rest is training. The 24 hours before each boundary are dropped because their targets fall in the next part.
- **Scores:** RMSE, MAE and R² for each metric, plus the RMSE gain over the naive baseline. Chance of rain also gets Brier score and ROC AUC. Wind direction is scored by the smallest angle between forecast and real direction; R² has no meaning for an angle.
- **Choosing models:** settings and the best model are picked on validation only. The test set is for the final check.
- **Outputs:** each family has one model per output, with a classifier for the chance of rain. Forecasts are kept inside possible ranges (AQI 0 to 500, humidity 0 to 100%).
- **SARIMAX setup:** the usual hourly model with a 24-hour season is tuned for the next hour. At 24 hours ahead it was worse than the baseline on temperature (RMSE 1.69 at best, against 1.31), so each hour of the day is modelled as its own daily series.
- **LSTM setup:** one network for all outputs. It reads 18 inputs over the last 48 hours and learns the change from the current value (scaled), with a logistic output for rain. It stops when the newest 10% of training data stops improving, so validation stays untouched. Of the settings tried (longer patience, 24-hour window, 32 units), none beat the default on AQI.
- **Random Forest AQI:** learned as the change from the current AQI, because a forest cannot predict beyond the levels it was trained on. On validation this gave RMSE 34.3 instead of 38.1.

### 5.3 Results
Scores of version 4, the forecaster in use, trained on 29 December. Trained on about 15,120 rows (2 Dec 2024 to 23 Aug 2026), validated on 2,649 (24 Aug to 13 Dec 2026), tested on 336 (14 to 28 Dec 2026). Ridge and Random Forest get the weather outlook (3.4), SARIMAX and the LSTM do not.

**Validation RMSE** (best in bold):

| Metric | Naive | Ridge | Random Forest | SARIMAX | LSTM |
|---|---|---|---|---|---|
| AQI | 38.2 | 33.5 | **31.9** | 37.6 | 36.0 |
| Temperature (°C) | 1.34 | 0.96 | **0.94** | 1.27 | 1.35 |
| Rain amount (mm) | 0.44 | 0.31 | **0.30** | 0.32 | 0.33 |
| Chance of rain | 0.27 | 0.19 | **0.18** | 0.20 | 0.20 |
| Humidity (%) | 7.30 | 5.43 | **5.21** | 6.68 | 7.07 |
| UV index | 0.22 | 0.22 | **0.18** | 0.23 | 0.25 |
| Wind speed (m/s) | 0.87 | 0.59 | **0.59** | 0.67 | 0.70 |
| Wind direction (°) | 75.5 | 54.1 | **52.6** | 73.9 | 77.5 |

**Model in use per metric** (chosen on validation, with the 1% rule in 5.4):

| Metric | Model | Val. MAE | Val. R² | Gain over naive, validation | Gain over naive, test | Test R² |
|---|---|---|---|---|---|---|
| AQI | Random Forest | 23.0 | 0.68 | 17% | 27% | 0.20 |
| Temperature (°C) | Random Forest | 0.63 | 0.98 | 30% | 33% | 0.89 |
| Rain amount (mm) | Ridge | 0.11 | 0.04 | 30% | 29% | -0.01 |
| Chance of rain | Random Forest | 0.06 | 0.11 | 30% | 40% | 0.35 |
| Humidity (%) | Random Forest | 3.90 | 0.89 | 29% | 29% | 0.81 |
| UV index | Random Forest | 0.07 | 0.99 | 19% | 25% | 0.96 |
| Wind speed (m/s) | Random Forest | 0.41 | 0.30 | 32% | 38% | 0.28 |
| Wind direction (°) | Random Forest | 36.1 | – | 30% | 44% | – |

Gain is the drop in RMSE. What the scores say:

- Every model in use beats the baseline on validation and on the 14 test days.
- Temperature, humidity and UV are forecast well. A good part of the gain for the weather metrics comes from Open-Meteo's own forecast (5.7).
- AQI errors are more than twice as large on the test days (RMSE 75.5) as on validation (31.9), because they include the smog of late December. The baseline suffers more (103.1).
- Chance of rain ranks wet hours well (ROC AUC 0.87 on validation, 0.90 on the test days). Rain amounts stay weak: R² is near 0, so how much it rains in an hour is mostly not captured.
- The LSTM was best for AQI in version 1, before the other models got the weather outlook. With about 15,000 rows, lag features in simpler models are enough.

### 5.4 Model registry policy
- **What is deployed:** one "forecaster" that uses, for each metric, the model with the lowest validation RMSE. Version 4, in use since 29 December, uses Random Forest for every metric except rain amount, which uses Ridge. Its average RMSE gain over the baseline is 27.1% on validation and 33.1% on the 14 test days. Version 3 (27 December) reached 15.2% and 18.4%. Version 1 (22 December) used the LSTM for AQI.
- **Small differences are ignored:** a metric keeps its type of model unless another one is at least 1% better on validation. Without this, humidity would have switched from Random Forest to SARIMAX over 0.3% and got worse on the test days (RMSE 7.3 instead of 6.1).
- **Where:** Hopsworks Model Registry, model `lahore_forecaster`. Each version stores the bundle, the chosen model per metric and the full score table, with validation RMSE per metric and the average gain as registry metrics.
- **Champion/challenger rule:** after each training run, the new forecaster and the current one (the newest registered version) are both scored on the same, latest validation data. The new one is registered only if its average gain over the baseline is more than 0.1 percentage points higher; otherwise nothing changes. Scoring both on the same data matters because the validation window moves forward as data grows.
- **Check:** version 1 was downloaded from the registry and gave the same validation score (15.23%), and the rule correctly refused to replace it with an identical forecaster. The daily runs and the drift run up to 27 December also kept version 1. It was replaced only when the weather outlook made a better one possible.
- **Two versions in one evening:** version 2 was registered on 27 December, and a training run started by the Drift Agent registered version 3 six minutes later. Both were trained on the same data and give the same scores. Version 3 won by 0.001 percentage points, which is only noise between runs. No forecast was made with version 2. The 0.1 point minimum was added on 28 December because of this.

### 5.5 Explainability (SHAP)
Every model in use is explained on a sample of validation hours, daily after training (`scripts/explain.py`). Charts are kept with the training run and the top 20 inputs per metric go to the `feature_importance` table. Each single forecast also stores its three strongest inputs.

| Model | Method |
|---|---|
| Ridge, logistic regression | exact SHAP values for linear models |
| Random Forest | SHAP TreeExplainer |
| LSTM | SHAP GradientExplainer (an approximation), added up over the 48 hours it reads |
| SARIMAX | no SHAP explainer exists, so coefficient times input is used, and the rest is credited to the metric's own recent days |

Strongest inputs in version 4 (share of the total effect, 150 validation hours). "Forecast" means the weather outlook (3.4):

| Metric | Model | Top inputs |
|---|---|---|
| AQI | Random Forest | forecast wind speed: day average 12%, at the hour 6%; AQI 7%, PM2.5 3 h mean 5% |
| Temperature | Random Forest | forecast temperature 27%, temperature 22%, its 3 h mean 11% |
| Humidity | Random Forest | forecast humidity 25%, humidity 18%, its 3 h mean 9% |
| UV index | Random Forest | UV 24%, UV 24 h ago 21%, hour of day 17% |
| Chance of rain | Random Forest | forecast rain: day average 19%, at the hour 17%; forecast cloud cover 6% |
| Rain amount | Ridge | time of year 5%, hour of day 4%, temperature 24 h ago 4% |
| Wind speed | Random Forest | forecast wind speed: at the hour 26%, day average 14% |
| Wind direction | Random Forest | forecast wind: west to east 22%, south to north 13% |

- For AQI the forecast wind matters most, which fits how smog behaves: it builds up in calm air and clears with wind.
- The weather metrics lean most on the outlook, together with their own latest value. For rain amount the effect is spread thinly over many inputs, which fits its low score.
- **Caution:** many inputs are near copies of each other (a value and its 1 h lag). Ridge can give such pairs large opposite weights, so single Ridge inputs should not be read as causes.

### 5.6 Improving the AQI forecast
Live AQI errors from 24 December were about four times the validation error (see 10.2), so the AQI models were given the day-ahead weather outlook (3.4).

**Random Forest, AQI RMSE.** Each period is forecast by a model trained only on earlier data:

| Period | Naive | Without outlook | With outlook |
|---|---|---|---|
| Last winter (Dec 2025 to Feb 2026) | 49.1 | 43.8 | **35.3** |
| 18 Aug to 4 Dec 2026 | 37.5 | 34.8 | **31.2** |
| From 5 Dec 2026 | 82.4 | 69.7 | **61.0** |

Week by week, the outlook lowered the error in 30 of 36 weeks.

**New forecaster against version 1**, compared on the PC on data up to 27 December. The training runs on GitHub then registered the same choice of models (now version 3):

| | Version 1 | New |
|---|---|---|
| AQI model | LSTM | Random Forest with outlook |
| AQI RMSE, validation | 33.9 | **31.9** |
| AQI RMSE, 14 test days | 84.5 | **74.0** |
| AQI RMSE, live hours since 24 Dec | 121.0 | 121.3 |
| Average gain over the baseline, validation | 14.6% | **15.2%** |
| Average gain over the baseline, test | 16.0% | **17.6%** |

- **What it does not fix:** the live hours since 24 December are no better. They cover only two smog events, and both the sudden clearing on the 25th and the new peak on the 26th were missed with the outlook too.
- **High AQI stays hard:** for hours at AQI 300 or more the error with the outlook is 112, the same as the naive baseline. Such hours are rare in training (291 of the hours tested).
- **Not tried:** day-ahead pollution forecasts would probably help most, but Open-Meteo's archive has none for Lahore.

### 5.7 Weather outlook for all metrics
The evaluation of the agents (10.1) showed that alerts for rain and fog never fired, because those forecasts stayed close to the average. On 28 December Ridge and Random Forest were therefore given the outlook for every metric, not only AQI. The training run of 29 December registered the result as version 4 (5.3).

Before the change went live, version 3 and the new forecaster were compared on the PC on the same split, so the numbers differ slightly from 5.3. The table shows RMSE, and "Open-Meteo" is its own day-ahead forecast, used as it is:

| Metric | Version 3, val. | New, val. | Open-Meteo, val. | Version 3, test | New, test | Open-Meteo, test |
|---|---|---|---|---|---|---|
| AQI | **31.8** | 32.1 | – | **74.1** | 75.0 | – |
| Temperature (°C) | 1.23 | **0.94** | 1.08 | 1.64 | 1.04 | **0.72** |
| Rain amount (mm) | 0.32 | **0.30** | 0.48 | 0.63 | **0.57** | 0.66 |
| Chance of rain | 0.19 | **0.18** | – | 0.29 | **0.23** | – |
| Humidity (%) | 6.72 | **5.21** | 5.81 | 5.88 | **5.04** | 5.79 |
| UV index | 0.20 | **0.18** | – | **0.24** | 0.25 | – |
| Wind speed (m/s) | 0.67 | **0.59** | 0.67 | 0.65 | **0.55** | 0.56 |
| Wind direction (°) | 73.6 | **52.6** | 54.2 | 84.8 | **54.0** | 57.8 |
| **Average gain over the baseline** | 15.2% | **27.2%** | – | 18.7% | **32.9%** | – |

- **Random Forest is now best for every metric.** Version 4 still uses Ridge for rain amount, because of the 1% rule. SARIMAX and the LSTM stay in the comparison, but cannot see tomorrow's weather.
- **Temperature is no longer worse than the baseline** on the test days, and chance of rain now ranks wet hours well (ROC AUC 0.87 on validation, 0.90 on test, against 0.70 and 0.46 before).
- **The models lean on Open-Meteo's forecast.** This has to be said openly: a good part of the gain is its skill. The models still add to it, with a lower error than the raw forecast for every metric except temperature on the test days. AQI and UV are not in the outlook at all.
- **AQI and UV on the test days** are slightly worse than before, within what changes from run to run.

### 5.8 Live AQI errors
All 122 finished AQI forecasts from 24 December to 29 December, 4 PM Lahore time. Errors are mean absolute errors in AQI points, the same measure as on the dashboard. The median error is 47.

| Day | Hours | Measured AQI | Our forecast | Naive baseline |
|---|---|---|---|---|
| 24 Dec | 9 | 266 to 500 | 92 | 58 |
| 25 Dec | 24 | 161 to 500 | 91 | 181 |
| 26 Dec | 24 | 140 to 360 | 53 | 90 |
| 27 Dec | 24 | 204 to 404 | 170 | 137 |
| 28 Dec | 24 | 153 to 277 | 35 | 88 |
| 29 Dec | 17 | 118 to 216 | 15 | 50 |
| **All** | **122** | **118 to 500** | **77** | **109** |

| Measured AQI | Hours | Our forecast | Naive baseline | Our average bias |
|---|---|---|---|---|
| up to 150 | 8 | 7 | 39 | +6 |
| 151 to 200 | 47 | 51 | 123 | +35 |
| 201 to 300 | 43 | 64 | 84 | -35 |
| above 300 | 24 | 177 | 149 | -173 |

- **A few hours cause most of the error.** The worst quarter of the hours makes up 60% of the total. The smog changed quickly: AQI fell from 500 to about 160 on 25 December and rose again to 404 on the 27th, and that second peak was missed.
- **Extreme smog is forecast far too low.** Above AQI 300 the forecast is worse than the baseline. Such hours are rare in the two years of training data.
- **Most of these forecasts are from version 1**, which could not see tomorrow's weather: 103 of 122, with an average error of 89 (baseline 120). The other 19 are from version 3, with an average error of 16 (baseline 48). Those 19 hours were calm, so this does not prove that the newer version handles smog better. On the earlier smog hours it was no better (5.6).
- **Update of 1 January, 12 PM:** 190 forecasts are finished, with an average error of 56 against 78 for the baseline. By version: version 1 89 against 120 (103 hours), version 3 16 against 37 (39 hours), version 4 17 against 21 (48 hours, AQI 149 to 224). The air stayed fairly calm after 28 December, so version 4 has not been tested on extreme smog yet.

## 6. Agentic layer
### 6.1 Graph design and shared state
One LangGraph graph (`src/agentweather/agents/graph.py`), run after every data update. During a run the agents share one state object (features, model, ledger, forecast). Between runs, state is kept in Hopsworks, mainly the Forecast Ledger.

### 6.2 Forecast Agent
Loads the latest features and the registered model, and forecasts the next 24 hours for every metric. The newest 24 feature rows have no target yet, and each gives the forecast for the same hour one day later.

A forecast is never changed once it is in the ledger. Later runs know more, so overwriting would make past forecasts look better than they were and spoil the model drift check.
### 6.3 Alert Agent (rules, audiences, LLM fallback)
Fixed rules decide whether there is an alert and how serious it is. The LLM only words the messages.

| Hazard | Metric | Caution | Warning | Severe | Extreme | Source |
|---|---|---|---|---|---|---|
| Unhealthy air | AQI | 101 | 151 | 201 | 301 | US EPA categories |
| Heat | temperature | 35 °C | 40 °C | 45 °C | – | close to heat wave limits for the plains |
| Cold | temperature | 6 °C | 4 °C | 2 °C | – | close to cold wave limits for the plains |
| Heavy rain | rain per hour | 2.5 mm | 7.6 mm | 50 mm | – | AMS intensity classes |
| Rain possible | chance of rain | 20% | – | – | – | own choice |
| Fog risk / dry air | humidity | 93% / 15% | – | – | – | own choice |
| Strong sun | UV index | 6 | 8 | 11 | – | WHO bands |
| Strong wind | wind speed | 10.8 m/s | 17.2 m/s | 24.5 m/s | – | Beaufort 6, 8, 10 |

- **Limits for rain and fog:** forecasts stay closer to the average than real weather, so these limits are lower than the event itself. They were chosen on forecasts for December 2025 to August 2026, by a model trained only on earlier data. With at least a 20% chance in some hour it rained on 45 of 50 days, and with 93% humidity 95% was reached on 57 of 61. Until 28 December they were 60% and 95%.
- **Audiences:** each alert has a message for the public, for sensitive groups and for outdoor workers.
- **When an alert is new:** if the same hazard was not announced in the last 12 hours, or has become more serious since. Otherwise Lahore's winter smog would repeat the same alert on every run.
- **Checking the LLM:** a reply is used only if it is valid JSON, has a message for every hazard and audience, is not too long, and contains no number that is not in the facts.
- **Fallback:** two tries with gpt-oss-120b, two with gpt-oss-20b, then a fixed text written for each hazard and audience. The alert always goes out.
- **First test on a live forecast (24 Dec):** "Extreme: unhealthy air between Thu 8 PM and Fri 7 AM, peak AQI 405". Both models gave valid messages in 1.7 to 3.6 seconds.
### 6.4 Weather Report Agent
Writes one news-style report on the first run after 5 AM in Lahore, and another after each new alert. It gets one fact sentence per metric (lowest, highest and when) plus the alerts, never the raw numbers.

- **Checks:** the reply must be valid JSON with 60 to 230 words, cover all six metrics, name the level of the most serious alert, contain no number that is not in the facts, and use the right category for each AQI value.
- **Fallback:** same order as the Alert Agent (two tries per model), then a fixed report built from the fact sentences.
- **Rain amount:** only hours with at least a 20% chance of rain, the limit of the rain alert, are added up. The rain model gives small amounts even for dry hours, which would otherwise add up to a false daily total.
- **Prompt test on the live forecast of 24 Dec:** with the first prompt, 4 of 7 replies were rejected (three never named the "Extreme" alert, one left out rain). After the prompt asked for the alert first, and retries included the reason for the rejection, 6 of 6 were accepted on the first try.
### 6.5 Drift Agent (data drift, model drift, retraining trigger)
Checks at most once every 6 hours. Each check logs every score, drifted or not.

- **Data drift:** the last 7 days of 8 inputs against training rows from the same time of year (within 45 days), scored with PSI. A KS test p-value is logged too but not used to decide: hourly values depend on each other, so it calls almost any week different.
- **Limits:** the usual PSI limit of 0.2 does not work for weather. Ordinary past weeks reach a median of 0.85 for AQI and 0.99 for temperature. So each metric's limit is the PSI that 95% of past training weeks stay under, and never below 0.2.
- **Model drift:** RMSE of the ledger's forecasts over the last 7 days divided by the validation RMSE. Only forecasts of the version in use count, because an older version had a different usual error. Above 1.5 counts as drift, once at least 48 forecasts can be judged.
- **Action:** drift in one input is logged. Model drift in any metric, or data drift in three or more inputs, starts the training workflow, at most once in 24 hours.
- **Telling the team:** drift appears as a warning at the top of the GitHub run and in the drift log.

**Replay of past data** (40 checks, 26 August to 21 December 2026):

| Limit | Checks with any flag | Checks that would start training |
|---|---|---|
| PSI 0.2 | 40 of 40 | 40 of 40 |
| Limit per metric (used) | 9 of 40 | 0 of 40 |

The price of fewer false alarms is that only large changes are flagged: the AQI limit is about 2.5. Model drift is the more sensitive check, because it looks at the errors directly.

**If an agent breaks,** the others still run and their results are saved. The crash goes to the failure log and the GitHub run is marked as failed.

## 7. Logging and monitoring
**Forecast Ledger** (`forecast_ledger`, one row per forecast hour and metric): hour being forecast, metric, forecast, value when it was made, model, model version, time made, three strongest inputs.

**Agent call log** (`agent_calls`, one row per LLM call): time, agent, model, attempt, status (ok, invalid or error), error, latency, full prompt and response.

**Failure log** (`agent_failures`, one row per failed call): the same without prompt and response, plus what was used in the end (a model or the fixed text).

**Weather reports** (`weather_reports`): headline, text, why it was written (daily or new alert), facts, and who wrote it.

**Alerts** (`alerts`): hazard, level, peak, hours, facts, the three messages and who wrote them.

**Drift log** (`drift_log`, one row per check): time, metric, drift type, score, threshold, drifted or not, number of rows, detail, action.

## 8. Automation (CI/CD)
- **Feature pipeline** (`.github/workflows/hourly.yml`): updates the data and then runs the agents. It is meant to run every hour. GitHub's schedule starts it only every 4 to 5 hours, so since 25 Dec each run waits until 7 minutes past the next hour and starts the next one (`scripts/next_run.sh`). The schedule stays on to restart the chain if it breaks. From 25 to 27 December this gave about one run an hour, all successful, with one hour skipped and filled in by the next run. Two runs failed (27 December, 22:07 UTC and 28 December, 16:07 UTC). Each time the next run started on time, and no hour is missing. From 30 December more runs failed or hit the time limit, because saving had become slow (see 11). No hour of data was lost then either. It can also be started by hand with a "load all past data" option for the backfill. Each run first checks the API keys and logs in to Hopsworks, so a bad key fails in seconds.
- **Keys:** stored as GitHub repository secrets, never in the code.
- **First successful run:** 22 Dec 2026. The backfill saved 18,007 feature rows and 36,064 raw rows to Hopsworks. Reading them back gave one row per hour, matching the local copy.
- **Training** (`.github/workflows/train.yml`): runs daily at 00:40 UTC (05:40 in Lahore) and can be started by hand with a reason. It reads the features from Hopsworks, trains all five models, applies the champion/challenger rule and uploads the scores and decision as a run artifact.
- **Drift-triggered training:** the Drift Agent starts the same training workflow and passes the reason. This first happened on 26 December (see 10.2).

## 9. Dashboard
A Streamlit app (`app/dashboard.py`) reads the tables from Hopsworks and shows them in our own page, written in HTML, CSS and JavaScript (`app/page/`). It never writes. The data is kept in memory for all visitors. When it is older than 20 minutes, it is still shown while newer data is read in the background. Only the first visit after a start, or after more than two hours without visits, has to wait. Reading the tables takes 15 to 35 seconds on the PC, and a loading screen is shown meanwhile. Later visits open in about 1 second.

It runs on Streamlit Community Cloud at https://lahorehawa.streamlit.app and updates itself after every push to GitHub. The Hopsworks key is kept in Streamlit's secrets. After 12 hours without visits the app goes to sleep, and the next visitor has to wake it.

The photo at the top shows the Badshahi Mosque (by Aryan Ghauri, free under the Unsplash License). It is darker at night, and a coloured dot shows the current AQI level. Every chart, number and table has a short label that says what it shows. The page also works on a phone. Text from the language model is always shown as plain text, so it cannot add code to the page.

| Section | Shows |
|---|---|
| Forecast | current conditions, the cleanest hours of the day, active alerts, AQI hour by hour, charts of the past two days and next 24 hours for all six metrics, and the news-style report |
| Accuracy | finished live forecasts against what was measured, and their average error against the naive baseline |
| Agents | what each agent does and its last action, alerts with the three messages, failed calls, LLM calls |
| Drift | drift events, and each score of the latest check as a share of its limit. Model drift is empty after a new version goes live, until its first forecasts can be checked |
| SHAP | the ten strongest inputs for each metric (SHAP) |
| EDA | the main charts from the EDA notebook |

## 10. Agent performance
Live runs from 24 December, plus replays of past days to get enough cases. The numbers can be reproduced with `scripts/evaluate_agents.py`.

### 10.1 Alert quality
**Live alerts.** 10 alerts by 28 December: 9 for unhealthy air and 1 for fog risk. For 7 of them all 24 hours that followed are known, all about air:

| Result | Alerts |
|---|---|
| Level was right | 2 |
| Level was too high (Extreme announced, Warning or Severe came) | 2 |
| Level was too low (Warning or Severe announced, Extreme came) | 3 |

Every one of these alerts was justified, because the air was unhealthy each time, but the level was wrong in 5 of 7. All were based on forecasts of version 1. The fog alert was confirmed: humidity reached 100%.

**Live AQI forecasts, hour by hour** (98 hours, all by version 1):

| AQI | Hours measured | Caught by the forecast | False | Caught by "same as yesterday" | False |
|---|---|---|---|---|---|
| 151 or more | 93 | 65 | 1 | 80 | 3 |
| 201 or more | 58 | 26 | 14 | 29 | 28 |
| 301 or more | 24 | 8 | 8 | 8 | 28 |

The forecast gives far fewer false alarms than the baseline, but catches fewer hours at the lower levels and only a third of the hazardous ones.

**Replay.** The rules were run once a day on forecasts for 125 days the models were not trained on (25 August to 27 December), and compared with what was measured. "Before" is version 3 with the first limits. "After" is the new forecaster (5.7) with the new limits for rain and fog (6.3):

| Hazard | Days with hazard | Before: caught | False | After: caught | False | "Same as yesterday": caught | False |
|---|---|---|---|---|---|---|---|
| Unhealthy air | 125 | 125 | 0 | 125 | 0 | 125 | 0 |
| Strong sun | 48 | 47 | 0 | 47 | 0 | 47 | 2 |
| Heat | 16 | 11 | 2 | 13 | 0 | 14 | 3 |
| Rain | 36 | 0 | 0 | 19 | 3 | 22 | 14 |
| Fog risk | 26 | 0 | 0 | 14 | 7 | 16 | 9 |
| Heavy rain | 7 | 0 | 0 | 0 | 0 | 1 | 6 |

Cold, dry air and strong wind did not occur in this period, so their rules are only covered by unit tests.

- **Rain and fog alerts now work, but miss many days.** Before, the highest chance of rain was 47%, below the limit of 60%, and the highest humidity 94%, below 95%. Lower limits alone would not have helped: at 20%, the old model caught 1 of 36 rain days. After the change about half the days are caught, with fewer false alarms than the baseline.
- **Heavy rain is still missed.** The forecast amounts are far too low: 9.9 mm was measured in the wettest hour, while the new forecaster never gave more than 1.2 mm. But 5 of the 7 days now get the rain alert, against none before.
- **Air:** every day had AQI above 100, so an alert is never wrong. What matters is the level. It was right on 86 of 125 days (89 before, 84 for the baseline), too low on 31 and too high on 8. Of 15 days with Extreme air, 5 were announced as Extreme and 9 as Severe.

**Texts.** All 30 messages of the 10 alerts name the hazard, the time and what to do, and follow the fixed advice. Their weak point is tense: two alerts describe a forecast as if it were happening now ("is present around Monday 9 PM").

**Wrong AQI categories in weather reports:** 4 of the first 18 reports called a day with an AQI of 168 to 205 "unhealthy for sensitive groups". That is the category of the lowest value, not of the highest. The check on the text covered the numbers and the alert level, but not the names of the categories. Since 30 December it compares every category with its AQI value, and the instructions to the model are clearer. On the 18 old reports the check rejects exactly the 4 wrong ones. 9 new test reports, written from old forecasts and including all 4 wrong cases, were right on the first try.

### 10.2 Drift detection
**First real drift event:** on 26 December at 14:19 UTC, four metrics had recent errors above 1.5 times the validation error. The agent started a training run by itself, and the run finished without errors.

| Metric | Error ratio, 26 Dec | Error ratio, 27 Dec |
|---|---|---|
| Rain amount | 4.8 | 4.1 |
| Chance of rain | 3.5 | 3.0 |
| AQI | 2.5 | 3.9 |
| UV index | 1.6 | 1.7 |

- **Retraining alone did not help.** The new forecaster was not better on validation, so version 1 stayed. The same model types with a few more days of data have the same blind spots.
- **Second drift training:** the errors stayed high, so the agent started training again on 27 December at 16:19 UTC, once the 24-hour limit had passed. The result was version 3 (5.4). On 28 December temperature also passed the limit (1.6).
- **No data drift was reported before 28 December.** Only the error check caught the problem, which is why both checks are needed. One reason was a fault in the rain check, found in the evaluation below. Since that was fixed, rain was slightly above its limit in every check up to 31 December (0.45 to 0.48 against 0.43 to 0.44), because the week was wetter than usual. One input alone does not start training.
- **AQI:** over the first 75 finished forecasts the RMSE is 131, against 179 for the naive baseline and 34 on validation. The forecasts missed how fast the smog of 24 December cleared (AQI 169 against a forecast of 345 on the 25th at 16:00 UTC), and then a new peak on the 26th (403 against 168).

**All checks up to 29 December:** the agent ran 18 times.

| Type | Scores logged | Above the limit | Which |
|---|---|---|---|
| Model drift | 136 | 32 | AQI 8, rain amount 8, chance of rain 8, UV index 6, temperature 2 |
| Data drift | 144 | 4 | rain amount 4 |

**All checks up to 1 January:** the agent ran 27 times and logged 400 scores. Model drift stayed at 32 above the limit, all before version 4. Data drift rose to 12, all for rain amount. No further training was started.

**After a new version goes live** model drift cannot be judged at first. Forecasts are for 24 hours ahead, so version 4 (in use since 29 December) has its first results on 30 December and the 48 it needs on 1 January.

**How large must a change be?** For 18 past weeks (August to December), the week's data was shifted by a number of standard deviations. The table shows how many weeks were flagged:

| Input | No change | 0.5 sd | 1 sd | 1.5 sd | 2 sd |
|---|---|---|---|---|---|
| AQI | 0 | 2 | 9 | 14 | 18 |
| Temperature | 1 | 8 | 16 | 18 | 18 |
| Humidity | 0 | 0 | 4 | 13 | 17 |
| Rain | 3 | 18 | 18 | 18 | 18 |
| UV index | 0 | 18 | 18 | 18 | 18 |
| Wind speed | 1 | 6 | 18 | 18 | 18 |

- **Broken data is found:** AQI at one third (as with a change of source), temperature in Fahrenheit or stuck at one value, humidity as a fraction, wind in km/h and UV stuck at 0 were flagged in all 18 weeks, and doubled AQI in 17.
- **Small changes are not:** AQI and humidity must move by 1.5 to 2 standard deviations to be flagged reliably.
- **A fault found this way:** in the dry season over 90% of hours have no rain, and the PSI then put all values into one group and always gave 0. The live week had rain in 20% of hours against 2% in training and still scored 0. Dry and wet hours are now separate groups. The same week scores 0.48, above its limit of 0.44.
- **Model drift is sensitive:** on days the model was not trained on, 6 of 18 weeks had at least one metric above the 1.5 limit, mostly rain (up to 2.9) and AQI in the late December smog (3.4). The cost is an extra training run, at most one a day, and the champion/challenger rule keeps a model that is not better from going live.

### 10.3 LLM call failures
44 logged live calls by 1 January (19 for alerts and 25 for weather reports), all accepted on the first try with the main model, typically in 0.8 seconds. One more report was written in a run that was stopped before its log was saved. As nothing failed live, failures were caused on purpose with an Extreme air alert:

| Failure | Calls | Logged as failed | Alert written by |
|---|---|---|---|
| None | 1 | 0 | main model |
| Main model does not exist (HTTP 404) | 3 | 2 | backup model |
| Both models do not exist | 4 | 4 | fixed text |
| No answer in time | 4 | 4 | fixed text |
| Main model's reply has a wrong AQI | 3 | 2 | backup model |
| Reply is not JSON | 4 | 4 | fixed text |
| Empty reply | 4 | 4 | fixed text |

The alert went out with all three messages every time, within 4 seconds plus short waits between tries, and every failed call would be in the failure log. The first four cases used real calls to Groq; the bad replies were made up.

## 11. Issues and fixes
| Date | Issue | Fix |
|---|---|---|
| 15 Dec | AQICN `lahore` feed still answers "ok" but its last reading is from 18 Feb 2025 | Readings older than 6 hours are rejected; switched to the nearest live station |
| 15 Dec | No live AQICN station in Lahore | AQI is calculated from pollutant data; AQICN kept only as a reference |
| 15 Dec | OpenWeather key returned HTTP 401 | New key was not active yet; working by 17 Dec |
| 15 Dec | First gap-filling version looked at the full gap length, which a live run cannot know | Rewritten to use past values only, with a test |
| 17 Dec | Hopsworks' write library (hops-deltalake) has no Windows version | Uploads run on Linux: GitHub Actions, or Ubuntu (WSL) on the PC |
| 17 Dec | OpenWeather and Open-Meteo PM2.5 differ by up to 3x in winter | Sources are no longer mixed; gaps filled from OpenWeather's own past values |
| 19 Dec | First upload to Hopsworks silently used Open-Meteo pollution data for all 2 years because every OpenWeather history request timed out (OpenWeather outage, HTTP 502/504) | Wrong table deleted. Pipeline and backfill now stop with an error when OpenWeather is missing instead of switching source. OpenWeather history fetched in 2-day pieces |
| 19 Dec | The good 2-year OpenWeather download was overwritten by a backfill run during the outage | That copy could not be recovered, and pollution was later switched to Open-Meteo. Dated backups are now kept |
| 21 Dec | OpenWeather history still down after 3 days | Pollution switched to Open-Meteo for history and live data; EDA and scores redone |
| 22 Dec | Groq's Llama models were withdrawn | Switched to openai/gpt-oss-120b, with gpt-oss-20b as backup; both tested |
| 22 Dec | First GitHub runs failed: the key secrets held the wrong text, and once Open-Meteo timed out | Keys checked at the start of each run with length and fingerprint; spaces around keys ignored; Open-Meteo given longer timeouts and more retries |
| 24 Dec | A save that failed on a bad connection left an empty ledger table, and reading it raised an error | A table with nothing saved in it is treated as not there yet; test added |
| 24 Dec | GitHub started the hourly run only every 4 to 7 hours | No data was lost, because each run reloads the last 4 days. Asking three times an hour did not help: on 25 Dec the runs were still 4 to 5 hours apart. Each run now starts the next one |
| 26 Dec | Live AQI errors about four times the validation error | Partly because the models could not see tomorrow's weather. Day-ahead weather forecasts added as inputs (3.4, 5.6), which helps on past data, but sudden smog is still missed (5.8) |
| 28 Dec | Version 2 was replaced by an identical version 3 after six minutes | A new version now needs a gain at least 0.1 points higher (5.4) |
| 28 Dec | Alerts for rain and fog never fired | Weather outlook used for all metrics, and limits chosen on past forecasts (5.7, 6.3) |
| 28 Dec | Drift check for rain always gave 0 in the dry season | Dry and wet hours are counted separately; test added (10.2) |
| 29 Dec | Some weather reports named the wrong AQI category | Categories in the text are checked against the AQI values; tests added (10.1) |
| 29 Dec | The dashboard opened slowly, and again every 20 minutes. Reading `forecast_ledger` takes 12 to 13 seconds however few rows are asked for | Data kept in memory and refreshed in the background, with a loading screen for the first visit (9) |
| 1 Jan | Hourly runs grew from about 5 to between 30 and 40 minutes. Between 30 December and 1 January, 5 of 53 runs failed and 10 were stopped at the 40 minute limit | After each save, the Hopsworks library reads the table's whole commit history, one file at a time. Measured at about 1 second per earlier save, with 200 saves per table. Saving now reads only the newest 5 commits; test added. A real save with about 200 earlier ones took 85 seconds from the PC, and the rows were unchanged |
| 1 Jan | The bars in the drift and SHAP charts were shifted and too short. Found while testing the live site | Since 30 December the loading screen's moving bar used the same style name as the chart bars. It now has its own name; test added |

## 12. Limitations and future work
- **Pollution data:** AQI comes from a model (Open-Meteo), not from a ground station in Lahore.
- **Rain and wind:** hour-to-hour changes are mostly not captured.
- **Rain and fog alerts:** about half of the days with rain or fog are missed, and heavy rain is not recognised (10.1).
- **Dependence on Open-Meteo:** the weather forecasts build on its day-ahead forecast (5.7).
- **Extreme smog:** sudden peaks and clearings of AQI are often missed, and hours above 300 are forecast far too low (5.8).
- **Few live days:** the agents have run since 24 December, so there is little live data to judge them by.
- **Decisions not to act:** when the Alert or Weather Report Agent decides that no new text is needed, this is only in the GitHub run log, not in Hopsworks.
