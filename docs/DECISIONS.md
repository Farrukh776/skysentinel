# Design decisions

This log records each design choice and the reason for it. It feeds the "data sources", "imputation" and "model choices" sections of the final report.

## D1: Python 3.11 venv (2026-12-09)
The system default is Python 3.14. The Hopsworks client, TensorFlow and PyTorch don't have stable 3.14 wheels yet. Streamlit Community Cloud and GitHub Actions both support 3.11.

## D2: Data sources (2026-12-09)
The brief requires OpenWeather and AQICN, but their free tiers don't cover everything we need:
- Neither gives historical weather.
- Neither gives the UV index or rain probability.

So we add **Open-Meteo**, which is free, needs no key, and has hourly history.

| Need | Live source | Backfill source |
|---|---|---|
| Temperature, humidity, wind, precipitation | OpenWeather Current, Open-Meteo | Open-Meteo historical-forecast API |
| UV index, rain probability | Open-Meteo | Open-Meteo historical-forecast API |
| AQI and pollutants | AQICN (station), OpenWeather Air (PM2.5, PM10, O₃…), Open-Meteo AQ | OpenWeather Air history (since 2020), Open-Meteo AQ |

## D3: One AQI scale (2026-12-09)
OpenWeather's `aqi` field is a 1–5 band. We convert its pollutant concentrations to the **US EPA AQI (0–500)**, the same scale AQICN uses (`src/skysentinel/aqi.py`).

Simplification: we apply the breakpoints to hourly concentrations instead of 24-hour or 8-hour averages.

## D4: Rain probability target (2026-12-09)
Rain probability can't be observed directly. Our options are:
- train a classifier on `precip_mm > 0.1` 24 hours ahead and report its probability, or
- use Open-Meteo's `precipitation_probability` as a feature or benchmark.

**Decided in Step 5 (D13):** `rain_prob` is regressed directly. It is Open-Meteo's own probability for the target hour, so it is observable in our data. `precip_mm` is regressed on log1p, and rain-event precision and recall (> 0.1 mm/h) are reported alongside RMSE. A separate classifier wasn't added: with only 62 rainy validation hours, no model showed rain-event skill (see D13).

## D7: Fusion rule is source priority plus keeping both, with offset-corrected fallback (2026-12-11)
`features.FUSION` lists each metric's sources in priority order. The **primary source must exist both live and in history**, so that training and serving features come from the same source.

| Metric | Primary | Fallback |
|---|---|---|
| AQI, PM2.5, PM10 | OpenWeather Air (converted to US AQI) | Open-Meteo AQ |
| O₃, NO₂, SO₂, CO | OpenWeather Air | n/a |
| Temperature, humidity, wind, precipitation, pressure, cloud | Open-Meteo | OpenWeather Current |
| UV index, rain probability | Open-Meteo | n/a |

How it works:
- A fallback value fills a gap only when the primary is missing. For additive metrics (AQI, PM, temperature, humidity, pressure), the fallback is first shifted by the **local median offset** to the primary: a centred ±7-day window, needing at least 12 overlapping hours, with the whole-window median as a backup. The offset is local because the bias is **seasonal**: OpenWeather's AQI averages about 240 in winter and about 50 in September, while Open-Meteo stays at 80–110. A single global offset would distort the filled days.
- The fallback is also **kept as a separate feature** (`omaq_aqi`), using the brief's "keep both" option.
- `n_fallback` counts the fallback cells in each row.

Why not averaging: on 2026-12-11 the last 72 hours of AQI read 61 ± 8 from OpenWeather and 86 ± 7 from Open-Meteo, with a correlation of −0.38. Averaging would mix two different scales.

Why AQICN isn't a model feature or the target: its free API has **no history**, so a model can't learn from it. We store it in `raw_observations` as a ground-truth check for the dashboard. On 2026-12-11 the station read **149** while the model-based sources read 60–80. The report should discuss this, because satellite/model AQI likely **underestimates** Karachi's real street-level pollution.

## D8: Imputation (2026-12-11)
The steps, in order:
1. **Reindex** to a full hourly UTC grid, so missing hours become explicit NaNs.
2. **Fill from another source** (D7).
3. **Fill time gaps of ≤ 3 hours only.** Smooth variables use time interpolation inside the series and forward-fill at the newest edge. Step-like variables (`precip_mm`, `rain_prob`, `wind_dir_deg`) use forward-fill only, because interpolation would invent rain.
4. **Gaps longer than 3 hours stay NaN.** Those rows are dropped at training time, so the model never learns from long invented stretches.
5. **Clip to physical ranges:** AQI 0–500, humidity and probability 0–100, non-negative rain, UV and wind.
6. **Count imputed cells per row** in `n_imputed`, for data-quality monitoring.

## D9: AQICN station selection (2026-12-11)
The documented `feed/geo:lat;lon` endpoint **silently returned a station in Ahmedabad, India (~750 km away)** for Karachi's coordinates. Instead, we:
- list the stations within ±0.4° of the city (`v2/map/bounds`),
- take the nearest one with a numeric AQI that is within 50 km and less than 6 hours old,
- raise an error otherwise, rather than storing a wrong city's value.

The current station is University of Karachi (ISST), 15 km away.

## D10: Hopsworks storage layout (2026-12-11)
There are two feature groups, both keyed by `ts_unix` (UTC hour, in seconds) with event time `timestamp`:
- `raw_observations` v1: every source column, for audit
- `weather_aqi_features` v1: 88 features

Inserts are **upserts**, so each hourly run rewrites the newest 24 hours and picks up late data. OpenWeather air history lags 1–2 hours. We tested this: two runs gave 24 unique rows, not 48.

Settings:
- **Offline only.** We don't need the online store.
- **Hopsworks statistics are off.** The Drift Agent computes its own PSI and KS statistics, which keeps the hourly job light.
- **`time_travel_format="HUDI"`.** The 5.x default, DELTA, writes directly to HDFS from the client, and the `hops-deltalake` package it needs only exists for Linux and macOS (plain `deltalake` fails with an HDFS RPC error). HUDI sends rows through Kafka plus a server-side job, so it works from Windows and from CI. An empty Delta group made by the first attempt was deleted.

## D11: Historical backfill (2026-12-11)
`scripts/backfill.py` runs the **same** `build_features` code as the hourly job over **2024-12-01 → now**: 17,761 hours, about 2 years, so both winters are included.

**Sources** (OpenWeather Current and AQICN have no free history, so their columns stay NaN in history):
- Open-Meteo historical-forecast (weather)
- Open-Meteo AQ
- OpenWeather Air history

**Fetching:**
- Chunks of 90 days, because a one-year Open-Meteo request takes about 80 s.
- 48 extra hours before the start date, so the first rows have full lags and rolling windows.
- The raw fetch is cached in `data/cache/history_raw.parquet` (git ignores it), so re-runs don't hit the APIs.

**Hours already stored are skipped** unless `--overwrite` is given. Live rows hold OpenWeather-current and AQICN values that history can't provide.

**Data quality (2026-12-11):**
- 0 failed chunks.
- OpenWeather air is missing whole days: 744 hours (4.2%) over 11 months. These were filled from Open-Meteo AQ with a local offset.
- `rain_prob` is missing 68 hours in Dec 2024, which stay NaN.
- Every other metric is 100% complete.
- 17,737 usable training rows per metric. The newest 24 rows have no target.

**Data insights for the report and EDA:**
- AQI is strongly seasonal: monthly means of about 230–250 in Dec–Jan versus 45–60 in Aug–Sep.
- Karachi is very dry. Mean precipitation is about 0 mm/h in most months, and rain probability is above 5% only in the monsoon (Jun–Sep), so **precipitation is a rare-event target**.

**Targets aren't stored separately.** Step 5 builds them by shifting the feature group 24 hours ahead, so all six metrics share one source of truth.

## D6: LLM models and fallback chain (2026-12-09)
`llama-3.3-70b-versatile` has been retired on Groq, so we use:
- **Primary:** `openai/gpt-oss-120b`
- **First fallback:** `openai/gpt-oss-20b`
- **Last resort:** a fixed text template, used when both models fail

Both models answered a test call in about 1 second. They are reasoning models, so call them with `reasoning_effort="low"` and a `max_tokens` of a few hundred. A small limit gets used up by the reasoning step.

## D5: Project name is SkySentinel (2026-12-09)
The package is `skysentinel`. The name puts the agent layer front and centre: hazard alerts and drift monitoring "standing guard" over Karachi's sky.

Tagline: *"24-hour weather & air-quality forecasts for Karachi, guarded by AI agents."*

## D12: EDA findings that shape modelling (2026-12-11)
The full analysis is in `notebooks/01_eda.ipynb`. Figures are in `app/assets/eda/` and the numbers in `eda_summary.json`.

**Regime shift in the AQI source.** OpenWeather-derived AQI averaged **228 in winter 2024–25, with 228 hours at the 500 cap**, against **125 and 3 hours in winter 2025–26**. The weather was similar in both winters, so this most likely reflects a change in OpenWeather's underlying pollution model.
- Step 5 validates on the most recent months.
- It tries down-weighting or excluding winter 2024–25 for AQI.
- The Drift Agent should watch for shifts like this one.

**The 24-hour persistence baseline (value 24 h ago) is the bar to beat:**

| Metric | R² | RMSE |
|---|---|---|
| Temperature | 0.94 | 1.1 °C |
| UV | 0.96 | |
| Humidity | 0.69 | |
| Wind speed | 0.38 | |
| AQI | 0.35 | 61 |
| Precipitation | −0.87 | |
| Rain probability | −0.01 | |
| Wind direction | circular MAE 27° | |

**Target handling:**
- **AQI:** right-skewed (median 82, mean 106) with a 500 cap. Try log1p and clip predictions to 0–500.
- **Precipitation:** zero in 93% of hours, and 24 h autocorrelation is 0.06. Treat it as a rare event (D4).
- **Wind direction:** predict u/v and evaluate with circular error.

**Main drivers:**
- Every target is dominated by the **daily and seasonal cycles**.
- AQI is driven by PM2.5 (Spearman 0.99), westerly wind u (−0.53), humidity (−0.51) and pressure (+0.48): winter stagnation versus the monsoon sea breeze.
- Wind reverses between NE in winter and SW/W in summer.

**Plotting conventions:**
- One validated palette: blue, orange and aqua.
- Wind direction plotted with its seam at East, because Karachi's wind almost never comes from there.
- No IQR band on zero-dominated metrics.

## D13: Training pipeline and model selection (2026-12-11)
Code is in `src/skysentinel/models.py` and `training.py`; the entry point is `scripts/train.py`.

**Split:** time-based on origin time.
- The **last 150 days that have targets are validation**: 2026-07-13 → 2026-12-10, 3,600 rows.
- 24 hours are purged before validation, so no training target falls inside it.
- Training is 2024-12-01 → 2026-07-12: 14,113 rows.

**Candidates for each target:**
- **Persistence:** the value 24 hours before the target time, as the brief requires.
- **Ridge:** standardised features, alpha chosen by time-series CV.
- **Random Forest:** 150 trees, depth 14.
- **SARIMAX(1,0,1)(1,0,1,24):** constant plus day-of-year Fourier exog, fitted on the last 60 days.
- **One multi-output LSTM:** 48-hour window, 20 inputs, early stopping (17 epochs, about 70 s on CPU).
- **AQI only:** Ridge and RF also trained from 2025-04-01, after the 2024–25 regime (D12).

**Target handling:**
- AQI and precipitation are modelled in log1p.
- Predictions are clipped to physical ranges.
- Wind direction comes from the predicted (u, v) vector and is scored with circular error.

**SARIMAX forecasts are exact and vectorised:** `a(t+24|t) = T^24·a(t|t)` from the filtered state, plus the known exog term. This gives a true 24-step forecast at every origin in one Kalman pass instead of 3,600 refits. A unit test checks it against `statsmodels.get_forecast`.

**Selection:** lowest validation RMSE per target, on rows where every candidate has a prediction.

**Champion/challenger (the registry rule):**
- The registered champion is re-scored on the **same** validation rows, restricted to origins more than 24 hours after its own training data, so it is never scored on data it saw.
- Each target keeps whichever model is better.
- A new registry version is created only if at least one target improved.

**Trade-off:** we don't refit on train+validation before deploying. Every deployed model then has an honest held-out score, and the champion check stays leak-free. Daily retraining moves the window forward anyway.

**Results** (v1, 2026-12-11; skill = 1 − RMSE / persistence RMSE on validation):

| Metric | Deployed | RMSE | R² | Skill vs persistence |
|---|---|---|---|---|
| AQI | RF, trained from 2025-04 | 15.3 | 0.82 | +2% |
| Temperature | RF | 0.96 °C | 0.90 | +3% |
| Precipitation | RF | 0.056 mm/h | 0.03 | +24% |
| Rain probability | Ridge | 6.8 pp | 0.05 | +13% |
| Humidity | RF | 9.8 % | 0.75 | +9% |
| UV index | RF | 0.41 | 0.97 | +19% |
| Wind speed | RF | 0.72 m/s | 0.59 | +14% |
| Wind direction | Ridge | 31.7° circular RMSE | | +8% |

**Honest findings:**
- **Every deployed model beats persistence, but only modestly.** The engineered features carry little information about the weather 24 hours ahead beyond the daily cycle.
- **Training AQI only on post-regime data beats training on all of it** (15.3 vs 15.5), which supports D12.
- **SARIMAX is worse than persistence for AQI (−85%), wind speed (−70%) and temperature (−23%).** It is univariate, fitted on 60 days of June, and reverts towards that level. It is competitive only for rain and UV.
- **The LSTM is worse than persistence on 6 of 8 targets.** With about 14k hourly samples and a compact input set, it underfits the strong engineered lags that the tree models use directly.
- **Rain events are not predictable from these inputs.** Only 62 rainy validation hours; every model has precision and recall of about 0.06–0.13. The RMSE "win" for precipitation mostly comes from predicting near-zero.
- **Validation covers Jul–Dec** (monsoon to early winter), not peak winter AQI. The scores may be optimistic for January smog.

**SHAP** explains each target's scikit-learn model: the deployed one if it is scikit-learn, otherwise its RF. It runs on 400 validation hours, producing `app/assets/shap/`.
- **AQI** is driven by current PM2.5, the current AQI, the 6-hour PM2.5 mean, NO₂, SO₂ and 24-hour wind-v/pressure means.
- **Temperature** is driven by the current temperature, its 24-hour lag and the season.

**Registry:** `skysentinel_forecaster` v1 holds 31 metrics; the bundle is `forecaster.joblib` with every component. It was verified by downloading it from the registry and producing a forecast.

**Follow-up:** NWP features were added the same day (D14), and v2 replaced v1.

## D14: Day-ahead NWP forecast features (2026-12-11)
**Why:** v1 beat persistence by only 2–24%. Its features describe the past, while real 24-hour forecasts start from a numerical weather prediction (NWP).

**Source:** the Open-Meteo **Previous Runs API**, which is free and needs no key. It gives `<var>_previous_day1`, the value for hour T from the model run issued **one day earlier** (lead 24–47 h).
- Variables: temperature, humidity, precipitation, wind speed and direction, pressure, cloud cover, and shortwave radiation (a proxy for UV).
- Not available: rain probability and UV.

**No leakage:** the value is shifted back 24 hours and stored at **origin t** as `nwp24_<metric>`. It is the forecast for t+24 that was already published at t. A unit test (`tests/test_nwp.py`) checks the alignment.

**Training equals serving:** the live pipeline calls the same endpoint (`past_days` plus `forecast_days=2`, which covers now+47 h), so the features in training and serving are identical.

**Derived features:**
- NWP wind u/v
- the forecast change from now (`nwp24_<x>_change` for temperature, humidity, wind speed, pressure and cloud)
- forecast rain summed over the next 24 hours

There are 104 features in total. `nwp24_wind_dir_deg` is excluded as a raw angle.

**Storage:** the schema changed, so the feature groups moved to **v2**: `raw_observations` v2 and `weather_aqi_features` v2. v1 is left untouched. The v2 backfill is 17,761 rows with **no NWP gaps**, plus the live rows.

**Results** (champion/challenger against v1 on the same validation rows; v2 registered):

| Metric | v1 skill vs persistence | v2 skill | v2 RMSE | Deployed |
|---|---|---|---|---|
| Humidity | +9% | **+52%** | 5.0 % | RF |
| Wind direction | +8% | **+51%** | 16.8° | RF |
| Temperature | +3% | **+44%** | 0.54 °C | RF |
| Wind speed | +14% | **+44%** | 0.47 m/s | RF |
| AQI | +2% | **+10%** | 13.8 | RF (all data) |
| Precipitation | +24% | +30% | 0.051 mm/h | RF |
| UV | +19% | +21% | 0.41 | RF |
| Rain probability | +13% | kept v1 Ridge | 6.74 | Ridge (v1) |

**What changed and why:**
- SHAP now ranks the NWP forecast first for temperature, humidity, wind speed, wind direction and precipitation.
- AQI improves through the forecast wind, rain and pressure, its dispersion drivers. With these, the full-history RF beats the post-2025 variant, because the weather explains part of the regime.
- **The LSTM gains the most of any family** (wind direction −2% → +44%, humidity −3% → +39%), but it is still behind RF.
- **SARIMAX is unchanged.** It is univariate and doesn't use these features.

**Caveat for the report:** our targets are themselves Open-Meteo or OpenWeather model data, not station observations. Part of the NWP gain comes from forecasting a model analysis with the same model family. Against real station measurements the skill would be lower.
