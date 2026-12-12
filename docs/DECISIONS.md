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

## D15: Leakage fixes, an untouched test set and a winter backtest (2026-12-11)
These came from an honest self-review before writing the agents.

**1. Fusion offset is now past-only.** The fallback offset (D7) used a **centred** ±7-day median, so 744 backfilled AQI hours (4.2%) used up to 7 days of *future* data, which the live pipeline can never do. It now uses the **trailing 7-day** median, falling back to the expanding past median and then to no offset.

**2. Imputation is now past-only.** Short gaps used to be filled by time interpolation, which uses the *next* reading. Gaps are now filled by **carrying the last value forward for at most 3 hours** (`ffill(limit=3)`), exactly as the live pipeline can.
- `tests/test_features.py::test_features_never_use_future_data` rebuilds features with the future cut off and requires identical rows.
- The backfill now reports 279 carried-forward cells, mostly the first hours of longer rain-probability outages.

**3. The reported scores were optimistic.** The same 150 days were used both to *choose* models and to *report* them.
- The split is now **train | validation (150 d) | test (30 d)**, with 24 h purged before each.
- Validation chooses models and decides champion/challenger. The **test period is never used for any choice**, and all reported scores come from it (`rescore_on_test` also covers kept champions).
- Registry metrics are test scores plus `<metric>_val_rmse`.

**4. Validation never covered winter.** `seasonal_backtest` re-trains each deployed model type on data before 2025-12-01 and scores it on **Dec 2025 – Feb 2026**, the smog season, against persistence.

**5. Feature versioning.** `features.FEATURE_VERSION` ("2.1-causal") is stored in each model's meta. Champion/challenger **replaces a champion outright when its feature version differs**, because scores across different feature definitions aren't comparable. The first retrain after the fix had kept six v2 models trained on the old features. v4 replaced all of them.

**6. Serve models refit on all data (found in the first live agent run).** With validation and test held out, the served models' training data ended in June, six months before serving. A drift-triggered retrain moved that window by only a day, so it could never adapt to recent conditions. Now:
- The **holdout fit** (training split only) is used to choose the model, for champion/challenger and for the reported test scores. It is kept in the bundle as `eval_components`.
- The **chosen configuration is then refit on all labelled data** (`refit_for_deployment`), and that refit is what gets served.
- Out-of-sample hindcasts for the ledger also come from the holdout fits.
- A champion bundle from before this change is replaced outright.

**Results:** v4 was the first model on causal features. v5 has the same holdout scores, so the table below applies, and serves refits on all data.

**Final results: `skysentinel_forecaster` v4.** The split is train 2024-12-01 → 2026-06-11, validation 2026-06-12 → 11-09, **test 2026-11-10 → 12-10** (720 h).

| Metric | Deployed | Test RMSE | Test R² | Test skill vs persistence | Winter skill |
|---|---|---|---|---|---|
| Temperature | RF | 0.53 °C | 0.98 | **+61%** | +47% |
| Humidity | RF | 4.5 % | 0.96 | **+71%** | +65% |
| Wind speed | LSTM | 0.47 m/s | 0.65 | **+48%** | +37% |
| Wind direction | RF | 24.2° | | **+57%** | +53% |
| Precipitation | Ridge | 0.057 mm/h | 0.18 | +35% | +36% |
| Rain probability | LSTM | 5.5 pp | 0.36 | +23% | +42% |
| UV index | RF | 0.13 | 0.99 | +20% | +14% |
| AQI | RF, trained from 2025-04 | 23.0 | 0.72 | +18% | **−3%** |

**Honest conclusions:**
- **The weather metrics have strong skill in every season, driven by the NWP features (D14).**
- **AQI has modest skill in Nov–Dec and none in peak winter.** In the backtest the RF trained from 2025-04 scored −3% and the full-history RF −9%. No forecast of the pollution source itself is available (Open-Meteo has no "previous runs" for air quality), and winter smog episodes are driven by emissions and inversions that our features don't capture.
- **The test period contains only 4 rain events**, so rain precision and recall aren't meaningful.
- The LSTM now wins two targets on validation (wind speed, rain probability), helped by the NWP inputs. SARIMAX wins none.
- **Test scores are higher than validation for several metrics.** The test month (Nov–Dec) is drier and calmer than the validation period (Jun–Nov, monsoon). Scores depend on the season, which is why the winter backtest is reported too.

## D16: Agent layer design (2026-12-11)
**One LangGraph `StateGraph`** (`src/skysentinel/agents.py`): `START → forecast → alert → (report if daily or a new alert) → drift → END`.
- Nodes share an `AgentState`.
- Non-serialisable inputs (features, model, log sink) go in through a `Context`.
- Each node is wrapped: **an exception is written to `agent_failures` and the graph carries on**, so for example a failed report never stops drift monitoring.

**Forecast Agent:**
- Uses the latest features plus the registry champion.
- Any metric the model can't predict, for example because of missing inputs, falls back to persistence and is labelled as such.
- Every value goes to the **Forecast Ledger** (`forecast_ledger` FG), keyed `<origin>_<metric>`.

**Alert Agent:**
- **Hazards come from deterministic rules only** (`alerts.py`): US EPA AQI bands; NOAA heat index from temperature and humidity (humidity's hazard is felt as heat); hourly rain intensity (≥ 2.5 / ≥ 7.6 mm/h) and rain probability ≥ 70%; WHO UV bands; Beaufort wind; and dusty dry wind (≥ 8 m/s at < 30% humidity).
- Three audiences: the general public, sensitive groups and outdoor workers.
- **The LLM only words the messages.** It gets one JSON call for all new alerts and is validated to cover every hazard and audience.
- **A new alert is one whose hazard wasn't active in the last 3 hours, or whose severity rose.** Ongoing alerts reuse the earlier wording, so the LLM isn't called every hour.

**Weather Report Agent:**
- A news-style report of 120–180 words, written from structured facts only (forecast, current values, alerts).
- Runs daily and after a new alert. Output is validated to 60–320 words and must not be JSON.

**LLM fallbacks (`llm.py`):**
- Chain: `gpt-oss-120b` → `gpt-oss-20b` → a deterministic template, so the agents **never fail because of the LLM**.
- Every attempt (prompt, response, latency, status, error) goes to `agent_calls`; failed attempts and template fallbacks also go to `agent_failures`.
- Groq is called over plain HTTPS, with no extra SDK.

**Logs:** six offline HUDI feature groups (`logstore.py`): `forecast_ledger`, `alerts_log`, `weather_reports`, `agent_calls`, `agent_failures` and `drift_log`. Local JSONL files are used for dry runs and tests.

**Memory between runs** comes from the Forecast Ledger (for model drift), the alerts log (new vs ongoing) and the drift log (retrain cooldown).

**Hourly CI** runs ingestion and agents in **one process** (`run_agents.py --ingest`), so the Forecast Agent uses the fresh rows without waiting for Hopsworks materialisation.

**Hindcasts:** `--hindcast-days N` seeds the ledger with **out-of-sample** hindcasts (origins after the model's training data), marked `source=hindcast`, so model drift can be checked from day one.

## D17: Drift detection (2026-12-11)
**Data drift (`drift.py`):**
- PSI (10 quantile bins, ε-smoothed) plus the KS statistic, for 10 monitored features: AQI, PM2.5, temperature, humidity, wind, pressure, UV, and three NWP inputs.
- Compares the last 7 days with a **seasonally matched reference**: training rows within ±15 days of the same day of year, wrapping across New Year.
- Comparing December with the whole training year would flag "drift" every season (D12). The matched reference flags only what is unusual for the time of year.
- Thresholds: PSI ≥ 0.10 moderate, ≥ 0.25 significant.

**Model drift:**
- The live RMSE of Forecast Ledger entries over the last 7 days, joined with actual values, divided by the model's expected (test) RMSE.
- A ratio ≥ 1.5 is significant. At least 48 matched forecasts are needed.
- The RMSE must also have grown by a practically meaningful amount (AQI 10, temperature 0.5 °C, precipitation 0.2 mm, rain probability 5 points, humidity 3 points, UV 0.5, wind speed 0.5 m/s, direction 10°). Without this floor the first real run flagged UV at 1.86× because its error went from 0.12 to 0.23 UV units: harmless, and not worth a retrain.

**Decision and action:**
- Retrain if any metric shows significant model drift, or at least 3 features show significant data drift.
- The Drift Agent then calls the GitHub `workflow_dispatch` API for `train.yml`, with the reason as input (wired up in Step 7).
- **24-hour cooldown**, read from the drift log.

**Logging:** daily runs log a full snapshot to `drift_log`. Hourly runs log only significant events, with the action taken.

## D18: CI/CD on GitHub Actions (2026-12-12)
**Workflows (`.github/workflows/`):**
- `hourly.yml`: cron `7 * * * *`. Runs `run_agents.py --mode hourly --ingest` (fetch, features, Hopsworks write, agents in one process, D16). Minute 7 gives the sources time to publish the last hour.
- `daily.yml`: cron `20 1 * * *` (06:20 Karachi). Runs `train.py --reason scheduled`, then `run_agents.py --mode daily`. The agent run goes ahead even if training fails, because it uses the registered champion.
- `train.yml`: `workflow_dispatch` only, with `reason` and `fast` inputs. The Drift Agent dispatches it with `reason="drift: ..."`.
- `tests.yml`: unit tests (`-m "not live"`) on push and pull request. No secrets needed.
- A shared composite action (`.github/actions/setup`) installs Python 3.11 with a pip cache. `requirements.txt` already pulls CPU-only PyTorch.

**No personal access token.** The Drift Agent uses the built-in `GITHUB_TOKEN` with `permissions: actions: write`. GitHub does not start runs for most events made with this token, but `workflow_dispatch` is an exception, so a PAT (`GH_DISPATCH_TOKEN`) is not needed. The code still prefers `GH_DISPATCH_TOKEN` if one is set.

**Concurrency:** `daily.yml` and `train.yml` share the `training` group, so two trainings never run at once. Hourly runs queue in their own group instead of overlapping.

**Dashboard assets are committed back.** Training writes metrics and SHAP plots to `app/assets/`. CI commits them back to `main` as `github-actions[bot]` with `[skip ci]`, only when they changed. Streamlit Community Cloud serves straight from the repo, so the dashboard picks them up without extra storage. The daily commit also keeps the repo active, so GitHub does not disable scheduled workflows after 60 days without activity.

**Cost:** the repository is public, so Actions minutes are free and unlimited. Hourly runs (about 3–5 minutes each, mostly install time with a warm pip cache) would not fit the 2,000-minute private-repo quota.

**Secrets:** `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT`, `OPENWEATHER_API_KEY`, `AQICN_TOKEN` and `GROQ_API_KEY`, set as repository secrets. City settings use the defaults in `config.py`.

**Found in the first CI runs (2026-12-12):**
- **Hopsworks free tier runs about one Spark job at a time.** Each write starts an offline materialisation job. With `wait_for_job=False`, one hourly run fired 5–6 at once, and the extras were refused ("exceeded quota: small"). The rows were silently not committed. One lost write was the hourly `drift_log` row, so the 24 h retrain cooldown didn't see it and a second retrain was requested 8 minutes later.
  - **Fix:** `feature_store.insert` waits for each job, so writes run one after another. If a job is refused, it re-runs the materialisation job up to 4 times, 60 s apart. Re-running works because the rows are already uploaded and wait for the next job run. We checked this: a write with no job made no HUDI commit, and a manual job run then committed it.
  - All agent and pipeline writes use it. `run_agents.py --no-wait` keeps the old fire-and-forget behaviour for quick local runs.
  - An hourly run now takes longer (each job takes about 1–1.5 minutes), which is fine with free minutes.
- **One skipped run left a hole in the feature store.** The last local run and the first CI run were more than 24 h apart, and each run wrote only its newest 24 rows, so 2026-12-11 03:00 was never written. `add_targets` then refused the incomplete index and training failed.
  - **Fix 1:** hourly runs fetch 96 h and rewrite the newest 48 h (an idempotent upsert), so one missed or late cron run heals itself.
  - **Fix 2:** `make_dataset` reindexes to a complete hourly index. A missing hour becomes a NaN row, the 24 h shift stays aligned and the models mask it out. There is a unit test for this.
- **AQICN has no live Karachi station right now.** Its map API returns no stations within 3° of the city, and the US Consulate station last reported in March 2025. The fetcher fails cleanly and fusion uses the other AQI sources (D7), so nothing breaks.

## D19: Champion/challenger needs a real margin (2026-12-12)
**Problem:** the challenger replaced the champion whenever its validation RMSE was lower by any amount. The first CI runs registered v6 and v7 within 40 minutes, for gains of 0.1–0.4%. That is noise, not real improvement. AQI even switched its best model from a Random Forest to persistence (10.098 vs 10.136). The version history became meaningless, and model families flipped back and forth on noise.

**Rule (`training.challenger_wins`), per target, on the same recent validation rows:**
- **Replace** if the challenger's RMSE is at least **1% lower** (`MIN_IMPROVEMENT`).
- **Also replace** if the champion's served fit is more than **30 days** older than the challenger's (`MAX_CHAMPION_LAG_DAYS`) and the challenger is within 1% of it. Without this, a kept champion would serve a fit that never sees new data. Karachi's regimes are seasonal (D12), so that matters.
- **Otherwise keep** the champion. A clearly worse challenger never replaces it, however stale the champion is.
- Feature-version changes still replace outright (D15).

**Check:** a fast retrain on the same data as v7 now keeps v7 for all 8 targets and registers nothing. One of those, UV, has a 0.4% better challenger, which is correctly not enough. There is a unit test for the rule.

## D20: Dashboard design (2026-12-12)
**Concept: a Karachi "24-hour watch board",** laid out like a harbour-master's watch log rather than a generic metrics template. Flat surfaces on a warm chart-paper plane (`#f4f2ec`), white cards, a heavy rule under the masthead, and monospace only for metadata (coordinates, timestamps, kickers). No gradients, glows or decorative colour.

**Design method:** the dataviz skill's procedure.
- The chart form is picked from each block's job: one hero number, rails, lines and bars.
- Colour is assigned by its job:
  - categorical slots in fixed order: blue is always "forecast", orange is always "observed"
  - one blue ramp for the normal-range band
  - status colours only for alerts and LLM outcomes, always with an icon and a label
- The palette was validated with the skill's script. All-pairs CVD ΔE is at least 12.6 and normal-vision ΔE at least 23. Orange and aqua are below 3:1 against white, so every chart has direct labels or a table view.
- Thin marks (bars at most about 24 px, 2 px lines), a single y-axis, hairline grids and hover tooltips everywhere.

**The signature element is the horizon rail.** For each metric, one line shows the value now, the forecast for the same hour tomorrow, and the **normal range for that local hour at this time of year**: the interquartile range of all history within ±15 days of the day of year. It answers "is tomorrow unusual for Karachi?", which a bare number cannot.
- Rails keep a minimum span per metric, so a 0.4% rain chance doesn't look large when the normal is exactly 0.
- "Above" and "below normal" are judged on displayed (rounded) values.
- Wind direction is circular, so it gets a compass instead. The compass is an SVG data-URI `<img>`, because Streamlit's HTML sanitiser strips inline `<svg>`.

**Pages (`app/streamlit_app.py`, `app/views/`):**
- **Watch:**
  - the AQI hero with its EPA category
  - the agent's bulletin
  - the rails
  - active alerts, with the three audience messages
  - the next 24 hours: observed values flowing into the forecast path assembled from the hourly runs
  - "what we said vs what happened": the ledger against actuals, with live RMSE against the expected test RMSE
- **Agent activity:**
  - a run heartbeat, one cell per hour, which makes skipped cron runs visible
  - LLM call outcomes and latency
  - failed calls
  - the alerts log
  - PSI drift on a log scale with the 0.10 and 0.25 thresholds
  - the model-drift table and retrain decisions
- **Models & SHAP:**
  - test and winter-backtest skill against persistence
  - registry decisions
  - every model family per metric, with the deployed one highlighted and the rest grey
  - interactive SHAP top features, with the original plots kept
- **Data & EDA:** sources and fusion, two years day by day, and the refreshed EDA figures with their findings.

**Data access:** Hopsworks via the same `feature_store`/`logstore` code, cached for 10–15 minutes. Training, SHAP and EDA outputs come from `app/assets/`, which CI keeps fresh (D18). If Hopsworks is unreachable, the app falls back to the local snapshot and says so in the masthead. `app/requirements.txt` is a slim dependency set for Streamlit Cloud, without torch or scikit-learn. Secrets come from `st.secrets` and are copied into the environment before `skysentinel.config` is imported.

**Not done:** a dedicated dark theme. The app pins Streamlit's light theme. A real dark mode needs its own validated steps, not an automatic colour flip.
