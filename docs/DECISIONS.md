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

**To decide in Step 5.** The EDA (D12) shows 93% of hours are dry and persistence R² is negative, so a rain/no-rain classifier plus an amount regressor is the likely choice.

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
