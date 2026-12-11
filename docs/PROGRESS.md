# Progress tracker

Rules: work one step at a time, and test each step before ticking it. Update this file at the end of every session.

**Current step: 5. Training pipeline.** Steps 1–4 are done. Read D12 before modelling (regime shift, persistence baseline, target handling).

## Steps

### 1. Setup and raw data fetchers ✅ (2026-12-09)
- [x] Python 3.11 venv, `pyproject.toml`, `requirements.txt`, `.gitignore`, `.env.example`
- [x] Fetchers: OpenWeather (current weather and air), AQICN, Open-Meteo (weather and air, live and history)
- [x] US AQI conversion, with unit tests
- [x] Live tests for Open-Meteo pass
- [x] Live tests for OpenWeather and AQICN pass (2026-12-11)

### 2. Feature pipeline (hourly) ✅ (2026-12-11)
- [x] Fuse sources into one row per UTC hour: source priority, offset-corrected fallback, secondary AQI kept as a feature (D7)
- [x] Imputation strategy: fill gaps of ≤ 3 hours only, step variables forward-fill only, clip to physical ranges, count imputed cells per row (D8)
- [x] Time features (local hour, day of week, month, day of year, weekend, cyclical sin/cos) and derived features (diff 1h/3h, rolling means over 6h/24h, 24h lag, wind u/v): 88 columns in total
- [x] AQICN fixed: the geo feed returned Ahmedabad, India, so we now pick the nearest fresh station within 50 km (D9)
- [x] Hopsworks: `raw_observations` v1 and `weather_aqi_features` v1, using HUDI upserts on `ts_unix` (D10)
- [x] `scripts/feature_pipeline.py` (`--dry-run`, `--wait`) tested end to end: two real runs give 24 unique rows and 0 NaN; 13 unit tests and 5 live tests pass
### 3. Historical backfill ✅ (2026-12-11)
- [x] `scripts/backfill.py` runs the same `build_features` code over 2024-12-01 → now in 90-day chunks, with 48 extra hours of context, a raw parquet cache and skipping of hours already stored (D11)
- [x] Fusion offset changed to a local ±7-day median, because the bias between AQI sources is seasonal (D7)
- [x] Targets come from `features.add_targets` (shift 24 hours ahead). The newest 24 rows have no target and are used for inference only.
- [x] Verified in Hopsworks: 17,761 rows in both groups, unique keys and no missing hours. 17,737 usable training rows per metric (17,645 for `rain_prob`). Stored data matches the local build, except for 1 live hour.
- [x] `feature_store.read_features` and `read_raw` normalise Hopsworks' `Etc/UTC` microsecond timestamps; 17 unit tests pass
### 4. EDA ✅ (2026-12-11)
- [x] `notebooks/01_eda.ipynb` (executed, no errors): overview, missing data, distributions, seasonality, daily cycle, AQI sources and regime shift, correlations, autocorrelation, wind regimes, persistence baseline, implications for modelling
- [x] 8 figures and `eda_summary.json` in `app/assets/eda/`, built by `skysentinel.eda` (smoke-tested)

### 5. Training pipeline
- [ ] Time-based train/validation split
- [ ] Baseline: the value from 24 hours ago
- [ ] SARIMAX, Ridge/Random Forest and LSTM models
- [ ] RMSE, MAE and R² for each metric and model
- [ ] Model Registry, replacing the current model only if the new one is better
- [ ] SHAP explanations

### 6. Agentic layer (LangGraph)
- [ ] Shared state and the Forecast Ledger
- [ ] Forecast Agent
- [ ] Alert Agent: fixed rules, three audiences, LLM with a template fallback
- [ ] Weather Report Agent: LLM with a template fallback
- [ ] Drift Agent: data drift (PSI or KS) and model drift (live error vs validation error), which triggers training
- [ ] Logs in Hopsworks: forecast ledger, agent calls, failures, drift

### 7. CI/CD (GitHub Actions)
- [ ] Hourly job: ingestion, then the agents
- [ ] Daily job: training, then the report
- [ ] Training triggered by drift (`workflow_dispatch` called from the Drift Agent)
- [ ] Repository secrets set up

### 8. Dashboard (Streamlit)
- [ ] Forecast cards and charts for all six metrics, plus the news report
- [ ] Agent Activity panel with alerts
- [ ] EDA and SHAP pages
- [ ] Drift events and failed LLM calls
- [ ] Deployed to Streamlit Community Cloud with a public URL

### 9. Report and submission
- [ ] `docs/REPORT.md`: data sources, imputation, models, issues and fixes, agent performance
- [ ] README with the architecture diagram, setup and the dashboard URL
- [ ] Repository pushed to GitHub, URL submitted

## Session log
- **2026-12-09:** Project scaffold and fetchers built. 6 tests pass. Brief, CLAUDE.md, PROGRESS and DECISIONS written. Project named **SkySentinel** and the package renamed to `skysentinel`; tests still pass. Note: the C: drive is full, so pip needs `$env:TMP='D:\ds\.tmp'`. The Groq key is in `.env` and both models were tested (D6). The OpenWeather, AQICN and Hopsworks keys are still missing.
- **2026-12-11:** Pip cache cleared (C: was full). OpenWeather, AQICN and Hopsworks keys added to `.env`. All 5 live tests pass. Installed `hopsworks[python]` 5.2.5, and login works in about 19 s (server eu-west). Every key is now in place.
- **2026-12-11 (Step 2):** Built `features.py`, `ingest.py`, `feature_store.py` and `scripts/feature_pipeline.py`. Found that the AQICN geo feed returns a station in India, and fixed it. Found that the AQI sources disagree (OpenWeather about 60, Open-Meteo about 80, AQICN station 149), so priority fusion is used instead of averaging. Hopsworks 5's DELTA format doesn't work from Windows, so we use HUDI. Written to Hopsworks and verified by reading back.
- **2026-12-11 (Step 3):** Backfilled 2 years into Hopsworks (17,737 new rows; jobs took about 4 minutes). OpenWeather air is missing whole days (4.2% of hours), which are filled from Open-Meteo with a local offset. Found that AQI is strongly seasonal (winter about 240, Sep about 50) and that Karachi rain is rare. Fixed reading data back from Hopsworks (time zone `Etc/UTC`).
- **2026-12-11 (Step 4):** Built the EDA module and an executed notebook. Key finding: an OpenWeather AQI regime shift (winter 2024–25 mean 228 vs 2025–26 mean 125). Persistence baselines computed. Fixed wind-direction plots (seam at E) and a file-encoding mistake. 18 tests pass. Note: C: is down to about 0.5 GB free.
