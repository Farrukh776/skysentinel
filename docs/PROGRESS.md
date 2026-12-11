# Progress tracker

Rules: work one step at a time, and test each step before ticking it. Update this file at the end of every session.

**Current step: 2. Feature pipeline.** All API keys are in `.env` and tested. Ready to build.

## Steps

### 1. Setup and raw data fetchers ✅ (2026-12-09)
- [x] Python 3.11 venv, `pyproject.toml`, `requirements.txt`, `.gitignore`, `.env.example`
- [x] Fetchers: OpenWeather (current weather and air), AQICN, Open-Meteo (weather and air, live and history)
- [x] US AQI conversion, with unit tests
- [x] Live tests for Open-Meteo pass
- [x] Live tests for OpenWeather and AQICN pass (2026-12-11)

### 2. Feature pipeline (hourly)
- [ ] Fuse the sources into one row per UTC hour, using source priority and keeping some raw values as separate features
- [ ] Imputation strategy, written into DECISIONS.md
- [ ] Time features (hour, day of week, month, cyclical sin/cos) and derived features (diffs, rolling means)
- [x] Hopsworks login works: project `skysentinel`, feature store and model registry reachable (2026-12-11)
- [ ] Raw and feature groups
- [ ] `scripts/feature_pipeline.py`, tested locally end to end

### 3. Historical backfill
- [ ] Run the same pipeline over past dates (about 2 years of Open-Meteo and OpenWeather air history)
- [ ] Targets made by shifting 24 hours ahead. The newest 24 hours have no target and are used for inference only.
- [ ] Data is in Hopsworks, and row counts are verified

### 4. EDA
- [ ] Notebook: distributions, seasonality, correlations, missing data and autocorrelation for each metric
- [ ] Figures exported for the dashboard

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
