# Progress tracker

Rules: work one step at a time, and test each step before ticking it. Update this file at the end of every session.

**Current step: 8. Dashboard (Streamlit): built, deployment pending.** Steps 1–7 are done and pushed. Model: `skysentinel_forecaster` v7 (registered by the first CI daily run).

**Next session, start here** (in this order):
1. **Cron schedules: not proven yet.** Check `gh run list --workflow hourly.yml --event schedule` and the same for `daily.yml`. Up to 06:17 UTC on 2026-12-12, the slots at 04:07, 05:07 and 06:07 had all been skipped: only manual dispatches had run. Everything else checked out (workflows `active`, default branch `main`, repo not archived, valid cron). GitHub often delays new schedules, but if scheduled runs are still missing:
   - push a small change to `hourly.yml`, which re-registers the schedule;
   - if that fails, consider an external free trigger for `workflow_dispatch`.
   Either way, the 48 h rewrite heals the gaps (D18).
2. **Check the hourly workflow on CI with the new retry code.** So far it has passed locally, and the daily CI run used the same code, but no hourly run on GitHub has.
3. **Test the slim dashboard install:** a fresh Python 3.11 venv with only `app/requirements.txt`, then `streamlit run app/streamlit_app.py`. Locally the app has only run in the full project venv.
4. **Render the alert panel with test alert rows** (for example a LocalSink JSONL fixture). There were no real hazards in the last 8 days, so only the "no hazard" state has been seen.
5. **Deploy on Streamlit Community Cloud** (needs the user's account): repo `Farrukh776/skysentinel`, branch `main`, entrypoint `app/streamlit_app.py`, Python 3.11, secrets `HOPSWORKS_API_KEY` and `HOPSWORKS_PROJECT`. Then check the public URL.
6. Then **Step 9**: `docs/REPORT.md` and README (D1–D20 are the source material).

**Known gaps (not bugs):**
- The live API tests weren't re-run on 2026-12-12. `test_fetchers_live` for AQICN will fail while AQICN has no live Karachi station (D18).
- The dashboard has no dark mode (light theme is pinned, D20), and the mobile layout hasn't been checked.
- The first dashboard visit takes about 40 s (Hopsworks login and reads), with a spinner meanwhile.
- C: is nearly full. Keep `TMP`, `TEMP`, `MPLCONFIGDIR` and `NUMBA_CACHE_DIR` pointed at `D:\ds\.tmp`.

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
- [x] Refreshed on v2 data (2026-12-12): 17,789 rows, new NWP-vs-persistence figure and notebook section 11; findings unchanged (AQI Dec peak 181 → 179)

### 5. Training pipeline ✅ (2026-12-11)
- [x] Time-based split: last 150 days are validation, with a 24 h purge gap (D13)
- [x] Persistence baseline (value 24 h ago) scored for every target
- [x] Ridge, Random Forest (plus AQI "recent" variants), SARIMAX (exact vectorised 24-step forecasts) and a multi-output LSTM (PyTorch)
- [x] RMSE, MAE and R² per metric and model; circular error for wind direction; rain-event precision/recall; skill vs persistence (`app/assets/training/`)
- [x] Model Registry with champion/challenger per target on leak-free rows: `skysentinel_forecaster` v1 registered and verified (download + forecast)
- [x] NWP day-ahead features (D14): feature groups v2 re-backfilled; v2 model replaced v1 on 7 of 8 targets (humidity +52%, wind direction +51%, temperature +44%, wind speed +44%, AQI +10% skill vs persistence)
- [x] SHAP for every target (`app/assets/shap/`); `scripts/train.py` with `--from-cache`, `--no-registry`, `--fast` and `--reason`; 28 unit tests pass
### 6. Agentic layer (LangGraph) ✅ (2026-12-11)
- [x] One `StateGraph`: forecast → alert → (report if daily or a new alert) → drift; shared `AgentState`; failing nodes are logged and the run continues (D16)
- [x] Forecast Agent: champion model → 24 h forecast → **Forecast Ledger**; persistence fallback per metric
- [x] Alert Agent: fixed rules for all six metrics (EPA AQI, NOAA heat index, rain, WHO UV, Beaufort wind, dust); three audiences; the LLM words the messages, validated as JSON, with a template fallback; new vs ongoing alerts
- [x] Weather Report Agent: 120–180-word news report from facts only; daily and after new alerts; LLM output validated, template fallback
- [x] Drift Agent: PSI/KS against a seasonally matched training reference, plus model drift (ledger vs actuals ÷ test RMSE); retrain via GitHub `workflow_dispatch` with a 24 h cooldown (D17)
- [x] Logs in Hopsworks: `forecast_ledger`, `alerts_log`, `weather_reports`, `agent_calls`, `agent_failures`, `drift_log`; LLM chain gpt-oss-120b → 20b → template
- [x] `scripts/run_agents.py` (`--mode`, `--ingest`, `--hindcast-days`, `--local`); 11 agent tests (outage fallback, dedup, report trigger, retrain cooldown, drift floor); 43 unit tests pass
- [x] First real run: Groq report written, 0 errors. Real data drift found (this week is humid and warm vs December norms; AQI is half of the 2024-25-dominated reference)
- [x] Real hourly run verified: about 24 s, 0 errors; model drift measured on 168 matched forecasts per metric; an absolute error floor stops harmless retrain requests (D17)

### Fixes before Step 6 (honest self-review, D15)
- [x] Fusion offset and imputation made strictly past-only, with a test that rebuilds features without the future
- [x] Train | validation | **untouched 30-day test** split; all reported scores come from the test set
- [x] Winter 2025-26 backtest: weather skill holds (+14% to +65%), AQI has no winter skill (−3%)
- [x] Feature versioning in champion/challenger; serving refits on all data, with holdout fits kept for scoring
### 7. CI/CD (GitHub Actions)
- [x] Workflows written: `tests.yml`, `hourly.yml`, `daily.yml`, `train.yml`, plus shared setup and commit-assets actions; YAML parses, 43 unit tests pass locally (2026-12-12)
- [x] Hourly job: ingestion, then the agents (`hourly.yml`, passed on CI; local real run with job retries passed)
- [x] Daily job: training, then the report (`daily.yml`, passed on CI in 14 min: v7 registered, assets committed, Groq report, 0 errors)
- [x] Training triggered by drift: the Drift Agent dispatched `train.yml` with the built-in `GITHUB_TOKEN`; the 24 h cooldown blocks repeats (D18)
- [x] Repository secrets set up (5 keys; no PAT needed)
- [x] Fixes from the first runs: retry refused Hopsworks jobs, rewrite the last 48 h hourly, tolerate gaps in training (D18); 47 unit tests pass
- [x] Champion/challenger margin: replace only if ≥ 1% better, or within 1% when the champion is > 30 days staler (D19); 48 unit tests pass

### 8. Dashboard (Streamlit)
- [x] Forecast cards and charts for all six metrics, plus the news report (Watch page: hero, horizon rails, next-24 h path, track record; D20)
- [x] Agent Activity panel with alerts (heartbeat, LLM calls, alerts log)
- [x] EDA and SHAP pages (Data & EDA, Models & SHAP)
- [x] Drift events and failed LLM calls (Agent activity page)
- [x] Checked locally against live Hopsworks in the browser; 4 helper tests (52 unit tests pass)
- [ ] Slim install (`app/requirements.txt`) tested in a clean venv
- [ ] Alert panel checked with real or fixture alerts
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
- **2026-12-11 (Step 5):** Built and ran the training pipeline (about 8 minutes). The deployed models beat persistence on all 8 targets, but only by 2–24%. SARIMAX and the LSTM underperform persistence on most targets, and rain events are not predictable from current features. These are honest findings for the report. Model v1 registered. Proposed next improvement: NWP forecast features (D13). C: is critically low; the Codex app's runtime cache on C: keeps growing.
- **2026-12-11 (NWP):** Added day-ahead forecasts from Open-Meteo's Previous Runs API, aligned to origin with no leakage. Moved to feature groups v2 and re-backfilled. Retrained: v2 registered after replacing v1 on 7 of 8 targets. Champion/challenger was exercised for real for the first time (rain probability kept v1). Live forecast from v2 verified.
- **2026-12-11 (self-review + Step 6):** Found and fixed two small future leaks (fusion offset, interpolation), optimistic scores (no separate test set), a missing winter evaluation, champions kept across feature changes, and served models that never saw the last 6 months. Built the LangGraph agent layer with six Hopsworks log groups. The first real run worked: Groq report written, real data drift detected. Log history is now prefetched once per run (repeat reads had hung). A real hourly run takes about 24 s with 0 errors; model drift is measured on 168 matched forecasts per metric. Added an absolute floor so tiny errors (UV 0.12 -> 0.23) no longer request a retrain. 43 unit tests pass.
- **2026-12-12 (Step 7):** Wrote the GitHub Actions workflows (D18). Chose the built-in `GITHUB_TOKEN` over a PAT for drift-triggered retrains, and committing `app/assets` back from CI so the dashboard sees fresh training results. The repo is public, so hourly runs cost nothing.
- **2026-12-12 (Step 7, CI runs):** Set the secrets and pushed. The first runs found three real problems. (1) Hopsworks' free tier allows about one Spark job at a time, so parallel writes were silently refused; one lost `drift_log` row let a second retrain through the cooldown. (2) A gap of more than 24 h between runs left a missing hour, which broke training. (3) AQICN has no live Karachi station. Fixed (1) with waited, retried writes, proven by a manual job re-run committing a pending write. Fixed (2) with 48 h rewrites and gap-tolerant targets. (3) was already handled by fusion. After the fixes, the hourly, fast-train and full daily runs all pass on CI.
- **2026-12-12 (D19):** Added a champion/challenger margin after CI registered v6 and v7 for 0.1–0.4% gains. A fast retrain on the same data now keeps v7 for all 8 targets.
- **2026-12-12 (EDA refresh + Step 8):** Refreshed the EDA on v2 data and added the NWP-vs-persistence analysis (findings unchanged). Built the Streamlit dashboard with the dataviz skill's method (D20): four pages, horizon rails against seasonal normals, a run heartbeat, drift on a log scale and SHAP. Checked in the browser against live Hopsworks; fixed the masthead padding, a rail-scale bug for near-zero rain, the compass being stripped by the sanitiser, and thick bars. The hourly cron had still not fired about 2 h after the push.
- **2026-12-12 (end of session):** No scheduled run by 06:17 UTC (three hourly slots skipped). The cron, the CI hourly run with retries, the slim dashboard install and the alert panel with data are all still unverified; they are first in the next-session list. Model v7 is in service; 52 unit tests pass.
