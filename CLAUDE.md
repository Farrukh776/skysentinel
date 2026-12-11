# Project context for Claude sessions

**Read [docs/PROGRESS.md](docs/PROGRESS.md) first.** It shows which step is current and what's left. Read [docs/DECISIONS.md](docs/DECISIONS.md) before changing design choices.

## What this is
This is an internship data-science project. It forecasts six weather and air-quality metrics for **Karachi** 24 hours ahead:
- AQI
- temperature (°C)
- precipitation (mm and rain probability)
- humidity (%)
- UV index
- wind (speed and direction)

It is an end-to-end serverless ML pipeline:
- **Feature store and model registry:** Hopsworks
- **Models:** SARIMAX, Ridge/Random Forest and LSTM, compared against a 24-hours-ago baseline
- **Agents:** a LangGraph agent layer with Forecast, Alert, Weather Report and Drift agents
- **LLM:** Groq, with fallbacks
- **Scheduling:** GitHub Actions
- **Dashboard:** Streamlit
- **Explainability:** SHAP

The full brief is in [docs/BRIEF.md](docs/BRIEF.md). The final deliverables are the GitHub repo URL, a deployed public dashboard and a report.

## How to work here
- **Build one step at a time and test each step before moving on.** The user explicitly asked for this.
- **Use only free tiers and services:**
  - OpenWeather, AQICN, Open-Meteo (no key needed)
  - Hopsworks serverless
  - Groq
  - Streamlit Community Cloud
  - GitHub Actions
- **Keep secrets out of git.** They live only in `.env` locally and in GitHub Secrets in CI. Never print or commit them.
- **Update docs at the end of every session:**
  - Update [docs/PROGRESS.md](docs/PROGRESS.md): tick finished items and add a dated session-log entry.
  - Add any design choice to [docs/DECISIONS.md](docs/DECISIONS.md). The final report draws on it.

## Environment
- **Windows, PowerShell.** Use the **Python 3.11** venv at `.venv`. The system default is Python 3.14, which Hopsworks and TensorFlow/PyTorch don't support.
- **Install:** `.venv\Scripts\python.exe -m pip install -r requirements.txt; .venv\Scripts\python.exe -m pip install -e .`
- **Unit tests:** `.venv\Scripts\python.exe -m pytest -q -m "not live"`
- **All tests, including live API calls:** `.venv\Scripts\python.exe -m pytest -q -rs`

## Layout
```
src/skysentinel/    package (config, aqi, fetchers; later: features, training, agents)
tests/              pytest; mark tests that hit real APIs with @pytest.mark.live
scripts/            entry points run by GitHub Actions (feature_pipeline, backfill, train, agents)
app/                Streamlit dashboard
notebooks/          EDA
docs/               BRIEF, PROGRESS, DECISIONS, REPORT
.github/workflows/  hourly, daily and drift-triggered jobs
```

## Conventions
- **Timestamps** are hourly, UTC and tz-aware. The index is named `timestamp`.
- **Raw-source column prefixes:**
  - `ow_`: OpenWeather weather
  - `owa_`: OpenWeather air pollution
  - `aqicn_`: AQICN
  - `om_`: Open-Meteo weather
  - `omaq_`: Open-Meteo air quality
  - `nwp24_`: Open-Meteo day-ahead forecast **for t+24, stored at origin t** (it was published at or before t; D14)
- **Target names** come from `config.TARGETS`.
- **AQI** is always on the US EPA 0–500 scale. OpenWeather's own 1–5 band is converted in `aqi.py`.
