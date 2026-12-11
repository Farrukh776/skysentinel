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

**To decide in Step 5.**

## Open questions
- **Fusion rule:** source priority (station > satellite/model) vs averaging. Decide in Step 2.

## D6: LLM models and fallback chain (2026-12-09)
`llama-3.3-70b-versatile` has been retired on Groq, so we use:
- **Primary:** `openai/gpt-oss-120b`
- **First fallback:** `openai/gpt-oss-20b`
- **Last resort:** a fixed text template, used when both models fail

Both models answered a test call in about 1 second. They are reasoning models, so call them with `reasoning_effort="low"` and a `max_tokens` of a few hundred. A small limit gets used up by the reasoning step.

## D5: Project name is SkySentinel (2026-12-09)
The package is `skysentinel`. The name puts the agent layer front and centre: hazard alerts and drift monitoring "standing guard" over Karachi's sky.

Tagline: *"24-hour weather & air-quality forecasts for Karachi, guarded by AI agents."*
