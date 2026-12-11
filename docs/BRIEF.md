# Project brief (as given by the internship)

## Overview
Forecast six weather and air-quality metrics for your city over the next 24 hours using a fully managed serverless stack.

Build an end-to-end machine learning pipeline with:
- automated data collection
- feature engineering
- model training
- a deployed web dashboard

A LangGraph agent layer produces forecasts, writes alerts and a news-style weather report, and monitors data and model drift. Log every agent decision.

**Metrics to predict:**
- AQI
- temperature (°C)
- precipitation (mm and rain probability)
- humidity (%)
- UV index
- wind (speed and direction)

## Required stack
- Python and Git
- Scikit-learn
- TensorFlow or PyTorch
- SARIMAX or Prophet
- Hopsworks (Feature Store and Model Registry)
- LangGraph
- Any LLM API, such as the free Groq API
- GitHub Actions
- Streamlit or Gradio
- OpenWeather and AQICN APIs
- SHAP or LIME

## Feature pipeline
- Fetch raw weather and pollutant data for the city from OpenWeather, AQICN and similar sources.
- Fuse the sources and align them in time into one record per timestamp. Options: average them, use source priority, or keep both as separate features.
- Impute missing values from API downtime or sensor gaps, using a documented strategy.
- Compute time-based features (hour, day, month) and derived features (rate of change, rolling averages).
- Store features and raw observations in the Hopsworks Feature Store.
- Run the pipeline every hour.

## Historical backfill
- Run the same feature pipeline for past dates to build training data.
- Create targets by shifting observations 24 hours ahead.
- Use the newest 24 hours, which have no target yet, for forecasting only.

## Training pipeline
- Fetch features and targets from the Feature Store.
- Train and evaluate at least three models from different families:
  - statistical: SARIMAX or Prophet
  - classical ML: Ridge or Random Forest
  - deep learning: LSTM
- Use a time-based train/validation split.
- Compare every model against a naive baseline: the value from 24 hours ago.
- Evaluate each metric with RMSE, MAE and R².
- Store models in the Model Registry. Replace the current model only when a new one scores better on validation.
- Run daily, and whenever the Drift Agent requests training.

## Agentic layer
Build four agents as nodes in one LangGraph graph. They share state, saved in the Forecast Ledger between runs.
- **Forecast Agent:**
  - Load the latest features and the best model.
  - Produce a 24-hour-ahead forecast for each metric.
  - Save it to the Feature Store and pass it to the other agents.
  - Run hourly, after ingestion.
- **Alert Agent:** use fixed rules to check all six metrics for hazards. Write alerts for three audiences: the general public, sensitive groups and outdoor workers.
- **Weather Report Agent:** write one news-style report from the forecasts and alerts. Run daily, and after a new alert.
- **Drift Agent:**
  - Detect drift and alert the team.
  - Trigger an extra training run when drift crosses a threshold.
  - Check both data drift (live features vs training features) and model drift (recent forecast error vs usual validation error).

The Alert and Weather Report agents may use any LLM. They must have proper fallbacks.

## Logging
- **Forecast Ledger:** every model forecast, with time, metric and forecast value.
- **Agent call log:** the prompt, response, latency and status of every LLM call. Failed calls also go to the failure log.
- **Drift log:** every drift event, with time, metric, drift type, score, threshold and action taken.

Store all logs in the Feature Store.

## CI/CD
GitHub Actions should:
- run the feature/ingestion script every hour
- run training daily, and when drift is detected

## Dashboard
- **Hosting:** a free host such as Streamlit Community Cloud, Hugging Face Spaces or Render.
- **Weather report:** 24-hour forecasts for all six metrics, plus the news-style report.
- **Agent Activity panel** with alerts.
- **Model insight:** EDA and SHAP/LIME explanations.
- **Monitoring:** drift events and metrics, plus failed agent calls.

## Advanced analytics
- Thorough EDA on each metric before modelling.
- Explain the models with SHAP, LIME or another explainability method.
- Alerts for hazardous levels across all metrics.

## Final submission
Submit the GitHub repository URL only. The repository must contain:
- **Forecasting system:** an end-to-end automated forecasting system with a working agentic layer.
- **Dashboard:** the URL of the deployed, publicly accessible dashboard with every component listed above.
- **Report** covering:
  - data sources
  - imputation
  - model choices
  - issues and fixes
  - agent performance: alert quality, drift detection and LLM call failures
