"""Data drift (PSI + KS) and model drift (live error vs. expected error) for the Drift Agent (D17).

Data drift compares the last `recent_days` of live features with the SAME weeks of the year in
the training data. Karachi's weather is strongly seasonal (D12): comparing December with the
whole training year would flag "drift" every season. A seasonally matched reference only flags
what is unusual for the time of year (e.g. the 2024-25 AQI regime change).

Model drift compares the recent RMSE of logged forecasts (Forecast Ledger joined with what
actually happened) with the model's expected RMSE (its untouched test score).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import TARGETS

MONITORED = ["aqi", "pm2_5", "temperature_c", "humidity_pct", "wind_speed_ms", "pressure_hpa", "uv_index",
             "nwp24_temperature_c", "nwp24_humidity_pct", "nwp24_wind_speed_ms"]
PSI_MODERATE, PSI_SIGNIFICANT = 0.10, 0.25
DATA_DRIFT_MIN_FEATURES = 3          # significant PSI on this many features -> retrain
MODEL_DRIFT_RATIO = 1.5              # live RMSE / expected RMSE above this -> retrain
MIN_MATCHED_FORECASTS = 48
# ...and the RMSE must also have grown by an amount that matters in practice. Without this floor a
# metric with a tiny expected error (UV ~0.12) flags "drift" on harmless noise (0.12 -> 0.23).
MIN_RMSE_INCREASE = {"aqi": 10.0, "temperature_c": 0.5, "precip_mm": 0.2, "rain_prob": 5.0,
                     "humidity_pct": 3.0, "uv_index": 0.5, "wind_speed_ms": 0.5, "wind_dir_deg": 10.0}


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with quantile bins of the reference (eps-smoothed)."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) < bins * 5 or len(cur) < 24:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (almost) constant reference, e.g. UV at night
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def seasonal_reference(train: pd.DataFrame, recent_index: pd.DatetimeIndex, window_days: int = 15) -> pd.DataFrame:
    """Training rows whose day-of-year is within ±window_days of the recent period."""
    allowed = {(int(d) - 1 + k) % 366 + 1 for d in set(recent_index.dayofyear)
               for k in range(-window_days, window_days + 1)}  # wraps across New Year
    return train[train.index.dayofyear.isin(allowed)]


def data_drift(features: pd.DataFrame, train_end, recent_days: int = 7, train_start=None) -> list[dict]:
    """PSI and KS statistic per monitored feature: recent window vs seasonal training reference."""
    from scipy.stats import ks_2samp

    end = features.index.max()
    recent = features.loc[end - pd.Timedelta(days=recent_days) + pd.Timedelta(hours=1):]
    train = features.loc[train_start:train_end]
    ref = seasonal_reference(train, recent.index)
    out = []
    for col in MONITORED:
        if col not in features:
            continue
        r, c = ref[col].dropna().to_numpy(), recent[col].dropna().to_numpy()
        score = psi(r, c)
        ks = float(ks_2samp(r, c).statistic) if len(r) and len(c) else float("nan")
        level = ("n/a" if np.isnan(score) else "significant" if score >= PSI_SIGNIFICANT
                 else "moderate" if score >= PSI_MODERATE else "stable")
        out.append({"feature": col, "drift_type": "data", "score": None if np.isnan(score) else round(score, 4),
                    "ks_statistic": None if np.isnan(ks) else round(ks, 4), "threshold": PSI_SIGNIFICANT,
                    "level": level, "reference_rows": int(len(r)), "current_rows": int(len(c)),
                    "recent_mean": float(np.mean(c)) if len(c) else None,
                    "reference_mean": float(np.mean(r)) if len(r) else None})
    return out


def model_drift(ledger: pd.DataFrame, features: pd.DataFrame, expected_rmse: dict, recent_days: int = 7) -> list[dict]:
    """Live RMSE of logged forecasts over the last `recent_days` vs the model's expected RMSE.

    ledger: columns forecast_for (tz-aware), metric, value. features: actual values by timestamp.
    """
    from .models import circular_error

    out = []
    if ledger is None or ledger.empty:
        return [{"feature": m, "drift_type": "model", "score": None, "threshold": MODEL_DRIFT_RATIO,
                 "level": "insufficient data", "matched": 0} for m in TARGETS]
    end = features.index.max()
    recent = ledger[(ledger["forecast_for"] <= end)
                    & (ledger["forecast_for"] > end - pd.Timedelta(days=recent_days))]
    for m in TARGETS:
        g = recent[recent["metric"] == m].drop_duplicates("forecast_for", keep="last").set_index("forecast_for")
        actual = features[m].reindex(g.index) if m in features else pd.Series(dtype=float)
        ok = actual.notna() & g["value"].notna()
        n = int(ok.sum())
        exp = expected_rmse.get(m)
        if n < MIN_MATCHED_FORECASTS or not exp:
            out.append({"feature": m, "drift_type": "model", "score": None, "threshold": MODEL_DRIFT_RATIO,
                        "level": "insufficient data", "matched": n})
            continue
        err = (circular_error(g["value"][ok], actual[ok]) if m == "wind_dir_deg"
               else g["value"][ok].to_numpy() - actual[ok].to_numpy())
        live = float(np.sqrt(np.mean(np.square(err))))
        ratio = live / exp
        significant = ratio >= MODEL_DRIFT_RATIO and live - exp >= MIN_RMSE_INCREASE.get(m, 0.0)
        out.append({"feature": m, "drift_type": "model", "score": round(ratio, 4), "threshold": MODEL_DRIFT_RATIO,
                    "level": "significant" if significant else "stable", "matched": n,
                    "live_rmse": round(live, 4), "expected_rmse": round(float(exp), 4)})
    return out


def decide(data: list[dict], model: list[dict]) -> tuple[bool, str]:
    """Retrain if any metric's model drift is significant, or data drift is significant on
    at least DATA_DRIFT_MIN_FEATURES features."""
    md = [d["feature"] for d in model if d["level"] == "significant"]
    dd = [d["feature"] for d in data if d["level"] == "significant"]
    if md:
        return True, f"model drift on {', '.join(md)}"
    if len(dd) >= DATA_DRIFT_MIN_FEATURES:
        return True, f"data drift on {len(dd)} features ({', '.join(dd)})"
    return False, (f"data drift on {', '.join(dd)} (below the {DATA_DRIFT_MIN_FEATURES}-feature trigger)"
                   if dd else "no significant drift")
