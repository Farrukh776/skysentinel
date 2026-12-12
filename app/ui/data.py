"""Data access for the dashboard: Hopsworks (live) with a local-snapshot fallback, cached.

Secrets: Streamlit Cloud provides them via st.secrets; they are copied into the environment
BEFORE skysentinel.config is imported (its settings read os.environ at import time).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "app" / "assets"
KEYS = ["HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "CITY_NAME", "CITY_LAT", "CITY_LON", "CITY_TZ"]


def bootstrap():
    try:
        for k in KEYS:
            if k in st.secrets and not os.getenv(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:  # no secrets.toml locally: .env is loaded by skysentinel.config
        pass
    src = str(ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


bootstrap()
from skysentinel.config import TARGETS, settings  # noqa: E402

TZ = settings.tz
META = {  # label, unit, decimals
    "aqi": ("Air quality", "AQI", 0),
    "temperature_c": ("Temperature", "°C", 1),
    "humidity_pct": ("Humidity", "%", 0),
    "precip_mm": ("Precipitation", "mm/h", 1),
    "rain_prob": ("Rain chance", "%", 0),
    "uv_index": ("UV index", "", 1),
    "wind_speed_ms": ("Wind speed", "m/s", 1),
    "wind_dir_deg": ("Wind direction", "°", 0),
}


def fmt(metric, v, unit=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    _, u, d = META[metric]
    s = f"{v:,.{d}f}"
    return f"{s} {u}".strip() if unit and u not in ("", "°") else (s + ("°" if u == "°" and unit else ""))


def local(ts):
    return pd.Timestamp(ts).tz_convert(TZ)


# ----------------------------------------------------------------------------- sources
@st.cache_resource(show_spinner=False)
def _feature_store():
    from skysentinel import feature_store as store

    return store.login()


def _source():
    """('live', fs) or ('snapshot', None) when Hopsworks is unreachable or not configured."""
    if not os.getenv("HOPSWORKS_API_KEY"):
        return "snapshot", None
    try:
        return "live", _feature_store()
    except Exception as e:  # noqa: BLE001
        st.session_state["source_error"] = str(e)[:200]
        return "snapshot", None


@st.cache_data(ttl=900, show_spinner=False)
def features() -> tuple[pd.DataFrame, str]:
    mode, fs = _source()
    if fs is not None:
        try:
            from skysentinel import feature_store as store

            return store.read_features(fs), mode
        except Exception as e:  # noqa: BLE001
            st.session_state["source_error"] = str(e)[:200]
    p = ROOT / "data" / "cache" / "store_features.parquet"
    return (pd.read_parquet(p) if p.exists() else pd.DataFrame()), "snapshot"


@st.cache_data(ttl=600, show_spinner=False)
def logs(table: str, days: float = 8) -> pd.DataFrame:
    from skysentinel.logstore import HopsworksSink, LocalSink, to_frame

    since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    mode, fs = _source()
    if fs is not None:
        try:
            return HopsworksSink(fs).read(table, since=since)
        except Exception as e:  # noqa: BLE001
            st.session_state["source_error"] = str(e)[:200]
    try:
        return LocalSink().read(table, since=since)
    except Exception:  # noqa: BLE001
        return to_frame(table, [])


def asset_json(rel: str) -> dict:
    p = ASSETS / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def asset_csv(rel: str) -> pd.DataFrame:
    p = ASSETS / rel
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


# ----------------------------------------------------------------------------- derived views
def latest_forecast(ledger: pd.DataFrame) -> pd.DataFrame:
    """The newest live forecast run: one row per metric (falls back to hindcasts if no live run)."""
    if ledger.empty:
        return ledger
    live = ledger[ledger["source"] == "live"]
    led = live if len(live) else ledger
    newest = led["origin"].max()
    return led[led["origin"] == newest].drop_duplicates("metric", keep="last").set_index("metric")


def forecast_path(ledger: pd.DataFrame, metric: str, now: pd.Timestamp) -> pd.DataFrame:
    """Every hour still ahead that some run has forecast: the newest forecast per valid hour."""
    d = ledger[(ledger["metric"] == metric) & (ledger["forecast_for"] > now - pd.Timedelta(hours=1))]
    d = d.sort_values("origin").drop_duplicates("forecast_for", keep="last")
    return d.sort_values("forecast_for")


def track_record(ledger: pd.DataFrame, feats: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Forecasts whose hour has passed, joined with what was observed. Live beats hindcast."""
    d = ledger[ledger["metric"] == metric].copy()
    if d.empty or metric not in feats:
        return pd.DataFrame(columns=["forecast_for", "forecast", "observed", "source"])
    d["rank"] = (d["source"] == "live").astype(int)
    d = d.sort_values(["rank", "origin"]).drop_duplicates("forecast_for", keep="last")
    obs = feats[metric].rename("observed")
    d = d.join(obs, on="forecast_for", how="inner").dropna(subset=["observed"])
    return d.rename(columns={"value": "forecast"})[["forecast_for", "forecast", "observed", "source"]].sort_values("forecast_for")


def seasonal_normal(feats: pd.DataFrame, metric: str, when: pd.Timestamp, window_days: int = 15) -> dict:
    """Quantiles of `metric` at the same local hour, within +-window days of the same day of year,
    over the whole history: 'what is normal for this hour at this time of year in Karachi'."""
    s = feats[metric].dropna()
    if s.empty:
        return {}
    loc = s.index.tz_convert(TZ)
    w = local(when)
    doy_gap = np.abs(((loc.dayofyear - w.dayofyear) + 182) % 365 - 182)
    sel = s[(loc.hour == w.hour) & (doy_gap <= window_days)]
    if len(sel) < 10:
        sel = s
    q = sel.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {"p05": q[0.05], "p25": q[0.25], "p50": q[0.5], "p75": q[0.75], "p95": q[0.95], "n": int(len(sel))}


def aqi_category(v):
    """US EPA category -> (label, status)."""
    if v is None or np.isnan(v):
        return "No data", None
    for hi, label, status in [(50, "Good", "good"), (100, "Moderate", "warning"),
                              (150, "Unhealthy for sensitive groups", "serious"), (200, "Unhealthy", "critical"),
                              (300, "Very unhealthy", "critical"), (10_000, "Hazardous", "critical")]:
        if v <= hi:
            return label, status
    return "Hazardous", "critical"


def compass(deg) -> str:
    pts = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return pts[int((deg % 360) / 22.5 + 0.5) % 16]
