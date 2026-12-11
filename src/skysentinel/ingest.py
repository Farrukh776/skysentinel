"""Collect a window of raw observations from every source, tolerating source failures."""
import logging
import math
from datetime import timedelta

import pandas as pd
import requests

from . import fetchers as f
from .features import hourly_index, normalise_raw

log = logging.getLogger(__name__)


def _safe(name, fn, status):
    try:
        df = fn()
        status[name] = f"ok ({len(df)} rows)"
        return df
    except (f.FetchError, requests.RequestException, KeyError, ValueError, TypeError) as e:
        status[name] = f"error: {e}"[:300]
        log.warning("source %s failed: %s", name, e)
        return None


def collect_live(hours: int = 72, now: pd.Timestamp | None = None):
    """Raw frame for the last `hours` hours up to the current UTC hour (future hours dropped).

    Returns (raw_df, status) where status maps source name -> 'ok (...)' or 'error: ...'.
    """
    now = (now or f.now_utc_hour()).floor("h")
    start = now - timedelta(hours=hours - 1)
    past_days = math.ceil(hours / 24) + 1
    status: dict[str, str] = {}

    def ow_air():
        hist = f.fetch_openweather_air_history(start.to_pydatetime(), now.to_pydatetime())
        cur = f.fetch_openweather_air()  # history lags 1-2h; the live endpoint fills the newest hour
        return pd.concat([hist, cur])

    frames = [
        _safe("openmeteo_weather", lambda: f.fetch_openmeteo_weather(past_days=past_days), status),
        _safe("openmeteo_air", lambda: f.fetch_openmeteo_air(past_days=past_days), status),
        _safe("openweather_air", ow_air, status),
        _safe("openweather_current", f.fetch_openweather_current, status),
        _safe("aqicn", f.fetch_aqicn, status),
        _safe("openmeteo_nwp", lambda: f.fetch_openmeteo_nwp(past_days=past_days, forecast_days=2), status),
    ]
    frames = [d[~d.index.duplicated(keep="last")] for d in frames if d is not None and len(d)]
    grid = hourly_index(start, now)
    raw = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=grid)
    raw = raw.reindex(grid)
    return normalise_raw(raw), status


def collect_history(start: pd.Timestamp, end: pd.Timestamp, chunk_days: int = 90):
    """Raw frame for [start, end] (UTC hours) from the sources that have history.

    OpenWeather Current and AQICN have no free history: their columns stay NaN, which is
    fine because they are fallback-only or raw-only (D7). Sources are fetched in chunks
    (large Open-Meteo requests take ~80 s per year); a failed chunk is reported, not fatal.
    """
    start, end = pd.Timestamp(start).floor("h"), pd.Timestamp(end).floor("h")
    status: dict[str, str] = {}
    parts = {"openmeteo_weather": [], "openmeteo_air": [], "openweather_air": [], "openmeteo_nwp": []}
    c0 = start
    while c0 <= end:
        c1 = min(c0 + timedelta(days=chunk_days) - timedelta(hours=1), end)
        d0, d1 = c0.date(), c1.date()
        tag = f"{d0}..{d1}"
        for name, fn in [
            ("openmeteo_weather", lambda: f.fetch_openmeteo_weather(start=d0, end=d1)),
            ("openmeteo_air", lambda: f.fetch_openmeteo_air(start=d0, end=d1)),
            ("openweather_air", lambda: f.fetch_openweather_air_history(c0.to_pydatetime(), c1.to_pydatetime())),
            # valid times one day past the chunk, so its last origins get their t+24 forecast
            ("openmeteo_nwp", lambda: f.fetch_openmeteo_nwp(start=d0, end=d1 + timedelta(days=1))),
        ]:
            df = _safe(f"{name} {tag}", fn, status)
            if df is not None and len(df):
                parts[name].append(df)
        log.info("fetched chunk %s", tag)
        c0 = c1 + timedelta(hours=1)
    frames = []
    for name, lst in parts.items():
        if lst:
            d = pd.concat(lst)
            frames.append(d[~d.index.duplicated(keep="last")])
    grid = hourly_index(start, end)
    raw = pd.concat(frames, axis=1).reindex(grid) if frames else pd.DataFrame(index=grid)
    return normalise_raw(raw), status
