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
    ]
    frames = [d[~d.index.duplicated(keep="last")] for d in frames if d is not None and len(d)]
    grid = hourly_index(start, now)
    raw = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=grid)
    raw = raw.reindex(grid)
    return normalise_raw(raw), status
