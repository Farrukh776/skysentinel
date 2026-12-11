"""Hopsworks Feature Store helpers.

Two feature groups, both keyed by `ts_unix` (hour start, UTC seconds) with event time `timestamp`:
- raw_observations     : every source column as fetched (audit trail, AQICN comparison)
- weather_aqi_features : fused, imputed and engineered features (model input + target base)

Inserts are upserts on the primary key, so re-writing recent hours (late data) is safe.
"""
import logging

import pandas as pd

from .config import settings
from .features import RAW_COLUMNS, RAW_STRING_COLUMNS, feature_columns

log = logging.getLogger(__name__)

# v2 (2026-12-11): adds day-ahead NWP columns (D14). v1 groups are left untouched.
RAW_FG = ("raw_observations", 2)
FEATURE_FG = ("weather_aqi_features", 2)
INT_COLUMNS = {"n_fallback", "n_imputed", "hour", "day_of_week", "month", "day_of_year", "is_weekend"}


def login():
    import hopsworks  # heavy import, only when needed

    if not settings.hopsworks_key or not settings.hopsworks_project:
        raise RuntimeError("HOPSWORKS_API_KEY / HOPSWORKS_PROJECT not set")
    project = hopsworks.login(api_key_value=settings.hopsworks_key, project=settings.hopsworks_project)
    return project.get_feature_store()


def to_store_frame(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Index -> `timestamp` column, add `ts_unix` key, enforce a fixed schema and dtypes."""
    out = df.reindex(columns=columns).copy()
    for c in columns:
        if c in RAW_STRING_COLUMNS:
            out[c] = out[c].astype("string").fillna("").astype(str)
        elif c in INT_COLUMNS:
            out[c] = out[c].fillna(0).astype("int64")
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    out = out.reset_index()
    out.insert(0, "ts_unix", ((out["timestamp"] - pd.Timestamp("1970-01-01", tz="UTC"))
                              // pd.Timedelta("1s")).astype("int64"))
    return out


def from_store_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Inverse of to_store_frame: sorted `timestamp` index in tz 'UTC' (ns), no `ts_unix`.

    Hopsworks returns `timestamp` as datetime64[us, Etc/UTC]; we normalise it so frames read
    back compare equal to freshly built ones.
    """
    out = df.drop(columns=["ts_unix"], errors="ignore").copy()
    ts = pd.to_datetime(out.pop("timestamp"), utc=True).dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    out.index = pd.DatetimeIndex(ts, name="timestamp")
    return out.sort_index()


def read_with_retry(fg, attempts: int = 3, pause_s: float = 20.0) -> pd.DataFrame:
    """fg.read() with retries on the fast Arrow Flight reader, then a Hive fallback.

    Seen on the free tier: Flight timeouts and transient 'Permission denied' on HUDI metadata
    while a materialisation job commits. Hive is slower but reads the same data.
    """
    import time

    last = None
    for i in range(attempts):
        try:
            return fg.read()
        except Exception as e:
            last = e
            log.warning("read %s attempt %d failed: %s", fg.name, i + 1, str(e)[:160])
            time.sleep(pause_s)
    try:
        log.warning("falling back to Hive for %s", fg.name)
        return fg.read(read_options={"use_hive": True})
    except Exception:
        raise last


def read_features(fs) -> pd.DataFrame:
    return from_store_frame(read_with_retry(feature_group(fs)))


def read_raw(fs) -> pd.DataFrame:
    return from_store_frame(read_with_retry(raw_group(fs)))


def _group(fs, name_version, description):
    name, version = name_version
    return fs.get_or_create_feature_group(
        name=name, version=version, primary_key=["ts_unix"], event_time="timestamp",
        description=description, online_enabled=False,
        # HUDI: rows go via Kafka and a server-side job writes them, which works from any OS.
        # DELTA (the 5.x default) writes straight to HDFS and needs hops-deltalake (Linux/macOS only).
        time_travel_format="HUDI",
        statistics_config={"enabled": False},  # drift is computed by our own Drift Agent
    )


def raw_group(fs):
    return _group(fs, RAW_FG, "Hourly raw observations from OpenWeather, AQICN and Open-Meteo (Karachi)")


def feature_group(fs):
    return _group(fs, FEATURE_FG, "Hourly fused, imputed and engineered weather/AQI features (Karachi)")


def write(fs, raw: pd.DataFrame, feats: pd.DataFrame, wait: bool = False):
    """Upsert raw and feature rows. Returns the two frames that were written."""
    raw_df = to_store_frame(raw, RAW_COLUMNS)
    feat_df = to_store_frame(feats, feature_columns())
    opts = {"wait_for_job": wait}
    raw_group(fs).insert(raw_df, write_options=opts)
    feature_group(fs).insert(feat_df, write_options=opts)
    log.info("wrote %d raw rows and %d feature rows", len(raw_df), len(feat_df))
    return raw_df, feat_df
