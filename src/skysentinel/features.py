"""Fusion, imputation and feature engineering (pure pandas, no network).

raw (prefixed source columns) --fuse--> canonical columns --impute--> gap-filled
--add_time_features / add_derived_features--> model features.

The same code runs for the hourly pipeline and for the historical backfill, so live and
training features are built identically. See docs/DECISIONS.md D7 (fusion) and D8 (imputation).
"""
import numpy as np
import pandas as pd

from .config import TARGETS, settings

# Every raw column we keep, in a fixed order, so the Hopsworks schema never changes
# even when a source is down for a run.
RAW_COLUMNS = [
    "ow_temperature_c", "ow_humidity_pct", "ow_pressure_hpa", "ow_wind_speed_ms",
    "ow_wind_dir_deg", "ow_cloud_pct", "ow_precip_mm",
    "owa_pm2_5", "owa_pm10", "owa_o3", "owa_no2", "owa_so2", "owa_co", "owa_aqi",
    "aqicn_aqi", "aqicn_pm25_index", "aqicn_pm10_index", "aqicn_temperature_c",
    "aqicn_humidity_pct", "aqicn_station",
    "om_temperature_c", "om_humidity_pct", "om_precip_mm", "om_rain_prob", "om_uv_index",
    "om_wind_speed_ms", "om_wind_dir_deg", "om_pressure_hpa", "om_cloud_pct",
    "omaq_aqi", "omaq_pm2_5", "omaq_pm10",
    # day-ahead NWP forecasts aligned to origin: value forecast for t+24, available at t (D14)
    "nwp24_temperature_c", "nwp24_humidity_pct", "nwp24_precip_mm", "nwp24_wind_speed_ms",
    "nwp24_wind_dir_deg", "nwp24_pressure_hpa", "nwp24_cloud_pct", "nwp24_shortwave_wm2",
]
NWP_COLUMNS = [c for c in RAW_COLUMNS if c.startswith("nwp24_")]
RAW_STRING_COLUMNS = ["aqicn_station"]

# canonical column -> source columns in priority order (first = primary).
# Primaries are sources that exist both live AND in history, so training and serving match.
FUSION = {
    "aqi": ["owa_aqi", "omaq_aqi"],
    "pm2_5": ["owa_pm2_5", "omaq_pm2_5"],
    "pm10": ["owa_pm10", "omaq_pm10"],
    "o3": ["owa_o3"],
    "no2": ["owa_no2"],
    "so2": ["owa_so2"],
    "co": ["owa_co"],
    "temperature_c": ["om_temperature_c", "ow_temperature_c"],
    "humidity_pct": ["om_humidity_pct", "ow_humidity_pct"],
    "precip_mm": ["om_precip_mm", "ow_precip_mm"],
    "rain_prob": ["om_rain_prob"],
    "uv_index": ["om_uv_index"],
    "wind_speed_ms": ["om_wind_speed_ms", "ow_wind_speed_ms"],
    "wind_dir_deg": ["om_wind_dir_deg", "ow_wind_dir_deg"],
    "pressure_hpa": ["om_pressure_hpa", "ow_pressure_hpa"],
    "cloud_pct": ["om_cloud_pct", "ow_cloud_pct"],
}
# Secondary sources are kept as their own features too ("keep both" option of the brief).
SIDE_FEATURES = ["omaq_aqi"] + NWP_COLUMNS

# Fallback values get shifted by the median offset to the primary (additive bias),
# only for metrics where an additive bias makes sense.
OFFSET_CORRECTED = {"aqi", "pm2_5", "pm10", "temperature_c", "humidity_pct", "pressure_hpa"}
MIN_OVERLAP_FOR_OFFSET = 12
OFFSET_WINDOW_H = 7 * 24

# Imputation (D8)
MAX_GAP_H = 3
CLIP = {"aqi": (0, 500), "humidity_pct": (0, 100), "rain_prob": (0, 100), "cloud_pct": (0, 100),
        "uv_index": (0, None), "precip_mm": (0, None), "wind_speed_ms": (0, None),
        "pm2_5": (0, None), "pm10": (0, None)}

# Derived features
DERIVED_BASE = ["aqi", "pm2_5", "temperature_c", "humidity_pct", "precip_mm", "rain_prob",
                "uv_index", "wind_speed_ms", "pressure_hpa"]


def _utc(ts):
    ts = pd.Timestamp(ts)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


def hourly_index(start, end):
    return pd.date_range(_utc(start).floor("h"), _utc(end).floor("h"), freq="h", name="timestamp")


def normalise_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Fixed columns, full hourly UTC grid, numeric dtypes."""
    if raw.index.tz is None:
        raise ValueError("raw index must be tz-aware UTC")
    raw = raw.sort_index()
    raw = raw[~raw.index.duplicated(keep="last")]
    raw = raw.reindex(hourly_index(raw.index.min(), raw.index.max())).reindex(columns=RAW_COLUMNS)
    for c in RAW_COLUMNS:
        if c in RAW_STRING_COLUMNS:
            raw[c] = raw[c].astype("string").fillna("")
        else:
            raw[c] = pd.to_numeric(raw[c], errors="coerce").astype("float64")
    return raw


def fuse(raw: pd.DataFrame) -> pd.DataFrame:
    """One canonical value per metric per hour, by source priority (D7)."""
    raw = normalise_raw(raw)
    out = pd.DataFrame(index=raw.index)
    n_fallback = pd.Series(0, index=raw.index, dtype="int64")
    for name, cols in FUSION.items():
        s = raw[cols[0]].copy()
        for fb in cols[1:]:
            f = raw[fb]
            if name in OFFSET_CORRECTED:
                # median offset over the PAST 7 days only (the bias between sources is seasonal).
                # Causal, so a backfilled hour is built exactly as the live pipeline would have
                # built it: no future data. Fallbacks: all past overlap, then no offset.
                diff = s - f
                trailing = diff.rolling(OFFSET_WINDOW_H, min_periods=MIN_OVERLAP_FOR_OFFSET).median()
                expanding = diff.expanding(min_periods=MIN_OVERLAP_FOR_OFFSET).median()
                f = f + trailing.fillna(expanding).fillna(0.0)
            fill = s.isna() & f.notna()
            s[fill] = f[fill]
            n_fallback += fill.astype("int64")
        out[name] = s
    for c in SIDE_FEATURES:
        out[c] = raw[c]
    out["n_fallback"] = n_fallback
    return out


def impute(df: pd.DataFrame, max_gap=MAX_GAP_H) -> pd.DataFrame:
    """Carry the last value forward for at most `max_gap` hours (D8, revised 2026-12-11).

    Strictly causal: an hour is only filled from earlier hours, exactly as the live pipeline
    can. (Interpolation would use the next reading, i.e. future data, in the backfill.)
    Hours further into a longer outage stay NaN and are dropped at training time.
    """
    df = df.copy()
    cols = list(FUSION) + SIDE_FEATURES
    was_na = df[cols].isna()
    for c in cols:
        df[c] = df[c].ffill(limit=max_gap)
    for c, (lo, hi) in CLIP.items():
        df[c] = df[c].clip(lower=lo, upper=hi)
    df["n_imputed"] = (was_na & df[cols].notna()).sum(axis=1).astype("int64")
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar features in local time (the daily cycle follows local solar time)."""
    df = df.copy()
    local = df.index.tz_convert(settings.tz)
    df["hour"] = local.hour.astype("int64")
    df["day_of_week"] = local.dayofweek.astype("int64")
    df["month"] = local.month.astype("int64")
    df["day_of_year"] = local.dayofyear.astype("int64")
    df["is_weekend"] = (local.dayofweek >= 5).astype("int64")
    df["hour_sin"] = np.sin(2 * np.pi * local.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * local.hour / 24)
    df["doy_sin"] = np.sin(2 * np.pi * local.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * local.dayofyear / 365.25)
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rates of change, rolling means and the 24h lag (= baseline forecast)."""
    df = df.copy()
    rad = np.deg2rad(df["wind_dir_deg"])
    df["wind_u"] = -df["wind_speed_ms"] * np.sin(rad)  # meteorological convention
    df["wind_v"] = -df["wind_speed_ms"] * np.cos(rad)
    new = {}
    for c in DERIVED_BASE + ["wind_u", "wind_v"]:
        s = df[c]
        new[f"{c}_diff1"] = s.diff(1)
        new[f"{c}_diff3"] = s.diff(3)
        new[f"{c}_roll6"] = s.rolling(6, min_periods=4).mean()
        new[f"{c}_roll24"] = s.rolling(24, min_periods=18).mean()
        new[f"{c}_lag24"] = s.shift(24)
    new["wind_dir_deg_lag24"] = df["wind_dir_deg"].shift(24)
    # NWP: wind vector, and the change the forecast expects between now and t+24
    nrad = np.deg2rad(df["nwp24_wind_dir_deg"])
    new["nwp24_wind_u"] = -df["nwp24_wind_speed_ms"] * np.sin(nrad)
    new["nwp24_wind_v"] = -df["nwp24_wind_speed_ms"] * np.cos(nrad)
    for c in ("temperature_c", "humidity_pct", "wind_speed_ms", "pressure_hpa", "cloud_pct"):
        new[f"nwp24_{c}_change"] = df[f"nwp24_{c}"] - df[c]
    new["nwp24_precip_mm_sum24"] = df["nwp24_precip_mm"].rolling(24, min_periods=18).sum()
    new["aqi_roll24_max"] = df["aqi"].rolling(24, min_periods=18).max()
    new["precip_mm_sum24"] = df["precip_mm"].rolling(24, min_periods=18).sum()
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline. Rows need >= 48h of context before them for complete lags/rolls."""
    return add_derived_features(add_time_features(impute(fuse(raw))))


HORIZON_H = 24
# Bump whenever a feature's definition changes. Models trained on another feature version are
# not comparable, so champion/challenger replaces them outright (D15).
FEATURE_VERSION = "2.1-causal"


def add_targets(feats: pd.DataFrame, horizon: int = HORIZON_H) -> pd.DataFrame:
    """`target_<metric>` = value `horizon` hours later. Needs a gap-free hourly index.

    The newest `horizon` rows get NaN targets: they are inference-only rows.
    """
    expected = hourly_index(feats.index.min(), feats.index.max())
    if len(feats.index) != len(expected) or not feats.index.equals(expected):
        raise ValueError("add_targets needs a complete hourly index")
    out = feats.copy()
    for t in TARGETS:
        out[f"target_{t}"] = out[t].shift(-horizon)
    return out


def feature_columns() -> list[str]:
    """Stable, ordered list of feature columns (schema of the feature group)."""
    idx = hourly_index("2024-01-01", "2024-01-03")
    dummy = pd.DataFrame(1.0, index=idx, columns=[c for c in RAW_COLUMNS if c not in RAW_STRING_COLUMNS])
    return list(build_features(dummy).columns)
