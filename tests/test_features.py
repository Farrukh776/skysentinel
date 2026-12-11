import numpy as np
import pandas as pd
import pytest

from skysentinel import features as F
from skysentinel.feature_store import to_store_frame


def _raw(hours=72, **cols):
    idx = F.hourly_index("2026-01-01 00:00", pd.Timestamp("2026-01-01") + pd.Timedelta(hours=hours - 1))
    df = pd.DataFrame(index=idx)
    for k, v in cols.items():
        df[k] = v if np.ndim(v) else float(v)
    return df


def test_priority_and_offset_corrected_fallback():
    n = 48
    owa = pd.Series(50.0, index=range(n))
    owa[40:] = np.nan  # primary missing at the end
    raw = _raw(n, owa_aqi=owa.values, omaq_aqi=80.0)  # secondary reads 30 higher
    out = F.fuse(raw)
    assert (out["aqi"].iloc[:40] == 50).all()             # primary used when present
    assert (out["aqi"].iloc[40:] == 50).all()             # fallback shifted by -30 median offset
    assert (out["n_fallback"].iloc[40:] >= 1).all()
    assert (out["omaq_aqi"] == 80).all()                  # secondary kept as its own feature


def test_offset_is_local_not_global():
    n = 60 * 24
    owa = np.where(np.arange(n) < 30 * 24, 200.0, 50.0)  # season 1: +100 vs secondary, season 2: -50
    omaq = np.where(np.arange(n) < 30 * 24, 100.0, 100.0)
    owa[10 * 24:10 * 24 + 24] = np.nan     # gap in season 1
    owa[50 * 24:50 * 24 + 24] = np.nan     # gap in season 2
    out = F.fuse(_raw(n, owa_aqi=owa, omaq_aqi=omaq))
    assert (out["aqi"].iloc[10 * 24:11 * 24] == 200).all()
    assert (out["aqi"].iloc[50 * 24:51 * 24] == 50).all()


def test_no_offset_with_too_little_overlap():
    v = np.full(10, np.nan)
    v[0] = 50
    out = F.fuse(_raw(10, owa_aqi=v, omaq_aqi=80.0))
    assert out["aqi"].iloc[5] == 80


def test_missing_sources_keep_schema():
    out = F.build_features(_raw(72, om_temperature_c=20.0))
    assert list(out.columns) == F.feature_columns()
    assert out["aqi"].isna().all()


def test_gaps_carried_forward_at_most_3h():
    t = np.arange(72, dtype=float)
    t[10:12] = np.nan   # 2h gap -> last value carried forward
    t[30:36] = np.nan   # 6h gap -> first 3h carried, the rest stays NaN
    out = F.impute(F.fuse(_raw(72, om_temperature_c=t)))
    s = out["temperature_c"]
    assert s.iloc[10] == 9 and s.iloc[11] == 9
    assert (s.iloc[30:33] == 29).all() and s.iloc[33:36].isna().all()
    assert out["n_imputed"].iloc[10] >= 1


def test_features_never_use_future_data():
    """Rebuilding with the future cut off must give identical rows up to the cut."""
    n = 24 * 20
    rng = np.random.default_rng(1)
    owa = 60 + rng.normal(0, 10, n)
    owa[200:230] = np.nan                    # fallback + offset path
    temp = 25 + rng.normal(0, 2, n)
    temp[100:102] = np.nan                   # imputation path
    raw = _raw(n, owa_aqi=owa, omaq_aqi=90 + rng.normal(0, 5, n), om_temperature_c=temp,
               om_wind_speed_ms=3.0, om_wind_dir_deg=250.0)
    full = F.build_features(raw)
    for cut in (101, 215, 300):
        part = F.build_features(raw.iloc[: cut + 1])
        pd.testing.assert_frame_equal(part, full.iloc[: cut + 1], check_freq=False)


def test_step_vars_forward_filled_not_interpolated():
    p = np.zeros(24)
    p[5] = 4.0
    p[6] = np.nan
    p[7] = 0.0
    out = F.impute(F.fuse(_raw(24, om_precip_mm=p)))
    assert out["precip_mm"].iloc[6] == 4.0


def test_clipping():
    out = F.impute(F.fuse(_raw(24, om_humidity_pct=120.0, om_uv_index=-1.0)))
    assert out["humidity_pct"].max() == 100 and out["uv_index"].min() == 0


def test_time_features_use_local_time():
    out = F.add_time_features(F.fuse(_raw(24)))
    first = out.iloc[0]  # 00:00 UTC = 05:00 in Karachi (UTC+5)
    assert first["hour"] == 5
    assert first["hour_sin"] == pytest.approx(np.sin(2 * np.pi * 5 / 24))


def test_lag_and_rolls():
    out = F.build_features(_raw(72, om_temperature_c=np.arange(72, dtype=float)))
    assert out["temperature_c_lag24"].iloc[30] == 6
    assert out["temperature_c_diff1"].iloc[30] == 1
    assert out["temperature_c_roll6"].iloc[30] == pytest.approx(np.mean(range(25, 31)))
    assert np.isnan(out["temperature_c_lag24"].iloc[23])


def test_wind_components():
    out = F.build_features(_raw(24, om_wind_speed_ms=2.0, om_wind_dir_deg=90.0))  # wind from east
    assert out["wind_u"].iloc[0] == pytest.approx(-2.0)
    assert out["wind_v"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_targets_shift_24h_and_newest_rows_empty():
    feats = F.build_features(_raw(72, om_temperature_c=np.arange(72, dtype=float)))
    t = F.add_targets(feats)
    assert t["target_temperature_c"].iloc[10] == 34
    assert t["target_temperature_c"].tail(24).isna().all()
    assert t["target_temperature_c"].iloc[-25] == 71


def test_targets_reject_gappy_index():
    feats = F.build_features(_raw(48, om_temperature_c=1.0))
    with pytest.raises(ValueError):
        F.add_targets(feats.drop(feats.index[5]))


def test_store_frame_roundtrip_with_hopsworks_timezone():
    from skysentinel.feature_store import from_store_frame

    feats = F.build_features(_raw(48, om_temperature_c=20.0))
    stored = to_store_frame(feats, F.feature_columns())
    # Hopsworks hands timestamps back as microsecond 'Etc/UTC'
    stored["timestamp"] = stored["timestamp"].dt.tz_convert("Etc/UTC").astype("datetime64[us, Etc/UTC]")
    back = from_store_frame(stored.sample(frac=1, random_state=0))
    assert back.index.equals(feats.index)
    F.add_targets(back)  # must not raise


def test_store_frame_schema():
    feats = F.build_features(_raw(48, om_temperature_c=20.0))
    df = to_store_frame(feats, F.feature_columns())
    assert df.columns[:2].tolist() == ["ts_unix", "timestamp"]
    assert df["ts_unix"].iloc[0] == int(pd.Timestamp("2026-01-01", tz="UTC").timestamp())
    assert df["hour"].dtype == "int64" and df["aqi"].dtype == "float64"
