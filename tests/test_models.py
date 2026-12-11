import importlib.util

import numpy as np
import pandas as pd
import pytest

from skysentinel import features as F
from skysentinel import models as M
from skysentinel import training as T

HAS_TORCH = importlib.util.find_spec("torch") is not None


def _feats(days=40, seed=0):
    n = 24 * days
    idx = F.hourly_index("2026-01-01", pd.Timestamp("2026-01-01") + pd.Timedelta(hours=n - 1))
    rng = np.random.default_rng(seed)
    h = np.arange(n)
    day = np.sin(2 * np.pi * h / 24)
    raw = pd.DataFrame({
        "owa_aqi": 90 + 30 * day + rng.normal(0, 8, n), "omaq_aqi": 95 + rng.normal(0, 5, n),
        "owa_pm2_5": 25 + 8 * day + rng.normal(0, 2, n), "owa_pm10": 60 + rng.normal(0, 5, n),
        "om_temperature_c": 25 + 5 * day + rng.normal(0, 0.5, n), "om_humidity_pct": 60 - 15 * day + rng.normal(0, 3, n),
        "om_precip_mm": np.where(rng.random(n) < 0.05, rng.exponential(1, n), 0.0),
        "om_rain_prob": np.where(rng.random(n) < 0.1, 30.0, 0.0), "om_uv_index": np.clip(6 * day, 0, None),
        "om_wind_speed_ms": 3 + day + rng.normal(0, 0.3, n), "om_wind_dir_deg": (250 + 20 * day + rng.normal(0, 10, n)) % 360,
        "om_pressure_hpa": 1010 + rng.normal(0, 1, n), "om_cloud_pct": 30 + rng.normal(0, 5, n),
    }, index=idx)
    return F.build_features(raw)


@pytest.fixture(scope="module")
def df():
    return M.make_dataset(_feats())


def test_time_split_has_no_leakage(df):
    train, val, val_start = M.time_split(df, val_days=10)
    assert train.index.max() + pd.Timedelta(hours=24) < val.index.min()  # train targets end before val
    assert val.index.min() == val_start and val["target_aqi"].notna().all()


def test_circular_metrics():
    assert M.circular_error([350], [10])[0] == -20
    m = M.evaluate("wind_vec", np.array([[1.0, 0.0]]), np.array([[0.0, -1.0]]))  # from W vs from N
    assert m["mae"] == pytest.approx(90)


def test_wind_dir_from_uv_matches_feature_convention(df):
    d = M.wind_dir_from_uv(df["wind_u"], df["wind_v"])
    ok = df["wind_speed_ms"] > 0.1
    assert np.allclose(M.circular_error(d[ok], df.loc[ok, "wind_dir_deg"]), 0, atol=1e-6)


def test_persistence_is_value_at_origin(df):
    idx = df.index[100:110]
    p = M.Persistence("aqi").fit(df).predict(df, idx)
    assert np.allclose(p, df.loc[idx, "aqi"])


@pytest.mark.parametrize("kind", ["ridge", "rf"])
def test_sklearn_fits_and_predicts(df, kind):
    train, val, _ = M.time_split(df, val_days=10)
    for t in ["aqi", "wind_vec"]:
        c = M.Sklearn(t, kind).fit(train)
        p = c.predict(df, val.index)
        assert p.shape[0] == len(val) and np.isfinite(p).all()
        if t == "aqi":
            assert (p >= 0).all() and (p <= 500).all()


def test_sarimax_vectorised_forecast_matches_statsmodels(df):
    train, val, _ = M.time_split(df, val_days=10)
    c = M.Sarimax("temperature_c", fit_days=20).fit(train)
    origin = val.index[30]
    vec = c.predict(df, pd.DatetimeIndex([origin]))[0]
    span = df.loc[origin - pd.Timedelta(hours=c.BURN_IN_H): origin, "temperature_c"]
    res = c._model(span).filter(c.params["temperature_c"])
    fut = pd.date_range(origin + pd.Timedelta(hours=1), periods=24, freq="h", tz="UTC")
    ref = res.get_forecast(24, exog=c._exog(fut)).predicted_mean[-1]
    assert vec == pytest.approx(ref, rel=1e-6)


def test_sarimax_predicts_beyond_the_data(df):
    c = M.Sarimax("aqi", fit_days=20).fit(df)
    p = c.predict(df, pd.DatetimeIndex([df.index.max()]))
    assert np.isfinite(p).all()


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_lstm_multi_output(df):
    train, val, _ = M.time_split(df, val_days=10)
    net = M.LSTMNet(hidden=8, epochs=2).fit(train)
    for t in ["aqi", "wind_vec", "rain_prob"]:
        p = M.LSTMComponent(t, net).predict(df, val.index)
        assert p.shape[0] == len(val) and np.isfinite(p).all()


def test_forecaster_roundtrip_and_champion_logic(df, tmp_path):
    fc, results, fitted, val = T.train_and_select(df, val_days=10, use_lstm=False, use_sarimax=False)
    assert set(fc.components) == set(M.MODEL_TARGETS)
    for r in results.values():  # the persistence baseline is always scored
        assert "persistence" in r["scores"]
    fc.save(tmp_path / "m")
    back = T.Forecaster.load(tmp_path / "m")
    out = back.predict_latest(df)
    assert set(out["values"]) == set(M.TARGETS)
    assert out["forecast_for"] - out["origin"] == pd.Timedelta(hours=24)
    # champion = persistence everywhere; the challenger must replace it only where it is better
    champ = T.Forecaster({t: M.Persistence(t).fit(df.loc[: val.index.min() - pd.Timedelta(hours=25)])
                          for t in M.MODEL_TARGETS}, {t: {"rmse": 0} for t in M.MODEL_TARGETS}, {})
    merged, decisions, changed = T.champion_challenger(fc, champ, df, val)
    for t, d in decisions.items():
        assert d.startswith(("kept", "replaced"))
        if fc.components[t].kind == "persistence":
            assert d.startswith("kept")
