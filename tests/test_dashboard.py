import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from ui import data as D  # noqa: E402


def _ledger(rows):
    return pd.DataFrame(rows, columns=["ledger_id", "run_id", "origin", "forecast_for", "metric", "value", "model",
                                       "model_version", "source", "created_at"])


def _row(origin, metric, value, source="live"):
    o = pd.Timestamp(origin, tz="UTC")
    return [f"{o}_{metric}", "r", o, o + pd.Timedelta(hours=24), metric, value, "rf", 7, source, o]


def test_latest_forecast_prefers_newest_live_run():
    led = _ledger([_row("2026-12-10 00:00", "aqi", 50), _row("2026-12-11 00:00", "aqi", 60),
                   _row("2026-12-12 00:00", "aqi", 99, source="hindcast")])
    fc = D.latest_forecast(led)
    assert fc.loc["aqi", "value"] == 60


def test_track_record_joins_observed_and_live_beats_hindcast():
    idx = pd.date_range("2026-12-10", periods=72, freq="h", tz="UTC", name="timestamp")
    feats = pd.DataFrame({"aqi": np.arange(72.0)}, index=idx)
    led = _ledger([_row("2026-12-10 00:00", "aqi", 5.0, "hindcast"), _row("2026-12-10 00:00", "aqi", 7.0, "live"),
                   _row("2026-12-12 12:00", "aqi", 1.0)])  # valid 13 Dec 12:00: not observed yet
    tr = D.track_record(led, feats, "aqi")
    assert len(tr) == 1 and tr["forecast"].iloc[0] == 7.0 and tr["observed"].iloc[0] == 24.0


def test_seasonal_normal_uses_same_local_hour_and_season():
    idx = pd.date_range("2024-12-01", "2025-12-31 23:00", freq="h", tz="UTC", name="timestamp")
    hour_local = idx.tz_convert(D.TZ).hour
    summer = idx.month.isin([5, 6, 7, 8])
    feats = pd.DataFrame({"temperature_c": np.where(summer, 35.0, 20.0) + (hour_local == 9) * 3.0}, index=idx)
    n = D.seasonal_normal(feats, "temperature_c", pd.Timestamp("2025-12-20 04:00", tz="UTC"))  # 09:00 Karachi
    assert n["p25"] == n["p75"] == 23.0  # winter, at 09:00 local only


def test_aqi_category_and_format():
    assert D.aqi_category(61) == ("Moderate", "warning")
    assert D.aqi_category(160)[1] == "critical"
    assert D.fmt("temperature_c", 19.66) == "19.7 °C" and D.fmt("aqi", np.nan) == "–"
    assert D.compass(43) == "NE" and D.compass(359) == "N"
