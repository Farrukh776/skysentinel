import pandas as pd

from skysentinel import fetchers as f


def test_nwp_is_aligned_to_origin(monkeypatch):
    """A forecast valid at T must land on origin T-24 h (when it was already published)."""
    times = ["2026-01-02T00:00", "2026-01-02T01:00"]
    payload = {"hourly": {"time": list(times)} | {f"{v}_previous_day1": [1.0, 2.0] for v in f.NWP_VARS}}
    monkeypatch.setattr(f, "_get", lambda url, params: {"hourly": dict(payload["hourly"])})
    df = f.fetch_openmeteo_nwp(past_days=1, forecast_days=1)
    assert df.index[0] == pd.Timestamp("2026-01-01T00:00", tz="UTC")
    assert df.loc["2026-01-01 01:00", "nwp24_temperature_c"].item() == 2.0
    assert set(df.columns) == {f"nwp24_{m}" for m in f.NWP_VARS.values()}
