"""Live smoke tests: run with `pytest -m live`. Tests for keyed APIs skip if the key is missing."""
from datetime import date, timedelta

import pytest

from skysentinel import fetchers as f
from skysentinel.config import settings

pytestmark = pytest.mark.live


def _check(df, cols):
    assert len(df) > 0
    assert df.index.tz is not None and str(df.index.tz) == "UTC"
    for c in cols:
        assert c in df.columns, c


def test_openmeteo_weather_live():
    df = f.fetch_openmeteo_weather(past_days=1)
    _check(df, ["om_temperature_c", "om_uv_index", "om_rain_prob", "om_wind_dir_deg"])
    assert df["om_temperature_c"].between(-10, 55).all()


def test_openmeteo_weather_history():
    end = date.today() - timedelta(days=3)
    df = f.fetch_openmeteo_weather(start=end - timedelta(days=6), end=end)
    _check(df, ["om_temperature_c", "om_uv_index"])
    assert len(df) == 7 * 24


def test_openmeteo_air():
    df = f.fetch_openmeteo_air(past_days=1)
    _check(df, ["omaq_aqi", "omaq_pm2_5"])


def test_openmeteo_nwp_live_covers_now():
    df = f.fetch_openmeteo_nwp(past_days=1, forecast_days=2)
    _check(df, ["nwp24_temperature_c", "nwp24_wind_dir_deg", "nwp24_shortwave_wm2"])
    now = f.now_utc_hour()
    assert df.loc[:now, "nwp24_temperature_c"].notna().iloc[-1]  # forecast for now+24 exists now


@pytest.mark.skipif(not settings.openweather_key, reason="no OpenWeather key")
def test_openweather_current_and_air():
    _check(f.fetch_openweather_current(), ["ow_temperature_c", "ow_wind_dir_deg"])
    _check(f.fetch_openweather_air(), ["owa_pm2_5", "owa_aqi"])


@pytest.mark.skipif(not settings.aqicn_token, reason="no AQICN token")
def test_aqicn():
    df = f.fetch_aqicn()
    _check(df, ["aqicn_aqi", "aqicn_station"])
    # the station must be near the city, not the far fallback the geo feed returns
    assert "karachi" in df["aqicn_station"].iloc[0].lower()
