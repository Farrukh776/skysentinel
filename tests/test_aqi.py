from skysentinel.aqi import us_aqi


def test_pm25_breakpoints():
    assert us_aqi(pm2_5=0) == 0
    assert us_aqi(pm2_5=9.0) == 50
    assert us_aqi(pm2_5=35.4) == 100
    assert us_aqi(pm2_5=55.4) == 150


def test_max_of_subindices():
    # PM10 of 200 -> ~123, PM2.5 of 5 -> ~28; result is the max
    assert us_aqi(pm2_5=5, pm10=200) == us_aqi(pm10=200)
    assert 120 <= us_aqi(pm10=200) <= 125


def test_missing_returns_none():
    assert us_aqi() is None
    assert us_aqi(pm2_5=float("nan")) is None
