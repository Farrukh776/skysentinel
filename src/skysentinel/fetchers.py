"""Raw data fetchers. Each returns a pandas DataFrame indexed by hourly UTC timestamp.

Sources (all free):
- OpenWeather Current Weather  : temperature, humidity, wind, rain (live only)
- OpenWeather Air Pollution    : PM2.5, PM10, O3, NO2, SO2, CO (live + history since 2020)
- AQICN (WAQI) feed            : station US AQI + station readings (live only)
- Open-Meteo forecast/archive  : UV index, rain probability, weather (live + history, no key)
- Open-Meteo air quality       : modelled US AQI (live + history, no key)

Column prefixes (ow_, owa_, aqicn_, om_, omaq_) keep sources separate until fusion.
"""
import logging
import math
import time
from datetime import date, datetime, timezone

import pandas as pd
import requests

from .aqi import us_aqi
from .config import settings

log = logging.getLogger(__name__)
TIMEOUT = 30


class FetchError(RuntimeError):
    pass


def _get(url, params, retries=3, backoff=2.0):
    """GET with retries and exponential backoff. Raises FetchError after the last try."""
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=TIMEOUT)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code in (401, 403, 404):
                break  # retrying will not help
        except requests.RequestException as e:
            last = str(e)
        time.sleep(backoff * (2**attempt))
    raise FetchError(f"{url} failed: {last}")


def _hour(ts_unix):
    return pd.Timestamp(ts_unix, unit="s", tz="UTC").floor("h")


# --------------------------------------------------------------------------- OpenWeather
def fetch_openweather_current():
    if not settings.openweather_key:
        raise FetchError("OPENWEATHER_API_KEY is not set")
    j = _get("https://api.openweathermap.org/data/2.5/weather",
             {"lat": settings.lat, "lon": settings.lon, "appid": settings.openweather_key,
              "units": "metric"})
    row = {
        "ow_temperature_c": j["main"]["temp"],
        "ow_humidity_pct": j["main"]["humidity"],
        "ow_pressure_hpa": j["main"]["pressure"],
        "ow_wind_speed_ms": j["wind"]["speed"],
        "ow_wind_dir_deg": j["wind"].get("deg"),
        "ow_cloud_pct": j.get("clouds", {}).get("all"),
        "ow_precip_mm": j.get("rain", {}).get("1h", 0.0),
    }
    return pd.DataFrame([row], index=pd.DatetimeIndex([_hour(j["dt"])], name="timestamp"))


def _air_rows(items):
    rows, idx = [], []
    for it in items:
        c = it["components"]
        rows.append({
            "owa_pm2_5": c.get("pm2_5"), "owa_pm10": c.get("pm10"), "owa_o3": c.get("o3"),
            "owa_no2": c.get("no2"), "owa_so2": c.get("so2"), "owa_co": c.get("co"),
            "owa_aqi": us_aqi(c.get("pm2_5"), c.get("pm10"), c.get("o3")),
        })
        idx.append(_hour(it["dt"]))
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(idx, name="timestamp"))
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_openweather_air():
    if not settings.openweather_key:
        raise FetchError("OPENWEATHER_API_KEY is not set")
    j = _get("https://api.openweathermap.org/data/2.5/air_pollution",
             {"lat": settings.lat, "lon": settings.lon, "appid": settings.openweather_key})
    return _air_rows(j["list"])


def fetch_openweather_air_history(start: datetime, end: datetime):
    if not settings.openweather_key:
        raise FetchError("OPENWEATHER_API_KEY is not set")
    j = _get("https://api.openweathermap.org/data/2.5/air_pollution/history",
             {"lat": settings.lat, "lon": settings.lon, "appid": settings.openweather_key,
              "start": int(start.timestamp()), "end": int(end.timestamp())})
    return _air_rows(j["list"])


# --------------------------------------------------------------------------- AQICN
AQICN_MAX_KM = 50       # reject stations farther than this from the city centre
AQICN_MAX_AGE_H = 6     # reject readings older than this


def _km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


def _aqicn_candidates():
    """Stations inside a box around the city, nearest first, with a numeric AQI."""
    d = 0.4  # degrees (~45 km)
    j = _get("https://api.waqi.info/v2/map/bounds",
             {"latlng": f"{settings.lat - d},{settings.lon - d},{settings.lat + d},{settings.lon + d}",
              "networks": "all", "token": settings.aqicn_token})
    if j.get("status") != "ok":
        raise FetchError(f"AQICN bounds error: {j.get('data')}")
    out = []
    for st in j.get("data", []):
        try:
            float(st["aqi"])
        except (TypeError, ValueError):
            continue  # '-' means offline
        out.append((_km(settings.lat, settings.lon, st["lat"], st["lon"]), st["uid"]))
    return [uid for _, uid in sorted(out)]


def fetch_aqicn():
    """Nearest fresh AQICN station within AQICN_MAX_KM of the city.

    The plain geo feed (`feed/geo:lat;lon`) silently falls back to a far-away station
    (it returned Ahmedabad, India, ~750 km away, on 2026-12-11), so we pick the station ourselves.
    """
    if not settings.aqicn_token:
        raise FetchError("AQICN_TOKEN is not set")
    now = pd.Timestamp.now(tz="UTC")
    for uid in _aqicn_candidates():
        key = f"A{-uid}" if uid < 0 else f"@{uid}"
        j = _get(f"https://api.waqi.info/feed/{key}/", {"token": settings.aqicn_token})
        d = j.get("data")
        if j.get("status") != "ok" or not isinstance(d, dict):
            continue
        aqi = d.get("aqi")
        if not isinstance(aqi, (int, float)):
            continue
        geo = d.get("city", {}).get("geo") or [None, None]
        if geo[0] is None or _km(settings.lat, settings.lon, *geo) > AQICN_MAX_KM:
            continue
        ts = pd.Timestamp(d["time"]["iso"]).tz_convert("UTC")
        if now - ts > pd.Timedelta(hours=AQICN_MAX_AGE_H):
            continue
        iaqi = d.get("iaqi", {})
        row = {
            "aqicn_aqi": float(aqi),
            "aqicn_pm25_index": iaqi.get("pm25", {}).get("v"),
            "aqicn_pm10_index": iaqi.get("pm10", {}).get("v"),
            "aqicn_temperature_c": iaqi.get("t", {}).get("v"),
            "aqicn_humidity_pct": iaqi.get("h", {}).get("v"),
            "aqicn_station": d.get("city", {}).get("name", "").strip(),
        }
        return pd.DataFrame([row], index=pd.DatetimeIndex([ts.floor("h")], name="timestamp"))
    raise FetchError(f"no fresh AQICN station within {AQICN_MAX_KM} km of {settings.city}")


# --------------------------------------------------------------------------- Open-Meteo
OM_HOURLY = ["temperature_2m", "relative_humidity_2m", "precipitation", "precipitation_probability",
             "uv_index", "wind_speed_10m", "wind_direction_10m", "surface_pressure", "cloud_cover"]
OM_RENAME = {
    "temperature_2m": "om_temperature_c", "relative_humidity_2m": "om_humidity_pct",
    "precipitation": "om_precip_mm", "precipitation_probability": "om_rain_prob",
    "uv_index": "om_uv_index", "wind_speed_10m": "om_wind_speed_ms",
    "wind_direction_10m": "om_wind_dir_deg", "surface_pressure": "om_pressure_hpa",
    "cloud_cover": "om_cloud_pct",
}


def _om_frame(j, rename):
    h = j["hourly"]
    idx = pd.DatetimeIndex(pd.to_datetime(h.pop("time"), utc=True), name="timestamp")
    return pd.DataFrame(h, index=idx).rename(columns=rename)


def fetch_openmeteo_weather(start: date | None = None, end: date | None = None, past_days=2):
    """Hourly weather. With start/end it uses the historical-forecast archive (for backfill)."""
    params = {"latitude": settings.lat, "longitude": settings.lon, "hourly": ",".join(OM_HOURLY),
              "wind_speed_unit": "ms", "timezone": "UTC"}
    if start:
        url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
        params |= {"start_date": start.isoformat(), "end_date": end.isoformat()}
    else:
        url = "https://api.open-meteo.com/v1/forecast"
        params |= {"past_days": past_days, "forecast_days": 1}
    return _om_frame(_get(url, params), OM_RENAME)


def fetch_openmeteo_air(start: date | None = None, end: date | None = None, past_days=2):
    params = {"latitude": settings.lat, "longitude": settings.lon,
              "hourly": "us_aqi,pm2_5,pm10", "timezone": "UTC"}
    if start:
        params |= {"start_date": start.isoformat(), "end_date": end.isoformat()}
    else:
        params |= {"past_days": past_days, "forecast_days": 1}
    j = _get("https://air-quality-api.open-meteo.com/v1/air-quality", params)
    return _om_frame(j, {"us_aqi": "omaq_aqi", "pm2_5": "omaq_pm2_5", "pm10": "omaq_pm10"})


# --------------------------------------------------------------------------- Open-Meteo NWP (D14)
NWP_VARS = {
    "temperature_2m": "temperature_c", "relative_humidity_2m": "humidity_pct", "precipitation": "precip_mm",
    "wind_speed_10m": "wind_speed_ms", "wind_direction_10m": "wind_dir_deg", "surface_pressure": "pressure_hpa",
    "cloud_cover": "cloud_pct", "shortwave_radiation": "shortwave_wm2",
}
NWP_LEAD_H = 24


def fetch_openmeteo_nwp(start: date | None = None, end: date | None = None, past_days=3, forecast_days=2):
    """Day-ahead numerical weather forecasts, re-indexed to the ORIGIN hour they serve.

    The Previous Runs API's `<var>_previous_day1` at valid hour T comes from the model run issued
    one day earlier (lead 24-47 h), so it was published at or before T-24 h. We shift it back by
    24 h: column `nwp24_<metric>` at origin t = forecast for t+24 that was available at t.
    The same endpoint serves history (start/end) and live (past/forecast days), so training and
    serving use identical data.
    """
    params = {"latitude": settings.lat, "longitude": settings.lon, "wind_speed_unit": "ms", "timezone": "UTC",
              "hourly": ",".join(f"{v}_previous_day1" for v in NWP_VARS)}
    if start:
        params |= {"start_date": start.isoformat(), "end_date": end.isoformat()}
    else:
        params |= {"past_days": past_days, "forecast_days": forecast_days}
    j = _get("https://previous-runs-api.open-meteo.com/v1/forecast", params)
    df = _om_frame(j, {f"{v}_previous_day1": f"nwp24_{m}" for v, m in NWP_VARS.items()})
    df.index = df.index - pd.Timedelta(hours=NWP_LEAD_H)  # valid time -> origin time
    df.index.name = "timestamp"
    return df


def now_utc_hour():
    return pd.Timestamp(datetime.now(timezone.utc)).floor("h")
