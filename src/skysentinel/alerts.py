"""Fixed hazard rules for all six forecast metrics, with template texts for three audiences (D16).

Rules are deterministic (the LLM only words the messages). Thresholds follow public standards:
- AQI: US EPA categories
- Heat: NOAA heat index from temperature + humidity (humidity's hazard is felt through heat)
- Rain: WMO-style hourly intensity (Karachi floods at moderate-heavy rates), Open-Meteo rain probability
- UV: WHO UV index categories
- Wind: Beaufort scale; dust risk when wind is strong and the air is dry
"""
from __future__ import annotations

LEVELS = {"advisory": 1, "warning": 2, "danger": 3}
AUDIENCES = ("public", "sensitive", "workers")

# metric -> list of (threshold, level, label), highest first
AQI_RULES = [(301, "danger", "Hazardous air quality"), (201, "danger", "Very unhealthy air quality"),
             (151, "warning", "Unhealthy air quality"), (101, "advisory", "Air unhealthy for sensitive groups")]
HEAT_RULES = [(54, "danger", "Extreme heat danger"), (41, "danger", "Dangerous heat"),
              (32, "warning", "Extreme heat caution"), (27, "advisory", "Heat caution")]
RAIN_RULES = [(7.6, "warning", "Heavy rain, urban flooding possible"), (2.5, "advisory", "Moderate rain")]
UV_RULES = [(11, "danger", "Extreme UV"), (8, "warning", "Very high UV"), (6, "advisory", "High UV")]
WIND_RULES = [(17.2, "danger", "Gale-force wind"), (10.8, "warning", "Strong wind")]
RAIN_PROB_ADVISORY = 70
DUST_WIND, DUST_HUMIDITY = 8.0, 30.0


def heat_index_c(t_c: float, rh: float) -> float:
    """NOAA (Rothfusz) heat index in °C; below 27 °C it is just the temperature."""
    if t_c is None or rh is None:
        return None
    t = t_c * 9 / 5 + 32
    if t < 80:
        return t_c
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh - 6.83783e-3 * t * t
          - 5.481717e-2 * rh * rh + 1.22874e-3 * t * t * rh + 8.5282e-4 * t * rh * rh - 1.99e-6 * t * t * rh * rh)
    return (hi - 32) * 5 / 9


def _first(value, rules):
    if value is None:
        return None
    for thr, level, label in rules:
        if value >= thr:
            return thr, level, label
    return None


ADVICE = {
    "aqi": {"public": "Limit long or intense outdoor activity; close windows during peak hours.",
            "sensitive": "People with asthma, heart or lung disease, children and older adults should stay indoors "
                         "and keep medication at hand; wear an N95 mask if going out.",
            "workers": "Wear an N95/FFP2 mask, take more breaks indoors and move heavy work away from traffic."},
    "heat": {"public": "Drink water regularly, avoid the sun from 11:00 to 16:00 and check on neighbours.",
             "sensitive": "Older adults, young children and people with chronic illness should stay in cool rooms "
                          "and avoid exertion.",
             "workers": "Schedule heavy work for early morning, take shaded rest breaks every hour and drink water "
                        "every 15–20 minutes."},
    "rain": {"public": "Avoid underpasses and flooded roads; keep away from open drains and electric poles.",
             "sensitive": "Plan travel for medical needs in advance; keep emergency numbers ready.",
             "workers": "Stop work near drains, excavations and overhead lines; secure loose materials."},
    "uv": {"public": "Use sunscreen SPF 30+, sunglasses and a hat around midday.",
           "sensitive": "Children and people with fair skin should avoid direct midday sun.",
           "workers": "Cover arms and neck, use SPF 30+ every two hours and seek shade at midday."},
    "wind": {"public": "Secure loose objects on roofs and balconies; take care on the road.",
             "sensitive": "People with breathing problems should limit time outdoors in dusty wind.",
             "workers": "Stop work at height and crane operations; wear eye and dust protection."},
}


def evaluate_rules(fc: dict) -> list[dict]:
    """Forecast values (config.TARGETS keys) -> list of alerts, most severe first."""
    alerts = []

    def add(metric, group, value, thr, level, label, unit):
        alerts.append({"metric": metric, "hazard": group, "level": level, "severity": LEVELS[level],
                       "title": label, "value": round(float(value), 2), "threshold": thr, "unit": unit})

    if (r := _first(fc.get("aqi"), AQI_RULES)):
        add("aqi", "aqi", fc["aqi"], *r, "US AQI")
    hi = heat_index_c(fc.get("temperature_c"), fc.get("humidity_pct"))
    if (r := _first(hi, HEAT_RULES)):
        add("temperature_c", "heat", hi, *r, "°C heat index")
    if (r := _first(fc.get("precip_mm"), RAIN_RULES)):
        add("precip_mm", "rain", fc["precip_mm"], *r, "mm/h")
    elif fc.get("rain_prob") is not None and fc["rain_prob"] >= RAIN_PROB_ADVISORY:
        add("rain_prob", "rain", fc["rain_prob"], RAIN_PROB_ADVISORY, "advisory", "Rain likely", "% chance")
    if (r := _first(fc.get("uv_index"), UV_RULES)):
        add("uv_index", "uv", fc["uv_index"], *r, "UV index")
    if (r := _first(fc.get("wind_speed_ms"), WIND_RULES)):
        add("wind_speed_ms", "wind", fc["wind_speed_ms"], *r, "m/s")
    elif (fc.get("wind_speed_ms") or 0) >= DUST_WIND and (fc.get("humidity_pct") or 100) < DUST_HUMIDITY:
        add("wind_speed_ms", "wind", fc["wind_speed_ms"], DUST_WIND, "advisory", "Dusty, dry wind", "m/s")
    return sorted(alerts, key=lambda a: -a["severity"])


def template_messages(alert: dict, city: str, when: str) -> dict:
    """Plain, factual messages for each audience; used when the LLM is unavailable."""
    head = f"{alert['title']} expected in {city} around {when} ({alert['value']} {alert['unit']})."
    return {aud: f"{head} {ADVICE[alert['hazard']][aud]}" for aud in AUDIENCES}
