"""US EPA AQI from pollutant concentrations.

OpenWeather's own `aqi` field is a 1-5 band, so we compute the US AQI (0-500) from
its raw concentrations to put it on the same scale as AQICN. We use hourly
concentrations directly (a simplification of the 24h/8h averaging in the EPA rule).
"""
import math

# (C_low, C_high, I_low, I_high)
_PM25 = [(0.0, 9.0, 0, 50), (9.1, 35.4, 51, 100), (35.5, 55.4, 101, 150),
         (55.5, 125.4, 151, 200), (125.5, 225.4, 201, 300), (225.5, 325.4, 301, 500)]
_PM10 = [(0, 54, 0, 50), (55, 154, 51, 100), (155, 254, 101, 150),
         (255, 354, 151, 200), (355, 424, 201, 300), (425, 604, 301, 500)]
# O3 in ppb (8h breakpoints used on hourly values); OpenWeather gives ug/m3 -> ppb = ug/m3 / 1.96
_O3 = [(0, 54, 0, 50), (55, 70, 51, 100), (71, 85, 101, 150),
       (86, 105, 151, 200), (106, 200, 201, 300)]


def _sub_index(c, table, decimals):
    if c is None or (isinstance(c, float) and math.isnan(c)) or c < 0:
        return None
    c = math.floor(c * 10**decimals) / 10**decimals
    for c_lo, c_hi, i_lo, i_hi in table:
        if c <= c_hi:
            return round((i_hi - i_lo) / (c_hi - c_lo) * (c - c_lo) + i_lo)
    return 500


def us_aqi(pm2_5=None, pm10=None, o3_ugm3=None):
    """Return the US AQI (max of sub-indices) or None if no pollutant is available."""
    subs = [
        _sub_index(pm2_5, _PM25, 1),
        _sub_index(pm10, _PM10, 0),
        _sub_index(None if o3_ugm3 is None else o3_ugm3 / 1.96, _O3, 0),
    ]
    subs = [s for s in subs if s is not None]
    return max(subs) if subs else None
