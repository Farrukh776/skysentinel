"""Data & EDA: where the data comes from, how it is cleaned, and what the exploration found."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import data as D
from ui import theme as T

feats, _ = D.features()
S = D.asset_json("eda/eda_summary.json")
fig_dir = D.ASSETS / "eda"

miss = S.get("missing_pct_overall", {})
st.html(T.tiles([
    ("Hourly rows", f"{S.get('rows', 0):,}", f"{str(S.get('start', ''))[:10]} → {str(S.get('end', ''))[:10]}"),
    ("Sources", "5", "OpenWeather ×2, Open-Meteo ×2, AQICN"),
    ("OpenWeather air missing", f"{miss.get('OpenWeather air AQI', 0):.1f}%", "whole days, filled from Open-Meteo (D7)"),
    ("Imputation", "≤ 3 h gaps", "past-only, clipped to physical ranges (D8, D15)"),
]))

with st.expander("Sources and how they are fused"):
    st.dataframe(pd.DataFrame([
        ("Open-Meteo weather", "om_", "primary weather history and live data", "no key"),
        ("Open-Meteo air quality", "omaq_", "AQI fallback, kept as a feature", "no key"),
        ("Open-Meteo previous runs", "nwp24_", "the day-ahead forecast for t+24, published by t", "no key"),
        ("OpenWeather air pollution", "owa_", "primary AQI (converted to the US EPA 0–500 scale)", "free key"),
        ("OpenWeather current weather", "ow_", "live cross-check", "free key"),
        ("AQICN station", "aqicn_", "nearest fresh station within 50 km (none live at present)", "free token"),
    ], columns=["source", "prefix", "role", "access"]), use_container_width=True, hide_index=True)
    st.caption("Fusion uses source priority, not averaging. When the primary source is missing, the fallback is "
               "offset-corrected by a local, past-only ±7-day median, and both sources stay as features (D7).")

# ----------------------------------------------------------------------------- interactive history
st.subheader("Two years of Karachi, day by day", anchor=False)
choices = [t for t in D.TARGETS if t in feats and t != "wind_dir_deg"]
pick = st.segmented_control("Metric", choices, default="aqi", format_func=lambda t: D.META[t][0],
                            label_visibility="collapsed", key="hist")
if pick and len(feats):
    daily = feats[pick].tz_convert(D.TZ).resample("D")
    mean, lo, hi = daily.mean(), daily.min(), daily.max()
    label, unit, dec = D.META[pick]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hi.index, y=hi.values, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=lo.index, y=lo.values, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(37,125,224,0.10)", name="daily range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=mean.index, y=mean.values, mode="lines", line=dict(color=T.FORECAST, width=1.6),
                             name="daily mean", hovertemplate=f"%{{y:,.{dec}f}} {unit}<extra>daily mean</extra>"))
    fig.update_layout(height=320, yaxis_title=f"{label} ({unit})" if unit else label, showlegend=False)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("Line: daily mean. Band: the lowest to highest hour of each day.")

# ----------------------------------------------------------------------------- figures + findings
st.subheader("Exploratory analysis", anchor=False)
nwp = S.get("nwp_vs_persistence", {})
aqi = S.get("metrics", {}).get("aqi", {})
FIGS = [
    ("Seasons", "seasonality_monthly",
     f"AQI is a winter problem: the monthly mean runs from {aqi.get('monthly_mean_range', [0, 0])[0]:.0f} in "
     f"{aqi.get('low_month', 'Sep')} to {aqi.get('monthly_mean_range', [0, 0])[1]:.0f} in {aqi.get('peak_month', 'Dec')}. "
     "Calm, dry, stable winter air traps pollution, and monsoon winds clear it out."),
    ("Daily cycle", "diurnal_cycle",
     f"AQI peaks around {aqi.get('peak_hour_local', 11)}:00 (morning traffic under a shallow mixing layer). The "
     "afternoon sea breeze cleans the air as temperature, UV and wind peak."),
    ("Day-ahead forecasts", "nwp_vs_persistence",
     "The raw day-ahead forecast beats “same as 24 h ago” by "
     + ", ".join(f"{D.META[k][0].lower()} {v['skill_vs_persistence']:+.0%}" for k, v in nwp.items())
     + ". It catches changes that persistence can only see a day late. There is no such forecast for AQI, which is why AQI "
       "skill stays small. (The 'observed' series is also Open-Meteo, so this agreement is partly flattered.)"),
    ("AQI sources", "aqi_sources",
     "The two model-based AQI sources disagree, and the gap changes with the season. OpenWeather's winter 2024–25 "
     "levels were almost twice 2025–26's: a regime shift that shaped the train/validation design (D12)."),
    ("Distributions", "distributions",
     "AQI is right-skewed with a cap at 500. Rain is rare: most hours are dry, so rain is treated as a rare-event "
     "problem and scored with precision and recall."),
    ("Correlations", "correlation",
     "AQI tracks PM2.5 almost exactly. Temperature, pressure and the wind components move together with the seasons."),
    ("Autocorrelation", "autocorrelation",
     "Temperature and UV repeat almost exactly every 24 hours, so persistence is a hard baseline for them. AQI and "
     "wind speed keep much less of their memory over a day."),
    ("Wind", "wind_rose",
     "Two regimes: winter air comes from the north and north-east (inland, smoggy), and monsoon air from the south-west "
     "(the sea, clean)."),
    ("Missing data", "missing_data",
     "OpenWeather air is missing whole days (worst in spring 2025). After fusion and imputation, the targets are complete."),
]
tabs = st.tabs([f[0] for f in FIGS])
for tab, (_, name, text) in zip(tabs, FIGS):
    with tab:
        st.markdown(text)
        p = fig_dir / f"{name}.png"
        if p.exists():
            st.image(str(p), use_container_width=True)
st.caption("The full analysis, with every number, is in notebooks/01_eda.ipynb (refreshed on v2 data, 2026-12-12).")
