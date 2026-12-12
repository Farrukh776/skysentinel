"""SkySentinel dashboard: Karachi 24-hour watch.  Run: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
st.set_page_config(page_title="SkySentinel · Karachi 24-hour watch", page_icon="◐", layout="wide")

from ui import data as D  # noqa: E402  (bootstraps secrets before skysentinel is imported)
from ui import theme  # noqa: E402

theme.apply()

with st.spinner("Reading the feature store (the first visit takes about half a minute)…"):
    feats, mode = D.features()
metrics = D.asset_json("training/metrics.json")
version = metrics.get("meta", {}).get("registry_version", "–")
last = D.local(feats.index.max()).strftime("%d %b %H:%M") if len(feats) else "–"
src = "Hopsworks, live" if mode == "live" else "local snapshot"

st.html(f"""
<div class="ss-mast">
  <div><div class="name">SkySentinel</div><div class="title">Karachi, the next 24 hours</div></div>
  <div class="ss-meta">{D.settings.lat:.2f}°N {D.settings.lon:.2f}°E · Karachi time (UTC+5)<br>
    latest observed hour <b>{last}</b> · model <b>v{version}</b> · data: {src}</div>
</div>""")
if mode != "live":
    st.caption("Showing the last local snapshot: the live feature store could not be reached. "
               + st.session_state.get("source_error", ""))

pages = [
    st.Page("views/watch.py", title="Watch", icon=":material/visibility:", default=True),
    st.Page("views/agents.py", title="Agent activity", icon=":material/smart_toy:"),
    st.Page("views/models.py", title="Models & SHAP", icon=":material/insights:"),
    st.Page("views/data.py", title="Data & EDA", icon=":material/dataset:"),
]
st.navigation(pages, position="top").run()
