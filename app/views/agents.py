"""Agent activity: the run heartbeat, LLM calls and failures, alerts and drift monitoring."""
import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import data as D
from ui import theme as T

feats, _ = D.features()
ledger = D.logs("forecast_ledger", days=8)
calls = D.logs("agent_calls", days=8)
fails = D.logs("agent_failures", days=8)
alerts = D.logs("alerts_log", days=8)
drift = D.logs("drift_log", days=8)
now = pd.Timestamp.now(tz="UTC").floor("h")

st.html('<div class="ss-kicker">One LangGraph run every hour: forecast → alert → report (daily, or after a new alert) → drift</div>')

# ----------------------------------------------------------------------------- headline tiles
live = ledger[ledger["source"] == "live"] if len(ledger) else ledger
runs7 = live.loc[live["created_at"] >= now - pd.Timedelta(days=7), "run_id"].nunique() if len(live) else 0
llm = calls[calls["model"] != "template"] if len(calls) else calls
ok = int((llm["status"] == "ok").sum()) if len(llm) else 0
fallback = int((calls["status"] == "fallback").sum()) if len(calls) else 0
lat = llm.loc[llm["status"] == "ok", "latency_ms"] if len(llm) else pd.Series(dtype=float)
st.html(T.tiles([
    ("Agent runs, last 7 days", f"{runs7}", f"of {7 * 24} scheduled hourly runs"),
    ("LLM calls answered", f"{ok / len(llm):.0%}" if len(llm) else "–", f"{ok} of {len(llm)} attempts"),
    ("Template fallbacks", f"{fallback}", "texts written without the LLM"),
    ("Median LLM latency", f"{lat.median() / 1000:.1f} s" if len(lat) else "–", "Groq gpt-oss"),
    ("Logged failures", f"{len(fails)}", "LLM errors, fallbacks and node exceptions"),
]))

# ----------------------------------------------------------------------------- heartbeat
st.subheader("Heartbeat", anchor=False)
st.caption("One cell per hour over the last 3 days (Karachi time). A filled cell means a live forecast run was "
           "logged for that hour. Gaps are runs that GitHub's scheduler skipped or delayed. The next run rewrites "
           "the last 48 hours of features, so a gap does not leave a hole in the data.")
origins = set(pd.to_datetime(live["origin"]).dt.floor("h")) if len(live) else set()
hours = pd.date_range(now - pd.Timedelta(hours=71), now, freq="h")
loc = hours.tz_convert(D.TZ)
rows_html = []
for day in sorted(set(loc.date)):
    cells = []
    for h in range(24):
        t = pd.Timestamp(day).tz_localize(D.TZ) + pd.Timedelta(hours=h)
        if t < loc.min() or t > loc.max():
            cells.append('<span style="width:22px;height:22px"></span>')
            continue
        hit = t.tz_convert("UTC") in origins
        style = (f"background:{T.FORECAST}" if hit else f"background:{T.CARD};border:1px solid {T.AXIS}")
        cells.append(f'<span title="{t:%a %d %b %H:00}: {"run logged" if hit else "no run"}" '
                     f'style="width:22px;height:22px;border-radius:3px;display:inline-block;{style}"></span>')
    rows_html.append(f'<div style="display:flex;align-items:center;gap:3px;margin:3px 0">'
                     f'<span class="ss-meta" style="width:78px;text-align:left">{day:%a %d %b}</span>{"".join(cells)}</div>')
axis = "".join(f'<span class="ss-meta" style="width:22px;text-align:center;display:inline-block">{h:02d}</span>'
               if h % 3 == 0 else '<span style="width:22px;display:inline-block"></span>' for h in range(24))
st.html("".join(rows_html) + f'<div style="display:flex;gap:3px;margin-left:81px">{axis}</div>')

# ----------------------------------------------------------------------------- LLM calls
st.subheader("Language-model calls", anchor=False)
if calls.empty:
    st.caption("No LLM calls logged in the last 8 days.")
else:
    c = calls.assign(day=calls["created_at"].dt.tz_convert(D.TZ).dt.strftime("%a %d %b"),
                     d0=calls["created_at"].dt.tz_convert(D.TZ).dt.floor("D"))
    by = c.groupby(["d0", "day", "status"]).size().unstack(fill_value=0).reset_index().sort_values("d0")
    fig = go.Figure()
    names = {"ok": ("good", "answered"), "error": ("critical", "failed attempt"), "fallback": ("warning", "template fallback")}
    for stt, (status, label) in names.items():
        if stt in by:
            fig.add_trace(go.Bar(x=by["day"], y=by[stt], name=f"{T.STATUS[status]['icon']} {label}", width=0.16,
                                 marker=dict(color=T.STATUS[status]["color"], line=dict(color=T.CARD, width=2)),
                                 hovertemplate=f"%{{y}} {label}<extra></extra>"))
    top = int(by[[k for k in names if k in by]].sum(axis=1).max())
    fig.update_layout(barmode="stack", height=240, yaxis_title="calls", hovermode="x unified", showlegend=True,
                      yaxis=dict(dtick=1 if top <= 6 else None, tickformat="d", rangemode="tozero"))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("Fallback chain: gpt-oss-120b → gpt-oss-20b → a deterministic template, so a Groq outage never "
               "stops an alert or a report (D16).")
    summ = (llm.groupby(["agent", "model"]).agg(attempts=("status", "size"), answered=("status", lambda s: int((s == "ok").sum())),
                                               median_latency_s=("latency_ms", lambda s: round(s.median() / 1000, 2)))
            .reset_index()) if len(llm) else pd.DataFrame()
    with st.expander("Table view: calls by agent and model"):
        st.dataframe(summ, use_container_width=True, hide_index=True)

st.markdown("**Failed or fallback calls**")
if fails.empty:
    st.html(T.chip("good", "No failed agent calls in the last 8 days"))
else:
    f = fails.sort_values("created_at", ascending=False).head(50)
    st.dataframe(pd.DataFrame({
        "when": f["created_at"].dt.tz_convert(D.TZ).dt.strftime("%a %d %b %H:%M"), "agent": f["agent"],
        "model": f["model"], "status": f["status"], "error": f["error"].str.slice(0, 160)}),
        use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------- alerts log
st.subheader("Alerts issued", anchor=False)
if alerts.empty:
    st.html(T.chip("good", "No alerts in the last 8 days"))
else:
    a = alerts.sort_values("created_at", ascending=False)
    st.dataframe(pd.DataFrame({
        "issued": a["created_at"].dt.tz_convert(D.TZ).dt.strftime("%a %d %b %H:%M"),
        "level": a["level"].map(lambda l: f"{T.STATUS[T.ALERT_STATUS.get(l, 'warning')]['icon']} {l}"),
        "alert": a["title"], "forecast": a["value"].round(1), "threshold": a["threshold"], "unit": a["unit"],
        "new": a["is_new"].map({1: "new", 0: "ongoing"}), "wording": a["text_source"]}),
        use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------------- drift
st.subheader("Drift monitoring", anchor=False)
if drift.empty:
    st.caption("No drift snapshot yet. The daily run writes a full one, and hourly runs log significant events.")
else:
    # the newest full snapshot (daily runs log every feature; hourly runs only significant events)
    runs = drift.groupby("run_id").agg(n=("event_id", "size"), t=("created_at", "max"))
    full = runs[runs["n"] >= 10]
    snap = drift[drift["run_id"] == (full if len(full) else runs)["t"].idxmax()]
    when = D.local(snap["created_at"].max()).strftime("%a %d %b %H:%M")
    data = snap[snap["drift_type"] == "data"].dropna(subset=["score"]).sort_values("score")
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.markdown(f"**Data drift (PSI), last 7 days vs the same season in the training data** · {when}")
        fig = go.Figure(go.Bar(x=data["score"], y=data["metric"], orientation="h", width=0.42,
                               marker=dict(color=T.FORECAST), hovertemplate="%{y}: PSI %{x:.2f}<extra></extra>",
                               text=[f"{v:.2f}" for v in data["score"]], textposition="outside",
                               textfont=dict(color=T.INK, size=11)))
        for thr, name, anchor in [(0.10, "moderate 0.10", "right"), (0.25, "significant 0.25", "left")]:
            fig.add_vline(x=thr, line_width=1, line_color=T.INK2)
            fig.add_annotation(x=float(np.log10(thr)), y=1, yref="paper", text=name, showarrow=False, yanchor="bottom",
                               xanchor=anchor, font=dict(size=11, color=T.INK2))
        hi = max(0.5, float(data["score"].max()) * 2.5) if len(data) else 0.5
        lo = min(0.02, float(data["score"].clip(lower=0.002).min()) / 1.5) if len(data) else 0.02
        fig.update_layout(height=60 + 34 * max(len(data), 3), hovermode="closest", margin=dict(t=36),
                          xaxis=dict(title="population stability index (log scale)", type="log", gridcolor=T.GRID,
                                     showgrid=True, range=[np.log10(lo), np.log10(hi)]),
                          yaxis=dict(showgrid=False))
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with right:
        st.markdown("**Model drift: live error ÷ expected test error**")
        mod = snap[snap["drift_type"] == "model"]
        if mod.empty:
            st.caption("Not enough matched forecasts yet (48 needed per metric).")
        else:
            st.dataframe(pd.DataFrame({
                "metric": mod["metric"], "ratio": mod["score"].round(2),
                "status": mod["level"].map(lambda l: f"{T.STATUS['critical']['icon']} significant" if l == "significant"
                                           else f"{T.STATUS['good']['icon']} {l}" if l == "stable" else l),
                "detail": mod["details"].map(lambda d: ", ".join(f"{k} {v}" for k, v in json.loads(d).items()
                                                                if k in ("live_rmse", "expected_rmse", "matched"))
                                             if d else "")}), use_container_width=True, hide_index=True)
        st.caption("Retrain when any metric's ratio is ≥ 1.5× with a meaningful absolute increase, or when ≥ 3 "
                   "features drift significantly. There is a 24-hour cooldown (D17).")
    ev = drift[(drift["level"] == "significant")].sort_values("created_at", ascending=False)
    acts = ev.drop_duplicates("run_id")[["created_at", "action"]]
    st.markdown("**Retrain decisions**")
    if acts.empty:
        st.caption("No significant drift in the last 8 days.")
    else:
        st.dataframe(pd.DataFrame({"when": acts["created_at"].dt.tz_convert(D.TZ).dt.strftime("%a %d %b %H:%M"),
                                   "action": acts["action"],
                                   "drifting": [", ".join(ev.loc[ev["run_id"] == r, "metric"]) for r in
                                                ev.drop_duplicates("run_id")["run_id"]]}),
                     use_container_width=True, hide_index=True)
