"""Watch: tomorrow at this hour, the next 24 hours, alerts, the bulletin and the track record."""
import base64
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import data as D
from ui import theme as T

feats, mode = D.features()
ledger = D.logs("forecast_ledger", days=9)
alerts = D.logs("alerts_log", days=2)
reports = D.logs("weather_reports", days=8)
metrics = D.asset_json("training/metrics.json").get("deployed", {})
now = feats.index.max() if len(feats) else pd.Timestamp.now(tz="UTC").floor("h")

fc = D.latest_forecast(ledger)
if fc.empty:
    st.info("No forecast has been logged yet. The hourly job writes one every hour.")
    st.stop()
origin, valid = fc["origin"].iloc[0], fc["forecast_for"].iloc[0]


def now_value(metric):
    return feats[metric].get(origin, np.nan) if metric in feats else np.nan


# ----------------------------------------------------------------------------- hero + bulletin
left, right = st.columns([1, 1.9], gap="large")
with left:
    aqi_fc = float(fc.loc["aqi", "value"]) if "aqi" in fc.index else np.nan
    label, status = D.aqi_category(aqi_fc)
    aqi_now = now_value("aqi")
    st.html(f"""
    <div class="ss-kicker">Air quality · {D.local(valid).strftime('%a %d %b, %H:%M')}</div>
    <div class="ss-hero" style="margin-top:10px">
      <span class="num">{D.fmt('aqi', aqi_fc, unit=False)}</span><span class="unit">US AQI</span>
      <div style="margin-top:12px">{T.chip(status, label) if status else ''}</div>
      <div class="sub">Now {D.fmt('aqi', aqi_now, unit=False)} · forecast made {D.local(origin).strftime('%H:%M')}
        for the same hour tomorrow</div>
    </div>""")
with right:
    st.html('<div class="ss-kicker">Bulletin</div>')
    if reports.empty:
        st.caption("No report yet. The daily job writes one at 06:20, and the agents add one after a new alert.")
    else:
        r = reports.sort_values("created_at").iloc[-1]
        paras = "".join(f"<p>{html.escape(p.strip())}</p>" for p in str(r["text"]).split("\n") if p.strip())
        who = "written by " + (r["text_source"] if r["text_source"] != "template" else "the template fallback")
        st.html(f"""<div class="ss-bulletin" style="margin-top:10px">{paras}</div>
        <div class="ss-note" style="margin-top:6px;padding-left:21px">Issued {D.local(r['created_at']).strftime('%a %d %b, %H:%M')}
        · trigger: {html.escape(str(r['trigger']))} · {html.escape(who)} from structured facts only</div>""")

# ----------------------------------------------------------------------------- horizon rails
st.html('<div style="height:18px"></div>')
with st.container(border=True):
    st.html(f"""<div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px">
      <div><div class="ss-kicker">Tomorrow at {D.local(valid).strftime('%H:%M')}, against what is normal</div></div>
      <div><span class="ss-key"><i class="dot" style="background:#fff;border:2px solid {T.INK2}"></i>now</span>
      <span class="ss-key"><i class="dot" style="background:{T.FORECAST}"></i>forecast</span>
      <span class="ss-key"><i class="band"></i>normal: middle half of past years at this hour, ±15 days</span></div></div>""")
    MIN_SPAN = {"temperature_c": 4, "humidity_pct": 20, "aqi": 50, "uv_index": 2, "wind_speed_ms": 2,
                "rain_prob": 25, "precip_mm": 1}
    rows = []
    for m in ["temperature_c", "humidity_pct", "aqi", "uv_index", "wind_speed_ms", "rain_prob", "precip_mm"]:
        if m not in fc.index:
            continue
        v_now, v_fc = now_value(m), float(fc.loc[m, "value"])
        n = D.seasonal_normal(feats, m, valid)
        if not n:
            continue
        lo = min(n["p05"], v_fc, v_now if not np.isnan(v_now) else v_fc)
        hi = max(n["p95"], v_fc, v_now if not np.isnan(v_now) else v_fc)
        if hi - lo < MIN_SPAN[m]:  # zero-heavy metrics (rain): keep a meaningful scale
            hi = lo + MIN_SPAN[m]
        pad = (hi - lo) * 0.06
        lo, hi = lo - pad, hi + pad
        pos = lambda x: float(np.clip((x - lo) / (hi - lo) * 100, 0, 100))  # noqa: E731
        a, b = sorted([pos(v_fc), pos(v_now if not np.isnan(v_now) else v_fc)])
        delta = v_fc - v_now if not np.isnan(v_now) else np.nan
        dtxt = "" if np.isnan(delta) else f"{'+' if delta >= 0 else '−'}{D.fmt(m, abs(delta), unit=False)} vs now"
        r = lambda x: round(x, D.META[m][2])  # noqa: E731  (judge on displayed values: 0.4 % rain is "0 %")
        where = ("above normal" if r(v_fc) > r(n["p75"]) else "below normal" if r(v_fc) < r(n["p25"]) else "within normal")
        label, unit, _ = D.META[m]
        rows.append(f"""
        <div class="ss-rail" title="{label}: forecast {D.fmt(m, v_fc)}, now {D.fmt(m, v_now)}; normal {D.fmt(m, n['p25'])}–{D.fmt(m, n['p75'])}">
          <div class="lab">{label}<small>{where}</small></div>
          <div class="now">now <b>{D.fmt(m, v_now, unit=False)}</b></div>
          <div class="ss-track">
            <div class="base"></div>
            <div class="band" style="left:{pos(n['p25']):.1f}%;width:{max(pos(n['p75']) - pos(n['p25']), 0.8):.1f}%"></div>
            <div class="move" style="left:{a:.1f}%;width:{b - a:.1f}%"></div>
            <div class="dot now" style="left:{pos(v_now if not np.isnan(v_now) else v_fc):.1f}%"></div>
            <div class="dot fc" style="left:{pos(v_fc):.1f}%"></div>
            <div class="tick" style="left:{pos(n['p25']):.1f}%">{D.fmt(m, n['p25'], unit=False)}</div>
            <div class="tick" style="left:{pos(n['p75']):.1f}%">{D.fmt(m, n['p75'], unit=False)}</div>
          </div>
          <div class="fc">{D.fmt(m, v_fc, unit=False)}<small>{unit if unit not in ('', '°') else ''}</small>
            <div class="ss-note" style="font-weight:400">{dtxt}</div></div>
        </div>""")
    # wind direction: a compass, not a rail (it is circular)
    if "wind_dir_deg" in fc.index:
        d_now, d_fc = now_value("wind_dir_deg"), float(fc.loc["wind_dir_deg", "value"])

        def arrow(deg, color, width, dash=""):
            # wind direction is where it blows FROM; the arrow points where it blows TO
            return (f'<g transform="rotate({(deg + 180) % 360:.0f} 40 40)"><line x1="40" y1="56" x2="40" y2="18" '
                    f'stroke="{color}" stroke-width="{width}" stroke-linecap="round" {dash}/>'
                    f'<path d="M33 26 L40 14 L47 26" fill="none" stroke="{color}" stroke-width="{width}" '
                    f'stroke-linecap="round" stroke-linejoin="round"/></g>')
        rose = (f'<svg width="80" height="80" viewBox="0 0 80 80" role="img" aria-label="wind from '
                f'{D.compass(d_fc)} tomorrow, {D.compass(d_now) if not np.isnan(d_now) else "unknown"} now">'
                f'<circle cx="40" cy="40" r="33" fill="none" stroke="{T.GRID}" stroke-width="1.5"/>'
                f'<text x="40" y="9" text-anchor="middle" font-size="9" fill="{T.INK2}" font-family="monospace">N</text>'
                + (arrow(d_now, T.INK2, 1.5, 'stroke-dasharray="3 3"') if not np.isnan(d_now) else "")
                + arrow(d_fc, T.FORECAST, 2.5) + "</svg>")
        # st.html sanitises inline <svg>; an <img> with a data URI survives
        svg = rose.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
        rose = ('<img alt="wind compass" width="80" height="80" src="data:image/svg+xml;base64,'
                + base64.b64encode(svg.encode()).decode() + '">')
        rows.append(f"""
        <div class="ss-rail">
          <div class="lab">Wind direction<small>blowing from</small></div>
          <div class="now">now <b>{D.compass(d_now) if not np.isnan(d_now) else '–'}</b></div>
          <div class="ss-compass">{rose}<span class="ss-note">Arrows show where the air is going: dashed grey now,
            blue tomorrow. Winter air from the north and north-east brings smog in from inland; sea breezes from the
            south-west clean it out.</span></div>
          <div class="fc">{D.compass(d_fc)}<small>{d_fc:.0f}°</small></div>
        </div>""")
    st.html("".join(rows))

# ----------------------------------------------------------------------------- alerts
latest_run_alerts = pd.DataFrame()
if not alerts.empty:
    newest = alerts["created_at"].max()
    latest_run_alerts = alerts[alerts["created_at"] == newest].sort_values("severity", ascending=False)
st.html('<div style="height:6px"></div>')
with st.container(border=True):
    st.html('<div class="ss-kicker">Active alerts</div>')
    if latest_run_alerts.empty:
        st.html(f'<div style="margin-top:10px">{T.chip("good", "No hazard forecast for the next 24 hours")}</div>')
    else:
        cards = []
        for _, a in latest_run_alerts.iterrows():
            status = T.ALERT_STATUS.get(a["level"], "warning")
            new = "new" if int(a["is_new"]) else "ongoing"
            cards.append(f"""<div class="ss-alert">
              {T.chip(status, a['level'].capitalize())} <span class="ss-note">{new} · {html.escape(str(a['hazard']))}
              · forecast {a['value']:.1f} {html.escape(str(a['unit']))} vs threshold {a['threshold']:.1f}</span>
              <div class="t">{html.escape(str(a['title']))}</div>
              <div class="ss-aud">
                <div class="who">Everyone</div><div>{html.escape(str(a['msg_public']))}</div>
                <div class="who">Sensitive groups</div><div>{html.escape(str(a['msg_sensitive']))}</div>
                <div class="who">Outdoor workers</div><div>{html.escape(str(a['msg_workers']))}</div>
              </div></div>""")
        st.html("".join(cards))
        st.caption("Hazards come from fixed rules (US EPA AQI, NOAA heat index, WHO UV, Beaufort wind, rain "
                   "intensity). The language model only writes the wording.")

# ----------------------------------------------------------------------------- next 24 hours
st.subheader("The next 24 hours", anchor=False)
choices = [m for m in D.TARGETS if m in feats]
pick = st.segmented_control("Metric", choices, default="temperature_c", format_func=lambda m: D.META[m][0],
                            label_visibility="collapsed", key="next24")
pick = pick or "temperature_c"
label, unit, dec = D.META[pick]
hist = feats[pick].loc[now - pd.Timedelta(hours=48):].dropna()
path = D.forecast_path(ledger, pick, now)
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist.index.tz_convert(D.TZ), y=hist.values, name="observed", mode="lines",
                         line=dict(color=T.OBSERVED, width=2),
                         hovertemplate=f"%{{y:,.{dec}f}} {unit}<extra>observed</extra>"))
if len(path):
    fig.add_trace(go.Scatter(x=path["forecast_for"].dt.tz_convert(D.TZ), y=path["value"], name="forecast",
                             mode="lines+markers", line=dict(color=T.FORECAST, width=2),
                             marker=dict(size=8, color=T.FORECAST, line=dict(color=T.CARD, width=2)),
                             hovertemplate=f"%{{y:,.{dec}f}} {unit}<extra>forecast</extra>"))
fig.add_vline(x=D.local(now), line_width=1, line_color=T.AXIS)
fig.add_annotation(x=D.local(now), y=1, yref="paper", text="now", showarrow=False, yanchor="bottom",
                   font=dict(color=T.INK2, size=11))
fig.update_layout(height=330, yaxis_title=f"{label} ({unit})" if unit else label, legend_title_text="")
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
n_ahead = int((path["forecast_for"] > now).sum()) if len(path) else 0
st.caption(f"Each hourly run forecasts the same hour tomorrow, so the blue path fills in as runs accumulate "
           f"({n_ahead} of the next 24 hours forecast so far).")
with st.expander("Table view"):
    tv = pd.concat([hist.rename("observed"),
                    path.set_index("forecast_for")["value"].rename("forecast") if len(path) else pd.Series(dtype=float)],
                   axis=1)
    tv.index = tv.index.tz_convert(D.TZ).strftime("%a %d %b %H:%M")
    st.dataframe(tv.round(dec), use_container_width=True)

# ----------------------------------------------------------------------------- track record
st.subheader("What we said, and what happened", anchor=False)
pick2 = st.segmented_control("Metric ", choices, default="aqi", format_func=lambda m: D.META[m][0],
                             label_visibility="collapsed", key="record")
pick2 = pick2 or "aqi"
label, unit, dec = D.META[pick2]
tr = D.track_record(ledger, feats, pick2)
if tr.empty:
    st.caption("No forecast hour has passed yet for this metric.")
else:
    tr = tr[tr["forecast_for"] >= now - pd.Timedelta(days=7)]
    if pick2 == "wind_dir_deg":
        err = (tr["forecast"] - tr["observed"] + 180) % 360 - 180
    else:
        err = tr["forecast"] - tr["observed"]
    rmse = float(np.sqrt(np.mean(err**2)))
    expected = metrics.get(pick2, {}).get("rmse")
    live_n = int((tr["source"] == "live").sum())
    st.html(T.tiles([
        ("Error over the last 7 days (RMSE)", D.fmt(pick2, rmse), f"{len(tr)} forecast hours"),
        ("Expected error (30-day test set)", D.fmt(pick2, expected) if expected else "–", "from training"),
        ("Ratio", f"{rmse / expected:.2f}×" if expected else "–", "≥ 1.5× with a real size floor asks for a retrain"),
        ("Live vs hindcast", f"{live_n} / {len(tr) - live_n}", "hindcasts: out-of-sample replays (D16)"),
    ]))
    fig = go.Figure()
    x = tr["forecast_for"].dt.tz_convert(D.TZ)
    fig.add_trace(go.Scatter(x=x, y=tr["observed"], name="observed", mode="lines", line=dict(color=T.OBSERVED, width=2),
                             hovertemplate=f"%{{y:,.{dec}f}} {unit}<extra>observed</extra>"))
    fig.add_trace(go.Scatter(x=x, y=tr["forecast"], name="forecast, made 24 h earlier", mode="lines",
                             line=dict(color=T.FORECAST, width=2),
                             hovertemplate=f"%{{y:,.{dec}f}} {unit}<extra>forecast</extra>"))
    fig.update_layout(height=320, yaxis_title=f"{label} ({unit})" if unit else label)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    with st.expander("Table view"):
        t2 = tr.assign(forecast_for=x.dt.strftime("%a %d %b %H:%M")).set_index("forecast_for").round(dec)
        st.dataframe(t2, use_container_width=True)
