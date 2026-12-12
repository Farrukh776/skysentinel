"""SkySentinel visual system: one place for colour roles, CSS and the Plotly template.

Colours follow the dataviz method: categorical slots in fixed order (validated: all-pairs CVD
dE >= 12.6, normal-vision >= 23 on #ffffff; orange/aqua sit below 3:1, so every chart also has
a table view), a single-hue blue ramp for magnitude, and status colours reserved for alerts,
always paired with an icon and a label. Flat surfaces only: no gradients anywhere.
"""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

# surfaces & ink
PAPER = "#f4f2ec"      # page plane: warm chart-paper
CARD = "#ffffff"       # chart surface
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
RULE = "rgba(11,11,11,0.10)"

# categorical slots (fixed order: identity follows the series, never its rank)
FORECAST = "#257de0"   # slot 1 blue: anything SkySentinel predicts
OBSERVED = "#f47230"   # slot 2 orange: what actually happened
REFERENCE = "#00b894"  # slot 3 aqua: a third reference series (e.g. persistence)
BLUE_100, BLUE_250 = "#cce3fd", "#84b9f3"  # sequential ramp steps (normal-range band, tracks)

# status: reserved for meaning, never a series colour
STATUS = {
    "good": {"color": "#0aac23", "icon": "✓", "ink": "#006c10"},
    "warning": {"color": "#fbb315", "icon": "!", "ink": "#8a5a00"},
    "serious": {"color": "#f18a59", "icon": "▲", "ink": "#a4400f"},
    "critical": {"color": "#dc3c3d", "icon": "✕", "ink": "#b02223"},
}
ALERT_STATUS = {"advisory": "warning", "warning": "serious", "danger": "critical"}

SANS = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'
MONO = 'ui-monospace, "SF Mono", "Cascadia Mono", Consolas, monospace'

CSS = f"""
<style>
  .stApp {{ background: {PAPER}; }}
  header[data-testid="stHeader"] {{ background: {PAPER}; }}
  .block-container {{ padding-top: 4.6rem; max-width: 1240px; }}
  html, body, [class*="css"] {{ font-family: {SANS}; color: {INK}; }}
  h1, h2, h3 {{ letter-spacing: -0.01em; font-weight: 600; }}
  div[data-testid="stVerticalBlockBorderWrapper"] {{ background: {CARD}; border-color: {RULE} !important; border-radius: 6px; }}
  /* masthead */
  .ss-mast {{ display:flex; justify-content:space-between; align-items:flex-end; gap:24px;
             border-bottom: 2px solid {INK}; padding-bottom: 10px; margin-bottom: 18px; flex-wrap: wrap; }}
  .ss-mast .name {{ font-size: 13px; font-weight: 700; letter-spacing: .22em; text-transform: uppercase; }}
  .ss-mast .title {{ font-size: 30px; font-weight: 600; line-height: 1.1; margin-top: 2px; }}
  .ss-meta {{ font-family: {MONO}; font-size: 11.5px; color: {INK2}; text-align: right; line-height: 1.6; }}
  .ss-meta b {{ color: {INK}; font-weight: 600; }}
  .ss-kicker {{ font-family: {MONO}; font-size: 11px; letter-spacing: .12em; text-transform: uppercase; color: {INK2}; }}
  .ss-note {{ font-size: 12.5px; color: {INK2}; }}
  /* hero */
  .ss-hero .num {{ font-size: 64px; font-weight: 600; line-height: 1; letter-spacing: -0.02em; }}
  .ss-hero .unit {{ font-size: 15px; color: {INK2}; margin-left: 6px; }}
  .ss-hero .sub {{ font-size: 13px; color: {INK2}; margin-top: 8px; }}
  /* status chip: icon + label, never colour alone */
  .ss-chip {{ display:inline-flex; align-items:center; gap:7px; font-size:12.5px; font-weight:600;
             padding: 3px 10px 3px 4px; border-radius: 999px; border: 1px solid {RULE}; background: {CARD}; }}
  .ss-chip .ic {{ width:18px; height:18px; border-radius:50%; display:inline-flex; align-items:center;
                 justify-content:center; font-size:11px; color:#fff; font-weight:700; }}
  /* horizon rails */
  .ss-rail {{ display:grid; grid-template-columns: 150px 92px 1fr 120px; align-items:center; gap: 14px;
             padding: 11px 0; border-top: 1px solid {GRID}; }}
  .ss-rail:first-child {{ border-top: none; }}
  .ss-rail .lab {{ font-size: 13.5px; font-weight: 600; }}
  .ss-rail .lab small {{ display:block; font-weight:400; color:{INK2}; font-size: 11.5px; }}
  .ss-rail .now {{ font-size: 13px; color: {INK2}; text-align:right; }}
  .ss-rail .now b {{ color: {INK}; font-size: 15px; font-weight: 600; }}
  .ss-rail .fc {{ font-size: 19px; font-weight: 600; }}
  .ss-rail .fc small {{ font-size: 12px; color: {INK2}; font-weight: 400; margin-left: 4px; }}
  .ss-track {{ position: relative; height: 34px; }}
  .ss-track .base {{ position:absolute; left:0; right:0; top:16px; height:2px; background:{GRID}; border-radius:2px; }}
  .ss-track .band {{ position:absolute; top:10px; height:14px; background:{BLUE_100}; border-radius:3px; }}
  .ss-track .move {{ position:absolute; top:16px; height:2px; background:{BLUE_250}; }}
  .ss-track .dot {{ position:absolute; top:11px; width:12px; height:12px; border-radius:50%; margin-left:-6px;
                   box-shadow: 0 0 0 2px {CARD}; }}
  .ss-track .dot.now {{ background:{CARD}; border: 2px solid {INK2}; width:8px; height:8px; top:12px; margin-left:-6px; }}
  .ss-track .dot.fc {{ background:{FORECAST}; }}
  .ss-track .tick {{ position:absolute; top:26px; font-family:{MONO}; font-size:10px; color:{INK2}; transform:translateX(-50%); white-space:nowrap; }}
  /* bulletin */
  .ss-bulletin {{ border-left: 3px solid {INK}; padding: 2px 0 2px 18px; font-size: 15.5px; line-height: 1.65; max-width: 72ch; }}
  .ss-bulletin p {{ margin: 0 0 .7em 0; }}
  /* compass */
  .ss-compass {{ display:flex; align-items:center; gap: 14px; }}
  /* alert card */
  .ss-alert {{ border-top: 1px solid {GRID}; padding: 12px 0; }}
  .ss-alert:first-child {{ border-top: none; }}
  .ss-alert .t {{ font-weight: 600; font-size: 15px; margin: 6px 0 2px; }}
  .ss-aud {{ display:grid; grid-template-columns: 120px 1fr; gap: 4px 14px; font-size: 13.5px; margin-top: 8px; }}
  .ss-aud .who {{ font-family:{MONO}; font-size: 11px; text-transform: uppercase; letter-spacing:.08em; color:{INK2}; padding-top:2px; }}
  /* stat tiles */
  .ss-tiles {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }}
  .ss-tile {{ background:{CARD}; border:1px solid {RULE}; border-radius:6px; padding: 12px 14px; }}
  .ss-tile .l {{ font-size: 12px; color:{INK2}; }}
  .ss-tile .v {{ font-size: 26px; font-weight: 600; margin-top: 2px; }}
  .ss-tile .d {{ font-size: 12px; color:{INK2}; margin-top: 2px; }}
  .ss-key {{ display:inline-flex; align-items:center; gap:6px; font-size:12px; color:{INK2}; margin-right:16px; }}
  .ss-key i {{ display:inline-block; width:16px; height:3px; border-radius:2px; }}
  .ss-key i.dot {{ width:10px; height:10px; border-radius:50%; }}
  .ss-key i.band {{ width:16px; height:10px; border-radius:2px; background:{BLUE_100}; }}
</style>
"""


def apply():
    st.html(CSS)
    tpl = go.layout.Template()
    tpl.layout = go.Layout(
        font=dict(family=SANS, size=12, color=INK2), paper_bgcolor=CARD, plot_bgcolor=CARD,
        colorway=[FORECAST, OBSERVED, REFERENCE], margin=dict(l=8, r=16, t=28, b=8),
        xaxis=dict(showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS, zeroline=False),
        yaxis=dict(gridcolor=GRID, gridwidth=1, zeroline=False, linecolor=AXIS, tickformat=",~r"),
        hoverlabel=dict(bgcolor=CARD, bordercolor=AXIS, font=dict(family=SANS, size=12, color=INK)),
        legend=dict(orientation="h", y=1.08, x=0, font=dict(color=INK2, size=12), bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
    )
    pio.templates["skysentinel"] = tpl
    pio.templates.default = "skysentinel"


def chip(status: str, label: str) -> str:
    s = STATUS[status]
    return (f'<span class="ss-chip"><span class="ic" style="background:{s["color"]}">{s["icon"]}</span>'
            f'<span style="color:{INK}">{label}</span></span>')


def tiles(items) -> str:
    """items: (label, value, detail) -> a stat-tile row (proportional figures, no colour)."""
    cells = "".join(f'<div class="ss-tile"><div class="l">{l}</div><div class="v">{v}</div>'
                    f'<div class="d">{d}</div></div>' for l, v, d in items)
    return f'<div class="ss-tiles">{cells}</div>'
