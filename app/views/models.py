"""Models & SHAP: skill against persistence, the registry's decisions, model comparison and explanations."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui import data as D
from ui import theme as T

m = D.asset_json("training/metrics.json")
meta, dep, winter = m.get("meta", {}), m.get("deployed", {}), m.get("winter_backtest", {}).get("metrics", {})
comp = D.asset_csv("training/comparison.csv")
shap = D.asset_json("shap/shap_summary.json")
if not dep:
    st.info("No training report found in app/assets/training.")
    st.stop()

ts = pd.Timestamp(meta.get("trained_at")) if meta.get("trained_at") else None
st.html(T.tiles([
    ("Registered model", f"v{meta.get('registry_version', '–')}", "skysentinel_forecaster in Hopsworks"),
    ("Trained", D.local(ts).strftime("%d %b %H:%M") if ts is not None else "–", f"reason: {meta.get('reason', '–')}"),
    ("Test period (untouched)", f"{meta.get('test_days', 30)} days",
     f"{str(meta.get('test_start', ''))[:10]} → {str(meta.get('test_end', ''))[:10]}"),
    ("Validation", f"{meta.get('val_days', 150)} days", "model choice and champion/challenger"),
]))

# ----------------------------------------------------------------------------- skill
st.subheader("How much better than “same as 24 hours ago”?", anchor=False)
order = [t for t in D.TARGETS if t in dep][::-1]
names = [D.META[t][0] for t in order]
test_skill = [dep[t].get("skill_vs_persistence", 0) * 100 for t in order]
fig = go.Figure()
fig.add_trace(go.Bar(y=names, x=test_skill, orientation="h", name="last 30 days (test)", marker_color=T.FORECAST,
                     width=0.32, text=[f"{v:+.0f}%" for v in test_skill], textposition="outside",
                     textfont=dict(color=T.INK, size=11), hovertemplate="%{y}: %{x:+.1f}%<extra>test</extra>"))
if winter:
    w = [winter.get(t, {}).get("skill_vs_persistence", float("nan")) * 100 for t in order]
    fig.add_trace(go.Bar(y=names, x=w, orientation="h", name="winter 2025–26 backtest", marker_color=T.OBSERVED,
                         width=0.32, text=[f"{v:+.0f}%" for v in w], textposition="outside",
                         textfont=dict(color=T.INK, size=11), hovertemplate="%{y}: %{x:+.1f}%<extra>winter</extra>"))
fig.add_vline(x=0, line_width=1, line_color=T.AXIS)
fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.12, height=470, hovermode="closest",
                  xaxis=dict(title="RMSE reduction vs persistence (%)", showgrid=True, gridcolor=T.GRID),
                  yaxis=dict(showgrid=False))
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
st.caption("Each metric's model is chosen on validation and scored on the untouched test month. The winter "
           "backtest retrains on data up to Nov 2025 and scores the 2025–26 smog season. Most weather skill holds "
           "in winter. UV is the exception: low, steady winter UV is easier for persistence. AQI has no skill, so "
           "persistence is deployed for it (D15).")

rows = []
for t in D.TARGETS:
    if t not in dep:
        continue
    d = dep[t]
    rows.append({"metric": D.META[t][0], "model": d.get("model"), "RMSE": round(d.get("rmse", float("nan")), 3),
                 "MAE": round(d.get("mae", float("nan")), 3),
                 "R²": None if d.get("r2") is None else round(d["r2"], 3),
                 "skill vs persistence": f"{d.get('skill_vs_persistence', 0):+.1%}",
                 "registry decision": meta.get("decisions", {}).get("wind_vec" if t == "wind_dir_deg" else t, "")})
with st.expander("Table view: deployed models and registry decisions", expanded=False):
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Champion/challenger: a challenger replaces the champion only when it is ≥ 1% better on the same "
               "validation rows, or when the champion is more than 30 days staler and the challenger is within 1% (D19).")

# ----------------------------------------------------------------------------- comparison
st.subheader("Every model family, per metric", anchor=False)
choices = [t for t in D.TARGETS if not comp.empty and t in set(comp["metric"])]
pick = st.segmented_control("Metric", choices, default=choices[0] if choices else None,
                            format_func=lambda t: D.META[t][0], label_visibility="collapsed", key="cmp")
if pick:
    c = comp[(comp["metric"] == pick) & (comp["split"] == "test")].sort_values("rmse", ascending=False)
    if c.empty:
        c = comp[(comp["metric"] == pick)].sort_values("rmse", ascending=False)
    colors = [T.FORECAST if s else T.AXIS for s in c["selected"]]
    fig = go.Figure(go.Bar(y=c["model"], x=c["rmse"], orientation="h", width=0.42, marker_color=colors,
                           text=[f"{v:,.3g}" for v in c["rmse"]], textposition="outside",
                           textfont=dict(color=T.INK, size=11), hovertemplate="%{y}: RMSE %{x:,.3f}<extra></extra>"))
    fig.update_layout(height=60 + 38 * len(c), hovermode="closest",
                      xaxis=dict(title=f"test RMSE ({D.META[pick][1] or 'index'})", type="log" if c["rmse"].max() > 10 * c["rmse"].min() else "linear",
                                 showgrid=True, gridcolor=T.GRID), yaxis=dict(showgrid=False))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("Blue = the model deployed for this metric; grey = the other candidates. The choice is made on "
               "validation, so the best test score can belong to another model: an honest result, not a re-pick. "
               "A log scale is used when one model is far worse, as SARIMAX is for AQI.")

# ----------------------------------------------------------------------------- SHAP
st.subheader("What drives each forecast (SHAP)", anchor=False)
sh_choices = [t for t in D.TARGETS if t in shap]
pick2 = st.segmented_control("Explain", sh_choices, default="temperature_c" if "temperature_c" in sh_choices else None,
                             format_func=lambda t: D.META[t][0], label_visibility="collapsed", key="shap")
if pick2:
    s = shap[pick2]
    top = pd.Series(s.get("top_features", {})).sort_values().tail(12)
    fig = go.Figure(go.Bar(y=top.index, x=top.values, orientation="h", width=0.42, marker_color=T.FORECAST,
                           hovertemplate="%{y}: mean |SHAP| %{x:.4f}<extra></extra>"))
    fig.update_layout(height=70 + 30 * len(top), hovermode="closest",
                      xaxis=dict(title="mean |SHAP value| (average effect on the forecast)", showgrid=True, gridcolor=T.GRID),
                      yaxis=dict(showgrid=False))
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    note = ("explains the deployed model" if s.get("deployed") else
            f"the deployed model ({dep.get(pick2, {}).get('model', '?')}) has no tree explainer, so this explains the best "
            f"tree model ({s.get('model')}) as a stand-in")
    st.caption(f"SHAP for {D.META[pick2][0].lower()}: {note}. Feature names: `nwp24_*` are the day-ahead forecasts "
               "for the target hour, `*_roll6/24` are rolling means and `doy`/`hour` sin/cos are the cycles.")
    img = D.ASSETS / "shap" / f"shap_{pick2}.png"
    bee = D.ASSETS / "shap" / f"shap_{pick2}_beeswarm.png"
    with st.expander("Original SHAP plots"):
        for p in (bee, img):
            if p.exists():
                st.image(str(p), use_container_width=True)
