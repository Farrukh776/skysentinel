"""Exploratory data analysis: figures (PNG, for the notebook and dashboard) and a stats summary.

Colours follow one validated palette (blue, orange, aqua categorical; blue sequential;
blue <-> red diverging with a grey midpoint). Single-series panels carry no legend; the
title names the metric.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .config import ROOT, TARGETS, settings  # noqa: E402

FIG_DIR = ROOT / "app" / "assets" / "eda"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f18a59", "#dc3c3d"])

LABELS = {
    "aqi": "AQI (US EPA)", "temperature_c": "Temperature (°C)", "precip_mm": "Precipitation (mm/h)",
    "rain_prob": "Rain probability (%)", "humidity_pct": "Humidity (%)", "uv_index": "UV index",
    "wind_speed_ms": "Wind speed (m/s)", "wind_dir_deg": "Wind direction (°)",
}
ZERO_HEAVY = {"precip_mm", "rain_prob"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.labelsize": 9, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2, "font.size": 9,
        "legend.frameon": False, "legend.fontsize": 8,
    })


def _local(df):
    return df.index.tz_convert(settings.tz)


def _grid(n=8, title=None):
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.4), constrained_layout=True)
    if title:
        fig.suptitle(title, fontsize=13, color=INK, x=0.01, ha="left")
    return fig, axes.ravel()


def _save(fig, name, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


CACHE = ROOT / "data" / "cache"


def load(refresh=False):
    """(features, raw) from Hopsworks, cached to data/cache/store_*.parquet."""
    fp, rp = CACHE / "store_features.parquet", CACHE / "store_raw.parquet"
    if not refresh and fp.exists() and rp.exists():
        return pd.read_parquet(fp), pd.read_parquet(rp)
    from . import feature_store as store

    fs = store.login()
    f, raw = store.read_features(fs), store.read_raw(fs)
    CACHE.mkdir(parents=True, exist_ok=True)
    f.to_parquet(fp)
    raw.to_parquet(rp)
    return f, raw


# ----------------------------------------------------------------------------- figures
def fig_distributions(f):
    fig, axes = _grid(title="Distribution of each forecast metric (hourly, Dec 2024 – Dec 2026)")
    for ax, c in zip(axes, TARGETS):
        s = f[c].dropna()
        if c == "precip_mm":
            wet = s[s > 0]
            ax.hist(wet, bins=40, color=BLUE, edgecolor="white", linewidth=0.5)
            ax.set_yscale("log")
            ax.set_title(f"{LABELS[c]}: wet hours only ({len(wet) / len(s):.1%})")
        elif c == "wind_dir_deg":
            ax.hist(s, bins=np.arange(0, 361, 15), color=BLUE, edgecolor="white", linewidth=0.5)
            ax.set_xticks([0, 90, 180, 270, 360], ["N", "E", "S", "W", "N"])
            ax.set_title(LABELS[c])
        else:
            ax.hist(s, bins=50, color=BLUE, edgecolor="white", linewidth=0.5)
            ax.axvline(s.median(), color=INK, linewidth=1, linestyle="--")
            ax.text(0.98, 0.95, f"median {s.median():.1f}\nmean {s.mean():.1f}", transform=ax.transAxes,
                    ha="right", va="top", color=INK, fontsize=8)
            ax.set_title(LABELS[c])
        ax.set_ylabel("hours")
    return fig


def _profile(f, key, xs, xlabel, title, xticklabels=None):
    fig, axes = _grid(title=title)
    for ax, c in zip(axes, TARGETS):
        if c == "wind_dir_deg":
            # circular mean of direction, not an arithmetic mean
            g = f.groupby(key)[["wind_u", "wind_v"]].mean()
            # shown on 90..450 (seam at East, where Karachi's wind almost never comes from),
            # so westerly and northerly winds both plot as continuous lines
            mean = ((np.degrees(np.arctan2(-g["wind_u"], -g["wind_v"])) - 90) % 360 + 90).reindex(xs)
            ax.plot(xs, mean.values, color=BLUE, marker="o", markersize=4)
            ax.set_yticks([90, 180, 270, 360, 450], ["E", "S", "W", "N", "E"])
            ax.set_ylim(90, 450)
            ax.set_title("Wind direction (circular mean, from)")
        else:
            g = f.groupby(key)[c]
            m = g.mean().reindex(xs)
            if c not in ZERO_HEAVY:  # an IQR band is meaningless when most hours are 0
                q = g.quantile([0.25, 0.75]).unstack().reindex(xs)
                ax.fill_between(xs, q[0.25], q[0.75], color=BLUE, alpha=0.18, linewidth=0)
            ax.plot(xs, m.values, color=BLUE, marker="o", markersize=4)
            ax.set_title(LABELS[c] + (" (mean only)" if c in ZERO_HEAVY else ""))
        ax.set_xlabel(xlabel)
        if xticklabels:
            ax.set_xticks(xs, xticklabels, rotation=0)
    return fig


def fig_monthly(f):
    return _profile(f, _local(f).month, list(range(1, 13)), "month (local)",
                    "Seasonality: monthly mean (line) and interquartile range (band)",
                    [m[0] for m in MONTHS])


def fig_diurnal(f):
    return _profile(f, _local(f).hour, list(range(24)), "hour of day (Karachi time)",
                    "Daily cycle: mean by local hour (line) and interquartile range (band)")


CORR_COLS = TARGETS[:-1] + ["pm2_5", "pm10", "omaq_aqi", "pressure_hpa", "cloud_pct", "wind_u", "wind_v"]


def fig_correlation(f):
    cols = [c for c in CORR_COLS if c in f.columns]
    cm = f[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(9.5, 8), constrained_layout=True)
    im = ax.imshow(cm.values, cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = cm.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, shrink=0.75, label="Spearman correlation")
    ax.set_title("Correlation between metrics and key drivers (Spearman, same hour)", loc="left")
    return fig, cm


MISSING_COLS = {"OpenWeather air AQI": "owa_aqi", "Open-Meteo AQ AQI": "omaq_aqi",
                "Open-Meteo temperature": "om_temperature_c", "Open-Meteo rain prob.": "om_rain_prob",
                "Open-Meteo UV": "om_uv_index", "OpenWeather current temp.": "ow_temperature_c",
                "AQICN station AQI": "aqicn_aqi"}


def fig_missing(raw, f):
    month = raw.index.tz_convert("UTC").tz_localize(None).to_period("M")
    m = pd.DataFrame({k: raw[v].isna().groupby(month).mean() * 100 for k, v in MISSING_COLS.items()}).T
    m.loc["Fused AQI (after D7/D8)"] = f["aqi"].isna().groupby(f.index.tz_convert("UTC").tz_localize(None).to_period("M")).mean() * 100
    m.loc["Fused rain prob. (after D7/D8)"] = (f["rain_prob"].isna()
                                               .groupby(f.index.tz_convert("UTC").tz_localize(None).to_period("M")).mean() * 100)
    fig, ax = plt.subplots(figsize=(15, 4.6), constrained_layout=True)
    im = ax.imshow(m.values, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
    ax.set_yticks(range(len(m)), m.index)
    ax.set_xticks(range(len(m.columns)), [p.strftime("%b %y") for p in m.columns], rotation=60, ha="right")
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m.values[i, j]
            if 0 < v < 100:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 50 else INK)
    fig.colorbar(im, ax=ax, label="% of hours missing", shrink=0.9)
    ax.set_title("Missing data by source and month (blank = complete, dark = fully missing; "
                 "live-only sources have no history)", loc="left")
    return fig, m


def fig_autocorrelation(f, max_lag=72):
    from statsmodels.tsa.stattools import acf

    fig, axes = _grid(title="Autocorrelation up to 72 h (dashed line = 24 h, the forecast horizon)")
    out = {}
    for ax, c in zip(axes, TARGETS):
        col, title = (("wind_u", "Wind (east–west component u)") if c == "wind_dir_deg" else (c, LABELS[c]))
        s = f[col].interpolate(limit_direction="both")
        r = acf(s, nlags=max_lag, fft=True)
        out[c] = {"lag1": float(r[1]), "lag24": float(r[24]), "lag48": float(r[48])}
        ax.bar(range(1, max_lag + 1), r[1:], color=BLUE, width=0.7)
        ax.axvline(24, color=INK, linestyle="--", linewidth=1)
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.set_ylim(min(-0.2, r.min() - 0.05), 1)
        ax.text(0.98, 0.95, f"r(24h) = {r[24]:.2f}", transform=ax.transAxes, ha="right", va="top", color=INK)
        ax.set_title(title)
        ax.set_xlabel("lag (hours)")
    return fig, out


def fig_aqi_sources(raw):
    daily = raw[["owa_aqi", "omaq_aqi"]].resample("D").mean()
    fig, ax = plt.subplots(figsize=(15, 4.6), constrained_layout=True)
    ax.plot(daily.index, daily["owa_aqi"], color=BLUE, linewidth=1.6, label="OpenWeather air (primary)")
    ax.plot(daily.index, daily["omaq_aqi"], color=ORANGE, linewidth=1.6, label="Open-Meteo AQ (fallback, kept as feature)")
    st = raw["aqicn_aqi"].dropna()
    if len(st):
        ax.scatter(st.index, st.values, s=60, color=AQUA, edgecolor="white", linewidth=2, zorder=5,
                   label=f"AQICN station (live only, n={len(st)})")
    for col, color in (("owa_aqi", BLUE), ("omaq_aqi", ORANGE)):
        last = daily[col].dropna()
        ax.annotate(f"{last.iloc[-1]:.0f}", (last.index[-1], last.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", color=INK, va="center", fontsize=8)
    ax.set_ylabel("daily mean AQI (US EPA)")
    ax.set_title("The AQI sources disagree, and the gap changes with the season", loc="left")
    ax.legend(loc="upper right")
    return fig


def fig_wind_rose(f):
    local = _local(f)
    seasons = {"Winter (Dec–Feb)": local.month.isin([12, 1, 2]), "Monsoon (Jun–Sep)": local.month.isin([6, 7, 8, 9])}
    bins = np.deg2rad(np.arange(0, 361, 22.5))
    fig, ax = plt.subplots(figsize=(6.5, 6.5), subplot_kw={"projection": "polar"}, constrained_layout=True)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    for (name, mask), color in zip(seasons.items(), (BLUE, ORANGE)):
        d = np.deg2rad(f.loc[mask, "wind_dir_deg"].dropna())
        h, _ = np.histogram(d, bins=bins)
        h = np.append(h / h.sum() * 100, h[0] / h.sum() * 100)
        ax.plot(bins, h, color=color, label=name)
        ax.fill(bins, h, color=color, alpha=0.12)
    ax.set_xticks(np.deg2rad(np.arange(0, 360, 45)), ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    ax.set_title("Wind direction (from), % of hours", loc="left", pad=18)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.1, -0.12))
    ax.tick_params(colors=INK2)
    return fig


NWP_TARGETS = ["temperature_c", "humidity_pct", "wind_speed_ms", "wind_dir_deg", "precip_mm"]


def _rmse(err):
    return float(np.sqrt(np.nanmean(np.square(err))))


def nwp_vs_persistence(f):
    """24 h-ahead RMSE of the raw day-ahead NWP forecast vs persistence, on the same hours.

    `nwp24_<m>` at origin t is the forecast for t+24 published by t (D14), so both forecasts
    are scored against the value observed at t+24.
    """
    out = {}
    for c in NWP_TARGETS:
        y = f[c].shift(-24)
        d = pd.DataFrame({"y": y, "pers": f[c], "nwp": f[f"nwp24_{c}"]}).dropna()
        if c == "wind_dir_deg":
            e_p, e_n = ((d["pers"] - d["y"] + 180) % 360 - 180), ((d["nwp"] - d["y"] + 180) % 360 - 180)
        else:
            e_p, e_n = d["pers"] - d["y"], d["nwp"] - d["y"]
        rp, rn = _rmse(e_p), _rmse(e_n)
        out[c] = {"rmse_persistence": rp, "rmse_nwp": rn, "skill_vs_persistence": 1 - rn / rp,
                  "nwp_bias": float(np.mean(e_n)) if c != "wind_dir_deg" else None, "hours": int(len(d))}
    return out


def fig_nwp(f, scores, days=10):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 4.8), constrained_layout=True,
                                  gridspec_kw={"width_ratios": [1, 2.1]})
    names = [LABELS[c].split(" (")[0] for c in NWP_TARGETS]
    skill = [scores[c]["skill_vs_persistence"] * 100 for c in NWP_TARGETS]
    ypos = np.arange(len(names))[::-1]
    ax.barh(ypos, skill, height=0.26, color=BLUE)
    ax.axvline(0, color=AXIS, linewidth=1)
    for y, v in zip(ypos, skill):
        ax.text(v + (1.5 if v >= 0 else -1.5), y, f"{v:+.0f}%", va="center", ha="left" if v >= 0 else "right",
                color=INK, fontsize=8)
    ax.set_yticks(ypos, names)
    ax.grid(axis="y", visible=False)
    lo, hi = min(0, min(skill)), max(0, max(skill))
    ax.set_xlim(lo - 12 if lo < 0 else 0, hi + 14)
    ax.set_xlabel("RMSE reduction vs persistence (%)")
    ax.set_title("Raw day-ahead forecast vs 'same as 24 h ago'", loc="left")

    # the last `days` days of temperature at VALID time: observed, NWP issued 24 h earlier, persistence
    end = f.index.max()
    w = f.loc[end - pd.Timedelta(days=days):]
    valid = w.index + pd.Timedelta(hours=24)
    obs = f["temperature_c"].reindex(valid)
    local = valid.tz_convert(settings.tz).tz_localize(None)
    ax2.plot(local, w["temperature_c"].values, color=ORANGE, linewidth=1.4, label="persistence (value 24 h before)")
    ax2.plot(local, w["nwp24_temperature_c"].values, color=BLUE, linewidth=2, label="day-ahead forecast (issued 24 h before)")
    ax2.plot(local, obs.values, color=INK, linewidth=1.2, label="observed")
    ax2.set_ylabel("temperature (°C)")
    ax2.legend(loc="upper left", ncols=3)
    ax2.set_title(f"Temperature, last {days} days (Karachi time): the forecast leads, persistence lags a day",
                  loc="left")
    return fig


# ----------------------------------------------------------------------------- numbers
def persistence_baseline(f):
    """Skill of the 24h persistence forecast (value 24h ago) on the full history."""
    rows = {}
    for c in TARGETS:
        d = pd.DataFrame({"y": f[c], "yhat": f[c].shift(24)}).dropna()
        if c == "wind_dir_deg":
            err = (d["yhat"] - d["y"] + 180) % 360 - 180  # circular error
            rows[c] = {"rmse": float(np.sqrt((err**2).mean())), "mae": float(err.abs().mean()), "r2": None}
            continue
        err = d["yhat"] - d["y"]
        ss_res, ss_tot = (err**2).sum(), ((d["y"] - d["y"].mean()) ** 2).sum()
        rows[c] = {"rmse": float(np.sqrt((err**2).mean())), "mae": float(err.abs().mean()),
                   "r2": float(1 - ss_res / ss_tot)}
    return rows


def summary(f, raw, cm, acf_vals, missing, nwp=None):
    local = _local(f)
    out = {"rows": int(len(f)), "start": str(f.index.min()), "end": str(f.index.max()), "metrics": {}}
    for c in TARGETS:
        s = f[c]
        if c == "wind_dir_deg":
            g = f.groupby(local.month)[["wind_u", "wind_v"]].mean()
            dom = np.degrees(np.arctan2(-f["wind_u"].mean(), -f["wind_v"].mean())) % 360
            out["metrics"][c] = {"prevailing_from_deg": float(dom), "acf": acf_vals[c]}
            continue
        mon, hr = s.groupby(local.month).mean(), s.groupby(local.hour).mean()
        out["metrics"][c] = {
            "mean": float(s.mean()), "std": float(s.std()), "min": float(s.min()), "max": float(s.max()),
            "p05": float(s.quantile(0.05)), "p95": float(s.quantile(0.95)),
            "zero_share": float((s == 0).mean()),
            "peak_month": MONTHS[int(mon.idxmax()) - 1], "low_month": MONTHS[int(mon.idxmin()) - 1],
            "peak_hour_local": int(hr.idxmax()), "low_hour_local": int(hr.idxmin()),
            "monthly_mean_range": [float(mon.min()), float(mon.max())],
            "acf": acf_vals[c],
        }
    out["persistence_24h"] = persistence_baseline(f)
    pairs = cm.where(np.triu(np.ones(cm.shape, dtype=bool), 1)).stack().sort_values(key=abs, ascending=False)
    out["top_correlations"] = [[a, b, round(float(v), 2)] for (a, b), v in pairs.head(10).items()]
    out["missing_pct_overall"] = {k: float(raw[v].isna().mean() * 100) for k, v in MISSING_COLS.items()}
    if nwp is not None:
        out["nwp_vs_persistence"] = nwp
    return out


def run_all(f, raw, out_dir=FIG_DIR):
    """Make every figure and the summary JSON. Returns (paths, summary)."""
    _style()
    paths = {}
    paths["distributions"] = _save(fig_distributions(f), "distributions", out_dir)
    paths["seasonality_monthly"] = _save(fig_monthly(f), "seasonality_monthly", out_dir)
    paths["diurnal_cycle"] = _save(fig_diurnal(f), "diurnal_cycle", out_dir)
    fig, cm = fig_correlation(f)
    paths["correlation"] = _save(fig, "correlation", out_dir)
    fig, missing = fig_missing(raw, f)
    paths["missing_data"] = _save(fig, "missing_data", out_dir)
    fig, acf_vals = fig_autocorrelation(f)
    paths["autocorrelation"] = _save(fig, "autocorrelation", out_dir)
    paths["aqi_sources"] = _save(fig_aqi_sources(raw), "aqi_sources", out_dir)
    paths["wind_rose"] = _save(fig_wind_rose(f), "wind_rose", out_dir)
    nwp = nwp_vs_persistence(f)
    paths["nwp_vs_persistence"] = _save(fig_nwp(f, nwp), "nwp_vs_persistence", out_dir)
    s = summary(f, raw, cm, acf_vals, missing, nwp)
    (Path(out_dir) / "eda_summary.json").write_text(json.dumps(s, indent=2))
    return paths, s
