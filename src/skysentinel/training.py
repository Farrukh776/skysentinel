"""Training pipeline: fit every model family, select per target, champion/challenger, registry, SHAP."""
from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import models as M
from .config import ROOT, TARGETS

log = logging.getLogger(__name__)

REGISTRY_NAME = "skysentinel_forecaster"
ARTIFACTS = ROOT / "artifacts" / "model"
REPORT_DIR = ROOT / "app" / "assets" / "training"
SHAP_DIR = ROOT / "app" / "assets" / "shap"
AQI_RECENT_START = "2025-04-01"  # after the 2024-25 winter regime (D12)
MIN_COMPARE_ROWS = 24 * 7


# ----------------------------------------------------------------------------- forecaster bundle
class Forecaster:
    """The deployable bundle: one chosen component per target, plus its validation metrics."""

    def __init__(self, components: dict, metrics: dict, meta: dict):
        self.components = components  # MODEL_TARGETS -> Component
        self.metrics = metrics          # MODEL_TARGETS -> metric dict
        self.meta = meta

    def predict_frame(self, df: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
        """Forecasts for origin + 24 h, one column per forecast metric (config.TARGETS)."""
        out = pd.DataFrame(index=idx)
        for t, comp in self.components.items():
            p = comp.predict(df, idx)
            if t == "wind_vec":
                out["wind_dir_deg"] = M.wind_dir_from_uv(p[:, 0], p[:, 1])
                out.loc[np.isnan(p).any(axis=1), "wind_dir_deg"] = np.nan
            else:
                out[t] = p
        return out[TARGETS]

    def predict_latest(self, df: pd.DataFrame) -> dict:
        origin = df.index.max()
        row = self.predict_frame(df, pd.DatetimeIndex([origin], name="timestamp")).iloc[0]
        return {"origin": origin, "forecast_for": origin + pd.Timedelta(hours=M.HORIZON_H),
                "values": {k: (None if pd.isna(v) else float(v)) for k, v in row.items()},
                "models": {M.metric_name(t): c.describe() for t, c in self.components.items()}}

    def save(self, path: Path):
        import joblib

        path = Path(path)
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)
        joblib.dump(self, path / "forecaster.joblib", compress=3)
        (path / "metrics.json").write_text(json.dumps({"metrics": self.metrics, "meta": self.meta},
                                                      indent=2, default=str))
        return path

    @staticmethod
    def load(path: Path) -> "Forecaster":
        import joblib

        return joblib.load(Path(path) / "forecaster.joblib")


# ----------------------------------------------------------------------------- training
def candidates(target: str, lstm: M.LSTMNet | None) -> list[M.Component]:
    c = [M.Persistence(target), M.Sklearn(target, "ridge"), M.Sklearn(target, "rf"), M.Sarimax(target)]
    if target == "aqi":
        c += [M.Sklearn(target, "ridge_recent", AQI_RECENT_START), M.Sklearn(target, "rf_recent", AQI_RECENT_START)]
    if lstm is not None:
        c.append(M.LSTMComponent(target, lstm))
    return c


def _common_mask(y, preds):
    m = ~np.isnan(y).reshape(len(y), -1).any(axis=1)
    for p in preds:
        m &= ~np.isnan(p).reshape(len(p), -1).any(axis=1)
    return m


def train_and_select(df: pd.DataFrame, val_days=150, use_lstm=True, use_sarimax=True):
    """Fit every candidate on train, score on validation, pick the lowest RMSE per target."""
    train, val, val_start = M.time_split(df, val_days)
    log.info("train %s .. %s (%d rows) | val %s .. %s (%d rows)", train.index.min(), train.index.max(),
             len(train), val.index.min(), val.index.max(), len(val))
    lstm = None
    if use_lstm:
        t0 = time.time()
        lstm = M.LSTMNet().fit(train)
        log.info("LSTM trained in %.0fs", time.time() - t0)
    results, chosen, fitted = {}, {}, {}
    for t in M.MODEL_TARGETS:
        cands = [c for c in candidates(t, lstm) if use_sarimax or c.kind != "sarimax"]
        preds = {}
        for c in cands:
            t0 = time.time()
            c.fit(train)
            preds[c.describe()] = c.predict(df, val.index)
            log.info("  %-14s %-28s fit+predict %.1fs", t, c.describe(), time.time() - t0)
        y = M._y(val, t)
        mask = _common_mask(y, preds.values())
        scores = {name: M.evaluate(t, y[mask], p[mask]) for name, p in preds.items()}
        best = min(scores, key=lambda n: scores[n]["rmse"])
        base = scores["persistence"]["rmse"]
        for s in scores.values():
            s["skill_vs_persistence"] = 1 - s["rmse"] / base if base else None
        results[t] = {"scores": scores, "best": best, "val_rows": int(mask.sum())}
        chosen[t] = next(c for c in cands if c.describe() == best)
        fitted[t] = cands
        log.info("%s -> best %s (rmse %.3f vs persistence %.3f)", t, best, scores[best]["rmse"], base)
    meta = {"val_start": str(val_start), "val_end": str(val.index.max()), "train_start": str(train.index.min()),
            "train_end": str(train.index.max()), "val_days": val_days, "lstm_epochs": len(lstm.history) if lstm else 0}
    fc = Forecaster(chosen, {t: results[t]["scores"][results[t]["best"]] | {"model": results[t]["best"]}
                             for t in M.MODEL_TARGETS}, meta)
    return fc, results, fitted, val


def champion_challenger(challenger: Forecaster, champion: Forecaster | None, df, val):
    """Per target, keep whichever model scores better on the same recent validation rows.

    Rows are restricted to origins after the champion's own training data (+24 h), so the
    champion is never scored on data it was trained on.
    """
    if champion is None:
        return challenger, {t: "new (no champion)" for t in M.MODEL_TARGETS}, True
    comps, metrics, decisions, changed = {}, {}, {}, False
    for t in M.MODEL_TARGETS:
        new_c = challenger.components[t]
        old_c = champion.components.get(t)
        if old_c is None:
            comps[t], metrics[t], decisions[t], changed = new_c, challenger.metrics[t], "new target", True
            continue
        cutoff = pd.Timestamp(old_c.trained_until) + pd.Timedelta(hours=M.HORIZON_H)
        idx = val.index[val.index > cutoff]
        if len(idx) < MIN_COMPARE_ROWS:
            comps[t], metrics[t] = new_c, challenger.metrics[t]
            decisions[t], changed = f"replaced: only {len(idx)} comparable rows", True
            continue
        y = M._y(val.loc[idx], t)
        p_new, p_old = new_c.predict(df, idx), old_c.predict(df, idx)
        m = _common_mask(y, [p_new, p_old])
        s_new, s_old = M.evaluate(t, y[m], p_new[m]), M.evaluate(t, y[m], p_old[m])
        if s_new["rmse"] < s_old["rmse"]:
            comps[t], metrics[t], changed = new_c, challenger.metrics[t], True
            decisions[t] = f"replaced: {new_c.describe()} {s_new['rmse']:.3f} < {old_c.describe()} {s_old['rmse']:.3f}"
        else:
            comps[t] = old_c
            metrics[t] = champion.metrics[t] | {"recheck_rmse": s_old["rmse"]}
            decisions[t] = f"kept: {old_c.describe()} {s_old['rmse']:.3f} <= {new_c.describe()} {s_new['rmse']:.3f}"
    merged = Forecaster(comps, metrics, challenger.meta | {"decisions": decisions})
    return merged, decisions, changed


# ----------------------------------------------------------------------------- registry
def registry_metrics(fc: Forecaster) -> dict:
    """Flat numeric metrics for the Hopsworks Model Registry."""
    out = {}
    for t, m in fc.metrics.items():
        name = M.metric_name(t)
        for k in ("rmse", "mae", "r2", "skill_vs_persistence"):
            if m.get(k) is not None:
                out[f"{name}_{k}"] = round(float(m[k]), 5)
    return out


def load_champion(mr):
    try:
        ms = mr.get_models(REGISTRY_NAME)
    except Exception as e:  # nothing registered yet
        log.info("no champion in registry (%s)", type(e).__name__)
        return None, None
    if not ms:
        return None, None
    m = max(ms, key=lambda x: x.version)
    path = m.download()
    log.info("champion: %s v%d", REGISTRY_NAME, m.version)
    return Forecaster.load(path), m.version


def register(mr, fc: Forecaster, path: Path):
    desc = "; ".join(f"{M.metric_name(t)}={c.describe()}" for t, c in fc.components.items())
    model = mr.python.create_model(name=REGISTRY_NAME, metrics=registry_metrics(fc),
                                   description=f"SkySentinel 24h forecaster ({desc})"[:2000])
    model.save(str(path))
    log.info("registered %s v%s", REGISTRY_NAME, model.version)
    return model.version


# ----------------------------------------------------------------------------- reports
def write_report(results: dict, fc: Forecaster, decisions: dict, out_dir=REPORT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {"meta": fc.meta, "decisions": decisions,
           "deployed": {M.metric_name(t): c.describe() for t, c in fc.components.items()},
           "validation": {M.metric_name(t): r for t, r in results.items()}}
    (out_dir / "metrics.json").write_text(json.dumps(rep, indent=2, default=str))
    rows = []
    for t, r in results.items():
        for name, s in r["scores"].items():
            rows.append({"metric": M.metric_name(t), "model": name, **{k: s.get(k) for k in
                         ("rmse", "mae", "r2", "skill_vs_persistence")}, "best": name == r["best"]})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "comparison.csv", index=False)
    _skill_figure(table, out_dir / "model_comparison.png")
    return table


def _skill_figure(table: pd.DataFrame, path: Path):
    from . import eda

    eda._style()
    import matplotlib.pyplot as plt

    families = ["persistence", "ridge", "rf", "sarimax", "lstm"]
    tab = table.copy()
    tab["family"] = tab["model"].str.replace("_recent", "").str.split(" ").str[0]
    # best variant per family (e.g. rf vs rf_recent for AQI)
    piv = tab.groupby(["metric", "family"])["skill_vs_persistence"].max().unstack().reindex(columns=families)
    piv = piv.reindex([M.metric_name(t) for t in M.MODEL_TARGETS])
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    lim = 0.6
    im = ax.imshow(piv.values.astype(float), cmap=eda.DIV.reversed(), vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(families)), families)
    ax.set_yticks(range(len(piv)), piv.index)
    ax.grid(False)
    best = tab[tab["best"]].assign(family=lambda d: d["family"])
    for i, metric in enumerate(piv.index):
        for j, fam in enumerate(families):
            v = piv.loc[metric, fam]
            if pd.isna(v):
                continue
            is_best = ((best["metric"] == metric) & (best["family"] == fam)).any()
            ax.text(j, i, f"{v:+.0%}" + (" ★" if is_best else ""), ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.4 else eda.INK, fontweight="bold" if is_best else "normal")
    fig.colorbar(im, ax=ax, label="RMSE skill vs persistence (higher = better)", shrink=0.85)
    ax.set_title("Validation skill over the 24 h persistence baseline (★ = deployed)", loc="left")
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- SHAP
def explain(fc: Forecaster, fitted: dict, val: pd.DataFrame, n=400, out_dir=SHAP_DIR):
    """Mean |SHAP| per feature for each target's best scikit-learn model (deployed one if it is
    scikit-learn, else that target's Random Forest), on a sample of validation rows."""
    import shap

    from . import eda

    eda._style()
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for t in M.MODEL_TARGETS:
        dep = fc.components[t]
        comp = dep if isinstance(dep, M.Sklearn) else next(c for c in fitted[t] if c.kind == "rf")
        X = val[comp.features].dropna()
        X = X.iloc[np.linspace(0, len(X) - 1, min(n, len(X))).astype(int)]
        if comp.kind.startswith("rf"):
            sv = shap.TreeExplainer(comp.model).shap_values(X.to_numpy(), check_additivity=False)
        else:
            scaler, ridge = comp.model[0], comp.model[-1]
            Xs = scaler.transform(X.to_numpy())
            sv = shap.LinearExplainer(ridge, Xs).shap_values(Xs)
        sv = np.asarray(sv)
        if sv.ndim == 3:  # multi-output (wind vector): average magnitude over outputs
            sv = np.abs(sv).mean(axis=0 if sv.shape[0] == 2 else -1)
        imp = pd.Series(np.abs(sv).mean(axis=0), index=comp.features).sort_values(ascending=False)
        name = M.metric_name(t)
        summary[name] = {"model": comp.describe(), "deployed": comp is dep,
                         "top_features": {k: round(float(v), 5) for k, v in imp.head(15).items()}}
        top = imp.head(15)[::-1]
        fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
        ax.barh(top.index, top.values, color=eda.BLUE, height=0.7)
        ax.set_xlabel("mean |SHAP value| (model scale" + (", log1p" if t in M.LOG_TARGETS else "") + ")")
        ax.set_title(f"{eda.LABELS[name]}: top features ({comp.describe()})", loc="left")
        ax.grid(axis="y", visible=False)
        fig.savefig(out_dir / f"shap_{name}.png", dpi=130)
        plt.close(fig)
        if t == "aqi":
            shap.summary_plot(sv, X, show=False, max_display=15, plot_size=(8, 6))
            plt.title("AQI: SHAP values per validation hour", loc="left")
            plt.savefig(out_dir / "shap_aqi_beeswarm.png", dpi=130, bbox_inches="tight")
            plt.close("all")
    (out_dir / "shap_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
