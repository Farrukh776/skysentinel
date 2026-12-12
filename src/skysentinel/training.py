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
# Champion/challenger hysteresis (D19): a challenger must beat the champion's RMSE by this fraction,
# so noise-level gains (0.1-0.4 %) don't register a new version every day or flip model families...
MIN_IMPROVEMENT = 0.01
# ...but a champion whose served fit is this much staler than the challenger's is refreshed anyway,
# so the kept model keeps up with new data (seasonal regimes, D12).
MAX_CHAMPION_LAG_DAYS = 30


# ----------------------------------------------------------------------------- forecaster bundle
class Forecaster:
    """The deployable bundle: one chosen component per target, plus its metrics.

    - components      : what is SERVED (the chosen configuration refit on all labelled data, D15)
    - eval_components : the same configuration fitted on the training split only; used for the
                        honest test scores, champion/challenger and out-of-sample hindcasts
    """

    def __init__(self, components: dict, metrics: dict, meta: dict, eval_components: dict | None = None):
        self.components = components  # MODEL_TARGETS -> Component
        self.metrics = metrics          # MODEL_TARGETS -> metric dict
        self.meta = meta
        self.eval_components = eval_components if eval_components is not None else dict(components)

    def evaluation_view(self) -> "Forecaster":
        """The holdout-fitted twin (for scoring on data the served models have seen)."""
        return Forecaster(self.eval_components, self.metrics, self.meta)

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


def score_all(t, preds: dict, frame: pd.DataFrame) -> tuple[dict, int]:
    """Metrics for every candidate on the same rows (where all of them have a prediction)."""
    y = M._y(frame, t)
    mask = _common_mask(y, preds.values())
    scores = {name: M.evaluate(t, y[mask], p[mask]) for name, p in preds.items()}
    base = scores["persistence"]["rmse"]
    for s in scores.values():
        s["skill_vs_persistence"] = 1 - s["rmse"] / base if base else None
    return scores, int(mask.sum())


def train_and_select(df: pd.DataFrame, val_days=150, test_days=30, use_lstm=True, use_sarimax=True):
    """Fit every candidate on train, pick the lowest validation RMSE per target, and report
    every candidate on the untouched test period (which never influences any choice)."""
    train, val, test, val_start = M.time_split(df, val_days, test_days)
    log.info("train %s .. %s (%d) | val %s .. %s (%d) | test %s .. %s (%d)", train.index.min(), train.index.max(),
             len(train), val.index.min(), val.index.max(), len(val), test.index.min(), test.index.max(), len(test))
    lstm = None
    if use_lstm:
        t0 = time.time()
        lstm = M.LSTMNet().fit(train)
        log.info("LSTM trained in %.0fs", time.time() - t0)
    results, chosen, fitted = {}, {}, {}
    for t in M.MODEL_TARGETS:
        cands = [c for c in candidates(t, lstm) if use_sarimax or c.kind != "sarimax"]
        p_val, p_test = {}, {}
        for c in cands:
            t0 = time.time()
            c.fit(train)
            p_val[c.describe()] = c.predict(df, val.index)
            if len(test):
                p_test[c.describe()] = c.predict(df, test.index)
            log.info("  %-14s %-28s fit+predict %.1fs", t, c.describe(), time.time() - t0)
        scores, n_val = score_all(t, p_val, val)
        best = min(scores, key=lambda n: scores[n]["rmse"])
        test_scores, n_test = score_all(t, p_test, test) if len(test) else ({}, 0)
        results[t] = {"scores": scores, "test_scores": test_scores, "best": best,
                      "val_rows": n_val, "test_rows": n_test}
        chosen[t] = next(c for c in cands if c.describe() == best)
        fitted[t] = cands
        tb = test_scores.get(best, {})
        log.info("%s -> best %s | val rmse %.3f (persistence %.3f) | test rmse %s", t, best, scores[best]["rmse"],
                 scores["persistence"]["rmse"], f"{tb['rmse']:.3f}" if tb else "n/a")
    from .features import FEATURE_VERSION

    meta = {"feature_version": FEATURE_VERSION,
            "train_start": str(train.index.min()), "train_end": str(train.index.max()),
            "val_start": str(val_start), "val_end": str(val.index.max()),
            "test_start": str(test.index.min()) if len(test) else None,
            "test_end": str(test.index.max()) if len(test) else None,
            "val_days": val_days, "test_days": test_days, "lstm_epochs": len(lstm.history) if lstm else 0}
    fc = Forecaster(chosen, {t: _deployed_metrics(results[t]) for t in M.MODEL_TARGETS}, meta)
    return fc, results, fitted, val, test


def _deployed_metrics(r: dict) -> dict:
    """Reported metrics of a chosen model: TEST scores (honest), with its validation RMSE kept."""
    best = r["best"]
    out = dict(r["test_scores"].get(best) or r["scores"][best])
    out |= {"model": best, "val_rmse": r["scores"][best]["rmse"],
            "scored_on": "test" if r["test_scores"] else "validation"}
    return out


def refit_for_deployment(fc: Forecaster, df: pd.DataFrame) -> Forecaster:
    """Refit each chosen configuration on ALL labelled rows (train + validation + test) for serving.

    Model choice and reported scores come from the holdout fits (kept as eval_components). Without
    this refit the served models would never learn from the last val+test months, and a drift-
    triggered retrain could not adapt to recent conditions.
    """
    labelled = df[df["target_aqi"].notna()]
    lstm = M.LSTMNet().fit(labelled) if any(isinstance(c, M.LSTMComponent) for c in fc.components.values()) else None
    served = {}
    for t, comp in fc.components.items():
        served[t] = _clone(comp, lstm).fit(labelled)
    log.info("refit %d chosen models on all labelled data (until %s)", len(served), labelled.index.max())
    return Forecaster(served, fc.metrics, fc.meta | {"served_fit_until": str(labelled.index.max())},
                      eval_components=dict(fc.components))


def _clone(comp: M.Component, lstm: M.LSTMNet | None) -> M.Component:
    """An untrained copy of a component with the same settings."""
    if isinstance(comp, M.Sklearn):
        return M.Sklearn(comp.target, comp.kind, comp.train_start)
    if isinstance(comp, M.Sarimax):
        return M.Sarimax(comp.target, comp.fit_days)
    if isinstance(comp, M.LSTMComponent):
        return M.LSTMComponent(comp.target, lstm)
    return M.Persistence(comp.target)


def seasonal_backtest(df: pd.DataFrame, fc: Forecaster, start="2025-12-01", end="2026-02-28",
                      min_train_days: int = 90) -> dict:
    """Re-train each deployed model type on data before `start` and score it on [start, end]
    against persistence. Answers: how good is this model in the smog season, which the rolling
    validation/test windows (summer-autumn) do not cover? (D15)"""
    start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23)
    train = df.loc[: start - pd.Timedelta(hours=M.HORIZON_H + 1)]
    fold = df.loc[start:end]
    fold = fold[fold["target_aqi"].notna()]
    if len(fold) < MIN_COMPARE_ROWS or len(train) < 24 * min_train_days:
        return {}
    lstm = (M.LSTMNet().fit(train) if any(isinstance(c, M.LSTMComponent) for c in fc.components.values())
            else None)
    out = {"period": f"{start.date()} .. {end.date()}", "train_end": str(train.index.max()), "metrics": {},
           "aqi_variants": {}}
    for t, comp in fc.components.items():
        model, base = _clone(comp, lstm).fit(train), M.Persistence(t).fit(train)
        preds = {comp.describe(): model.predict(df, fold.index), "persistence": base.predict(df, fold.index)}
        if t == "aqi":  # does the deployed variant's training window matter in winter? score both
            for v in (M.Sklearn("aqi", "rf"), M.Sklearn("aqi", "rf_recent", AQI_RECENT_START)):
                if v.describe() not in preds:
                    preds[v.describe()] = v.fit(train).predict(df, fold.index)
        scores, n = score_all(t, preds, fold)
        if t == "aqi":
            out["aqi_variants"] = {k: {"rmse": s["rmse"], "skill_vs_persistence": s["skill_vs_persistence"]}
                                   for k, s in scores.items()}
        out["metrics"][M.metric_name(t)] = {"model": comp.describe(), "rows": n, **scores[comp.describe()],
                                            "persistence_rmse": scores["persistence"]["rmse"]}
        log.info("winter backtest %-14s %-26s rmse %.3f vs persistence %.3f (skill %+.0f%%)", t, comp.describe(),
                 scores[comp.describe()]["rmse"], scores["persistence"]["rmse"],
                 100 * scores[comp.describe()]["skill_vs_persistence"])
    return out


def challenger_wins(new_rmse: float, old_rmse: float, lag_days: float | None) -> str | None:
    """Why the challenger replaces the champion, or None to keep the champion (D19)."""
    if new_rmse < old_rmse * (1 - MIN_IMPROVEMENT):
        return f">= {MIN_IMPROVEMENT:.0%} better"
    if lag_days is not None and lag_days > MAX_CHAMPION_LAG_DAYS and new_rmse <= old_rmse * (1 + MIN_IMPROVEMENT):
        return f"champion {lag_days:.0f} days stale, challenger within {MIN_IMPROVEMENT:.0%}"
    return None


def _served_lag_days(new_c, old_c) -> float | None:
    """How many days more recent the challenger's served fit is (None if either is unknown)."""
    a, b = getattr(new_c, "trained_until", None), getattr(old_c, "trained_until", None)
    if a is None or b is None:
        return None
    return (pd.Timestamp(a) - pd.Timestamp(b)) / pd.Timedelta(days=1)


def champion_challenger(challenger: Forecaster, champion: Forecaster | None, df, val):
    """Per target, compare champion and challenger on the same recent validation rows. The
    challenger wins if it is >= MIN_IMPROVEMENT better, or within that margin when the champion's
    served fit is more than MAX_CHAMPION_LAG_DAYS staler (D19).

    Rows are restricted to origins after the champion's own training data (+24 h), so the
    champion is never scored on data it was trained on.
    """
    if champion is None:
        return challenger, {t: "new (no champion)" for t in M.MODEL_TARGETS}, True
    old_v, new_v = champion.meta.get("feature_version"), challenger.meta.get("feature_version")
    if old_v != new_v:  # different feature definitions: scores are not comparable (D15)
        why = f"replaced: feature version changed ({old_v or 'unversioned'} -> {new_v})"
        return challenger, {t: why for t in M.MODEL_TARGETS}, True
    if not hasattr(champion, "eval_components"):  # pre-refit bundle: serves holdout-only fits
        why = "replaced: champion predates refit-on-all-data serving"
        return challenger, {t: why for t in M.MODEL_TARGETS}, True
    # compare the HOLDOUT fits (never the served refits, which may have seen the validation rows)
    old_eval = getattr(champion, "eval_components", champion.components)
    comps, evals, metrics, decisions, changed = {}, {}, {}, {}, False

    def take_new(t, why):
        comps[t], evals[t], metrics[t], decisions[t] = (challenger.components[t], challenger.eval_components[t],
                                                        challenger.metrics[t], why)

    for t in M.MODEL_TARGETS:
        new_c, old_c = challenger.eval_components[t], old_eval.get(t)
        if old_c is None:
            take_new(t, "new target")
            changed = True
            continue
        cutoff = pd.Timestamp(old_c.trained_until) + pd.Timedelta(hours=M.HORIZON_H)
        idx = val.index[val.index > cutoff]
        if len(idx) < MIN_COMPARE_ROWS:
            take_new(t, f"replaced: only {len(idx)} comparable rows")
            changed = True
            continue
        y = M._y(val.loc[idx], t)
        p_new, p_old = new_c.predict(df, idx), old_c.predict(df, idx)
        m = _common_mask(y, [p_new, p_old])
        s_new, s_old = M.evaluate(t, y[m], p_new[m]), M.evaluate(t, y[m], p_old[m])
        score = f"{new_c.describe()} {s_new['rmse']:.3f} vs {old_c.describe()} {s_old['rmse']:.3f}"
        lag = _served_lag_days(challenger.components[t], champion.components[t])
        why = challenger_wins(s_new["rmse"], s_old["rmse"], lag)
        if why:
            take_new(t, f"replaced: {score} ({why})")
            changed = True
        else:
            comps[t], evals[t] = champion.components[t], old_c
            metrics[t] = champion.metrics[t] | {"recheck_rmse": s_old["rmse"]}
            decisions[t] = f"kept: {score} (challenger not >= {MIN_IMPROVEMENT:.0%} better)"
    merged = Forecaster(comps, metrics, challenger.meta | {"decisions": decisions}, eval_components=evals)
    return merged, decisions, changed


def rescore_on_test(fc: Forecaster, df: pd.DataFrame, test: pd.DataFrame) -> Forecaster:
    """Report every DEPLOYED model (new or kept) on the untouched test rows, with persistence skill
    on the same rows. Kept champions were trained before the test period, so this stays honest."""
    if not len(test):
        return fc
    for t, comp in fc.eval_components.items():  # holdout fits: the served refits have seen the test rows
        if pd.Timestamp(comp.trained_until) + pd.Timedelta(hours=M.HORIZON_H) >= test.index.min():
            continue  # would be scored on data it trained on: keep its earlier metrics
        scores, n = score_all(t, {"deployed": comp.predict(df, test.index),
                                  "persistence": M.Persistence(t).predict(df, test.index)}, test)
        fc.metrics[t] = scores["deployed"] | {"model": comp.describe(), "scored_on": "test", "test_rows": n,
                                              "val_rmse": fc.metrics[t].get("val_rmse", fc.metrics[t].get("recheck_rmse"))}
    return fc


# ----------------------------------------------------------------------------- registry
def registry_metrics(fc: Forecaster) -> dict:
    """Flat numeric metrics for the Hopsworks Model Registry."""
    out = {}
    for t, m in fc.metrics.items():
        name = M.metric_name(t)
        for k in ("rmse", "mae", "r2", "skill_vs_persistence", "val_rmse"):  # test scores + val RMSE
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
def write_report(results: dict, fc: Forecaster, decisions: dict, winter: dict | None = None, out_dir=REPORT_DIR):
    """metrics.json (everything), comparison.csv (every model x metric x split) and the skill figure
    (TEST split: the period no choice was made on)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {"meta": fc.meta, "decisions": decisions,
           "deployed": {M.metric_name(t): {"model": c.describe(), **fc.metrics[t]} for t, c in fc.components.items()},
           "candidates": {M.metric_name(t): r for t, r in results.items()},
           "winter_backtest": winter or {}}
    (out_dir / "metrics.json").write_text(json.dumps(rep, indent=2, default=str))
    rows = []
    for t, r in results.items():
        for split, scores in (("validation", r["scores"]), ("test", r["test_scores"])):
            for name, s in scores.items():
                rows.append({"split": split, "metric": M.metric_name(t), "model": name,
                             **{k: s.get(k) for k in ("rmse", "mae", "r2", "skill_vs_persistence")},
                             "selected": name == r["best"]})
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "comparison.csv", index=False)
    split = "test" if (table["split"] == "test").any() else "validation"
    _skill_figure(table[table["split"] == split], out_dir / "model_comparison.png", split, fc.meta)
    return table


def _skill_figure(table: pd.DataFrame, path: Path, split="test", meta=None):
    from . import eda

    eda._style()
    import matplotlib.pyplot as plt

    families = ["persistence", "ridge", "rf", "sarimax", "lstm"]
    tab = table.copy()
    tab["family"] = tab["model"].str.replace("_recent", "").str.split(" ").str[0]
    tab["best"] = tab["selected"]
    # one cell per family: the selected variant if this family won, else its better variant
    tab = tab.sort_values(["best", "skill_vs_persistence"], ascending=False)
    piv = tab.groupby(["metric", "family"])["skill_vs_persistence"].first().unstack().reindex(columns=families)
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
    period = ""
    if meta and meta.get(f"{split}_start"):
        period = f", {str(meta[f'{split}_start'])[:10]} – {str(meta[f'{split}_end'])[:10]}"
    ax.set_title(f"{split.capitalize()} skill over the 24 h persistence baseline{period} "
                 "(★ = chosen on validation)", loc="left")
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
