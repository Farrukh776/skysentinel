"""The agentic layer: four LangGraph nodes sharing one state (D16).

    START -> forecast -> alert -> (report, if daily or a new alert) -> drift -> END

- Forecast Agent : latest features + champion model -> 24 h forecast for every metric -> Forecast Ledger
- Alert Agent    : fixed hazard rules (alerts.py); an LLM words messages for 3 audiences (template fallback)
- Report Agent   : news-style report from forecast + alerts (LLM, template fallback); daily and after new alerts
- Drift Agent    : data drift (PSI/KS, seasonal reference) + model drift (ledger vs actuals); triggers training

State between runs lives in the Feature Store: the Forecast Ledger (for model drift), the alerts log
(to tell new alerts from ongoing ones) and the drift log (retrain cooldown).
"""
from __future__ import annotations

import json
import logging
import os
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, TypedDict

import numpy as np
import pandas as pd

from . import alerts as A
from . import drift as D
from .config import TARGETS, settings
from .llm import chat, parse_json
from .models import metric_name

log = logging.getLogger(__name__)
RETRAIN_COOLDOWN_H = 24
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


class AgentState(TypedDict, total=False):
    run_id: str
    mode: str                 # "hourly" or "daily"
    forecast: dict            # origin, forecast_for, values, models, model_version
    alerts: list[dict]
    new_alerts: list[dict]
    report: dict | None
    drift: dict
    errors: list[str]


@dataclass
class Context:
    """Everything the nodes need that is not serialisable state."""
    features: pd.DataFrame
    forecaster: Any
    model_version: int | None
    sink: Any
    trigger_retrain: Callable[[str], str]
    now: pd.Timestamp = field(default_factory=lambda: pd.Timestamp.now(tz="UTC"))
    extra_ledger: list = field(default_factory=list)   # rows written earlier in this process (hindcasts)
    cache: dict = field(default_factory=dict)          # history logs, read once before the graph runs


# history the agents need, read ONCE before any node writes (reading a table while this run's own
# commit to it is materialising hit Flight timeouts on the free tier)
PREFETCH = {"forecast_ledger": lambda c: c.features.index.max() - pd.Timedelta(days=8),
            "alerts_log": lambda c: c.now - pd.Timedelta(hours=3),
            "drift_log": lambda c: c.now - pd.Timedelta(hours=RETRAIN_COOLDOWN_H)}


def prefetch(ctx: "Context"):
    from .logstore import to_frame

    for table, since in PREFETCH.items():
        ctx.cache[table] = ctx.sink.read(table, since=since(ctx))
    if ctx.extra_ledger:
        led = pd.concat([ctx.cache["forecast_ledger"], to_frame("forecast_ledger", ctx.extra_ledger)])
        ctx.cache["forecast_ledger"] = led.drop_duplicates("ledger_id", keep="last")


def _history(ctx: "Context", table: str) -> pd.DataFrame:
    return ctx.cache[table] if table in ctx.cache else ctx.sink.read(table, since=PREFETCH[table](ctx))


def _local(ts) -> pd.Timestamp:
    return pd.Timestamp(ts).tz_convert(settings.tz)


def _when(ts) -> str:
    return _local(ts).strftime("%a %d %b, %H:%M PKT")


def compass(deg) -> str:
    return "n/a" if deg is None or pd.isna(deg) else COMPASS[int((deg % 360) / 22.5 + 0.5) % 16]


def aqi_category(aqi) -> str:
    for thr, name in [(301, "hazardous"), (201, "very unhealthy"), (151, "unhealthy"),
                      (101, "unhealthy for sensitive groups"), (51, "moderate"), (0, "good")]:
        if aqi is not None and aqi >= thr:
            return name
    return "n/a"


# ----------------------------------------------------------------------------- logging helpers
def _log_calls(ctx: Context, run_id: str, calls: list[dict]):
    rows = [c | {"run_id": run_id} for c in calls]
    ctx.sink.write("agent_calls", rows)
    ctx.sink.write("agent_failures", [r for r in rows if r["status"] != "ok"])


def _guard(name: str, ctx: Context):
    """Wrap a node: an exception is logged to agent_failures and the graph carries on."""
    def deco(fn):
        def node(state: AgentState) -> dict:
            try:
                return fn(state)
            except Exception as e:
                msg = f"{name} failed: {type(e).__name__}: {e}"
                log.exception(msg)
                ctx.sink.write("agent_failures", [{
                    "call_id": uuid.uuid4().hex, "run_id": state["run_id"], "created_at": ctx.now, "agent": name,
                    "model": "", "prompt": "", "response": traceback.format_exc()[-1500:], "latency_ms": 0,
                    "status": "agent_error", "error": msg[:500]}])
                return {"errors": state.get("errors", []) + [msg]}
        return node
    return deco


# ----------------------------------------------------------------------------- nodes
def make_nodes(ctx: Context):
    @_guard("forecast", ctx)
    def forecast(state: AgentState) -> dict:
        out = ctx.forecaster.predict_latest(ctx.features)
        latest = ctx.features.iloc[-1]
        notes = []
        for m in TARGETS:  # a model that cannot predict (missing inputs) falls back to persistence
            if out["values"].get(m) is None and not pd.isna(latest.get(m)):
                out["values"][m] = float(latest[m])
                out["models"][m] = "persistence (fallback)"
                notes.append(m)
        if notes:
            log.warning("forecast fallback to persistence for %s", notes)
        out["model_version"] = ctx.model_version
        origin_s = int(out["origin"].timestamp())
        ctx.sink.write("forecast_ledger", [{
            "ledger_id": f"{origin_s}_{m}", "run_id": state["run_id"], "origin": out["origin"],
            "forecast_for": out["forecast_for"], "metric": m, "value": v, "model": out["models"][m],
            "model_version": ctx.model_version or 0, "source": "live", "created_at": ctx.now}
            for m, v in out["values"].items() if v is not None])
        log.info("forecast for %s: %s", out["forecast_for"], {k: round(v, 1) for k, v in out["values"].items() if v is not None})
        return {"forecast": out}

    @_guard("alert", ctx)
    def alert(state: AgentState) -> dict:
        fc = state.get("forecast")
        if not fc:
            return {"alerts": [], "new_alerts": []}
        found = A.evaluate_rules(fc["values"])
        prev = _history(ctx, "alerts_log")
        prev = prev[(prev["created_at"] > ctx.now - pd.Timedelta(hours=3)) & (prev["run_id"] != state["run_id"])]
        prev_by_hazard = prev.sort_values("created_at").groupby("hazard").last() if len(prev) else pd.DataFrame()
        when = _when(fc["forecast_for"])
        new, rows = [], []
        for a in found:
            p = prev_by_hazard.loc[a["hazard"]] if a["hazard"] in prev_by_hazard.index else None
            a["is_new"] = int(p is None or a["severity"] > int(p["severity"]))
            if not a["is_new"]:  # ongoing: keep the wording people already saw
                a["messages"] = {"public": p["msg_public"], "sensitive": p["msg_sensitive"], "workers": p["msg_workers"]}
                a["text_source"] = "reused"
            else:
                new.append(a)
        if new:
            facts = [{k: a[k] for k in ("hazard", "title", "level", "value", "unit", "threshold")} for a in new]
            system = (f"You write public safety alerts for {settings.city}, Pakistan. For each hazard write three "
                      "short messages: 'public' (general public), 'sensitive' (children, elderly, people with "
                      "heart/lung conditions) and 'workers' (outdoor workers). Each message: at most 45 words, "
                      "calm and concrete, state the hazard, the value and the time, give practical actions. Use only "
                      "the facts given. Reply with JSON only: {\"alerts\": [{\"hazard\": ..., \"public\": ..., "
                      "\"sensitive\": ..., \"workers\": ...}]}")
            user = f"Forecast time: {when}.\nHazards: {json.dumps(facts)}"

            def validate(text):
                got = {x["hazard"]: x for x in parse_json(text)["alerts"]}
                for a in new:
                    if not all(str(got[a["hazard"]].get(k, "")).strip() for k in A.AUDIENCES):
                        raise ValueError(f"missing message for {a['hazard']}")

            template = json.dumps({"alerts": [{"hazard": a["hazard"], **A.template_messages(a, settings.city, when)}
                                              for a in new]})
            res = chat("alert", system, user, template, validate=validate, max_tokens=1200)
            _log_calls(ctx, state["run_id"], res.calls)
            got = {x["hazard"]: x for x in parse_json(res.text)["alerts"]}
            for a in new:
                a["messages"] = {k: got[a["hazard"]][k] for k in A.AUDIENCES}
                a["text_source"] = res.source
        for a in found:
            rows.append({"alert_id": f"{state['run_id']}_{a['hazard']}", "run_id": state["run_id"],
                         "created_at": ctx.now, "forecast_for": fc["forecast_for"], **{k: a[k] for k in (
                             "metric", "hazard", "level", "severity", "title", "value", "threshold", "unit")},
                         "msg_public": a["messages"]["public"], "msg_sensitive": a["messages"]["sensitive"],
                         "msg_workers": a["messages"]["workers"], "text_source": a["text_source"],
                         "is_new": a["is_new"]})
        ctx.sink.write("alerts_log", rows)
        log.info("alerts: %d active, %d new", len(found), len(new))
        return {"alerts": found, "new_alerts": new}

    @_guard("report", ctx)
    def report(state: AgentState) -> dict:
        fc = state["forecast"]
        v = fc["values"]
        al = state.get("alerts", [])
        when = _when(fc["forecast_for"])
        facts = {
            "city": settings.city, "issued_at": _when(fc["origin"]), "forecast_for": when,
            "note": "forecast_for is the SAME clock time tomorrow; now = conditions at issued_at",
            "aqi": f"{v['aqi']:.0f} ({aqi_category(v['aqi'])})", "temperature_c": round(v["temperature_c"], 1),
            "humidity_pct": round(v["humidity_pct"]), "rain_mm_per_h": round(v["precip_mm"], 2),
            "rain_probability_pct": round(v["rain_prob"]), "uv_index": round(v["uv_index"], 1),
            "wind": f"{v['wind_speed_ms']:.1f} m/s from the {compass(v['wind_dir_deg'])}",
            "now": {m: round(float(ctx.features[m].iloc[-1]), 1) for m in ("aqi", "temperature_c", "humidity_pct")},
            "alerts": [f"{a['level']}: {a['title']} ({a['value']} {a['unit']})" for a in al],
        }
        al_txt = "; ".join(facts["alerts"]) or "no weather or air-quality alerts"
        template = (f"{settings.city} 24-hour outlook for {when}: air quality is expected to be {facts['aqi']} on "
                    f"the US AQI scale, with a temperature of {facts['temperature_c']} °C and {facts['humidity_pct']}% "
                    f"humidity. Wind {facts['wind']}. UV index {facts['uv_index']}. Rain: {facts['rain_mm_per_h']} mm/h "
                    f"({facts['rain_probability_pct']}% chance). Alerts: {al_txt}. "
                    f"(Automated SkySentinel forecast; template text because the language model was unavailable.)")
        system = (f"You are a weather and air-quality reporter for a {settings.city} news site. Write one news-style "
                  "report of 120-180 words: a short headline on the first line, then two short paragraphs. Use ONLY "
                  "the facts given. The forecast is for the same clock time TOMORROW (forecast_for), not later today; you "
                  "may compare it with the current values (now). Mention every alert with "
                  "practical advice, use Pakistan time, no markdown symbols, no invented numbers.")

        def validate(text):
            n = len(text.split())
            if not 60 <= n <= 320 or text.lstrip().startswith("{"):
                raise ValueError(f"report has {n} words")

        res = chat("report", system, json.dumps(facts), template, validate=validate, max_tokens=1500)
        _log_calls(ctx, state["run_id"], res.calls)
        trigger = "daily" if state.get("mode") == "daily" else "new alert"
        rep = {"report_id": f"{state['run_id']}_report", "run_id": state["run_id"], "created_at": ctx.now,
               "forecast_for": fc["forecast_for"], "trigger": trigger, "text": res.text, "text_source": res.source}
        ctx.sink.write("weather_reports", [rep])
        log.info("report written (%s, %s)", trigger, res.source)
        return {"report": rep}

    @_guard("drift", ctx)
    def drift(state: AgentState) -> dict:
        meta = ctx.forecaster.meta
        data = D.data_drift(ctx.features, meta["train_end"], train_start=meta.get("train_start"))
        expected = {metric_name(t): m.get("rmse") for t, m in ctx.forecaster.metrics.items()}
        ledger = _history(ctx, "forecast_ledger")
        model = D.model_drift(ledger, ctx.features, expected)
        retrain, reason = D.decide(data, model)
        action = "none"
        if retrain:
            past = _history(ctx, "drift_log")
            recent = past[(past["created_at"] > ctx.now - pd.Timedelta(hours=RETRAIN_COOLDOWN_H))
                          & past["action"].astype(str).str.startswith("retrain_triggered")]
            action = ("retrain_skipped_cooldown" if len(recent) else ctx.trigger_retrain(reason))
        rows = []
        for d in data + model:
            if state.get("mode") == "daily" or d["level"] == "significant":
                rows.append({"event_id": f"{state['run_id']}_{d['drift_type']}_{d['feature']}",
                             "run_id": state["run_id"], "created_at": ctx.now, "metric": d["feature"],
                             "drift_type": d["drift_type"], "score": d["score"], "threshold": d["threshold"],
                             "level": d["level"], "action": action if d["level"] == "significant" else "none",
                             "details": json.dumps({k: v for k, v in d.items() if k not in
                                                    ("feature", "drift_type", "score", "threshold", "level")})})
        ctx.sink.write("drift_log", rows)
        log.info("drift: %s -> action %s", reason, action)
        return {"drift": {"data": data, "model": model, "retrain": retrain, "reason": reason, "action": action}}

    return forecast, alert, report, drift


def build_graph(ctx: Context):
    from langgraph.graph import END, START, StateGraph

    forecast, alert, report, drift = make_nodes(ctx)
    g = StateGraph(AgentState)
    g.add_node("forecast", forecast)
    g.add_node("alert", alert)
    g.add_node("report", report)
    g.add_node("drift", drift)
    g.add_edge(START, "forecast")
    g.add_edge("forecast", "alert")
    g.add_conditional_edges("alert", lambda s: "report" if s.get("forecast") and (
        s.get("mode") == "daily" or s.get("new_alerts")) else "drift", {"report": "report", "drift": "drift"})
    g.add_edge("report", "drift")
    g.add_edge("drift", END)
    return g.compile()


def run(ctx: Context, mode: str = "hourly") -> AgentState:
    run_id = f"{ctx.now:%Y%m%dT%H%M}_{mode}_{uuid.uuid4().hex[:6]}"
    t0 = time.time()
    prefetch(ctx)
    state = build_graph(ctx).invoke({"run_id": run_id, "mode": mode, "errors": [], "report": None})
    log.info("agent run %s finished in %.1fs (%d errors)", run_id, time.time() - t0, len(state.get("errors", [])))
    return state


# ----------------------------------------------------------------------------- retrain trigger
def github_dispatch(reason: str, workflow: str = "train.yml") -> str:
    """Ask GitHub Actions to run the training workflow (Step 7). Locally there is no token,
    so the request is only logged."""
    import requests

    token = os.getenv("GH_DISPATCH_TOKEN") or os.getenv("GITHUB_TOKEN")
    repo = os.getenv("GITHUB_REPOSITORY")
    if not token or not repo:
        return "retrain_requested (no GitHub token in this environment)"
    r = requests.post(f"https://api.github.com/repos/{repo}/actions/workflows/{workflow}/dispatches",
                      headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
                      json={"ref": os.getenv("GITHUB_REF_NAME", "main"), "inputs": {"reason": f"drift: {reason}"[:200]}},
                      timeout=20)
    return "retrain_triggered" if r.status_code == 204 else f"retrain_trigger_failed (HTTP {r.status_code})"


def hindcast_rows(forecaster, features: pd.DataFrame, days: int, model_version) -> list[dict]:
    """Ledger rows for past origins the model never trained on (out-of-sample), marked 'hindcast',
    so model drift can be checked before enough live forecasts exist."""
    ev = forecaster.evaluation_view() if hasattr(forecaster, "eval_components") else forecaster
    trained = max(pd.Timestamp(c.trained_until) for c in ev.components.values())
    start = max(features.index.max() - pd.Timedelta(days=days), trained + pd.Timedelta(hours=25))
    idx = features.loc[start:].index
    preds = ev.predict_frame(features, idx)  # holdout fits: out-of-sample for these origins
    rows = []
    for origin, row in preds.iterrows():
        for m, v in row.items():
            if not pd.isna(v):
                rows.append({"ledger_id": f"{int(origin.timestamp())}_{m}", "run_id": "hindcast", "origin": origin,
                             "forecast_for": origin + pd.Timedelta(hours=24), "metric": m, "value": float(v),
                             "model": "hindcast", "model_version": model_version or 0, "source": "hindcast",
                             "created_at": pd.Timestamp.now(tz="UTC")})
    return rows
