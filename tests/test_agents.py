import json

import numpy as np
import pandas as pd
import pytest

from skysentinel import agents as AG
from skysentinel import alerts as A
from skysentinel import drift as D
from skysentinel import llm
from skysentinel.config import TARGETS
from skysentinel.logstore import LocalSink
from skysentinel.models import MODEL_TARGETS

from test_models import _feats


# ----------------------------------------------------------------------------- rules
def test_alert_rules_cover_every_metric():
    hot = {"aqi": 160, "temperature_c": 36, "humidity_pct": 60, "precip_mm": 8, "rain_prob": 90,
           "uv_index": 9, "wind_speed_ms": 12, "wind_dir_deg": 250}
    got = {a["hazard"]: a for a in A.evaluate_rules(hot)}
    assert got["aqi"]["level"] == "warning"
    assert got["heat"]["level"] == "danger"           # 36 °C at 60 % RH ~ 48 °C heat index
    assert got["rain"]["level"] == "warning" and got["uv"]["level"] == "warning"
    assert got["wind"]["level"] == "warning"
    calm = {"aqi": 40, "temperature_c": 22, "humidity_pct": 50, "precip_mm": 0, "rain_prob": 5,
            "uv_index": 2, "wind_speed_ms": 3, "wind_dir_deg": 250}
    assert A.evaluate_rules(calm) == []


def test_heat_index():
    assert A.heat_index_c(20, 80) == 20
    assert 47 < A.heat_index_c(36, 60) < 49.5  # NOAA table: ~119 F


def test_templates_have_three_audiences():
    a = A.evaluate_rules({"aqi": 210})[0]
    msgs = A.template_messages(a, "Karachi", "Fri 12 Dec, 05:00 PKT")
    assert set(msgs) == {"public", "sensitive", "workers"} and all("210" in m for m in msgs.values())


# ----------------------------------------------------------------------------- drift
def test_psi():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert D.psi(ref, rng.normal(0, 1, 500)) < 0.05
    assert D.psi(ref, rng.normal(1.5, 1, 500)) > D.PSI_SIGNIFICANT


def test_seasonal_reference_wraps_new_year():
    idx = pd.date_range("2024-01-01", "2025-12-31 23:00", freq="h", tz="UTC")
    train = pd.DataFrame({"x": 1.0}, index=idx)
    recent = pd.date_range("2026-12-28", "2027-01-03", freq="h", tz="UTC")
    ref = D.seasonal_reference(train, recent, window_days=5)
    months = set(ref.index.month)
    assert months == {12, 1} and len(ref) > 0


def test_model_drift_ratio():
    idx = pd.date_range("2026-01-01", periods=24 * 10, freq="h", tz="UTC")
    feats = pd.DataFrame({m: 10.0 for m in TARGETS}, index=idx)
    ledger = pd.DataFrame([{"forecast_for": t, "metric": "aqi", "value": 25.0} for t in idx[-100:]])
    out = {d["feature"]: d for d in D.model_drift(ledger, feats, {"aqi": 5.0})}
    assert out["aqi"]["level"] == "significant" and out["aqi"]["score"] == pytest.approx(3.0)
    assert out["temperature_c"]["level"] == "insufficient data"


def test_model_drift_ignores_tiny_absolute_changes():
    """UV RMSE 0.12 -> 0.24 doubles the ratio but is harmless: no retrain."""
    idx = pd.date_range("2026-01-01", periods=24 * 10, freq="h", tz="UTC")
    feats = pd.DataFrame({m: 1.0 for m in TARGETS}, index=idx)
    ledger = pd.DataFrame([{"forecast_for": t, "metric": "uv_index", "value": 1.24} for t in idx[-100:]])
    out = {d["feature"]: d for d in D.model_drift(ledger, feats, {"uv_index": 0.12})}
    assert out["uv_index"]["score"] == pytest.approx(2.0) and out["uv_index"]["level"] == "stable"


# ----------------------------------------------------------------------------- graph
class FakeForecaster:
    def __init__(self, values, feats):
        self.values = values
        self.meta = {"train_start": str(feats.index.min()), "train_end": str(feats.index[24 * 25])}
        self.metrics = {t: {"rmse": 1.0} for t in MODEL_TARGETS}

    def predict_latest(self, df):
        o = df.index.max()
        return {"origin": o, "forecast_for": o + pd.Timedelta(hours=24), "values": dict(self.values),
                "models": {m: "fake" for m in self.values}}


HAZARD = {"aqi": 175, "temperature_c": 30, "humidity_pct": 50, "precip_mm": 0.0, "rain_prob": 10,
          "uv_index": 3, "wind_speed_ms": 3, "wind_dir_deg": 250}


@pytest.fixture
def ctx_factory(tmp_path, monkeypatch):
    feats = _feats(days=35)
    triggered = []

    def make(values=HAZARD, now=None):
        return AG.Context(features=feats, forecaster=FakeForecaster(values, feats), model_version=7,
                          sink=LocalSink(tmp_path), trigger_retrain=lambda r: triggered.append(r) or "retrain_triggered",
                          now=now or pd.Timestamp.now(tz="UTC"))
    return make, triggered, tmp_path


def _fail_llm(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("simulated outage")
    monkeypatch.setattr(llm, "_attempt", boom)


def test_llm_outage_falls_back_to_templates_and_logs_failures(ctx_factory, monkeypatch):
    make, _, root = ctx_factory
    _fail_llm(monkeypatch)
    state = AG.run(make(), "hourly")
    assert not state["errors"]
    assert len(state["forecast"]["values"]) == len(TARGETS)
    assert state["alerts"][0]["hazard"] == "aqi" and state["alerts"][0]["text_source"] == "template"
    assert state["report"]["text_source"] == "template"          # a new alert triggers a report
    sink = LocalSink(root)
    assert len(sink.read("forecast_ledger")) == len(TARGETS)
    fails = sink.read("agent_failures")
    assert set(fails["status"]) == {"error", "fallback"} and len(fails) == 6  # 2 models + template, x2 agents


def test_ongoing_alert_is_not_new_and_hourly_skips_report(ctx_factory, monkeypatch):
    make, _, root = ctx_factory
    _fail_llm(monkeypatch)
    AG.run(make(), "hourly")
    s2 = AG.run(make(now=pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=5)), "hourly")
    assert s2["alerts"][0]["is_new"] == 0 and s2["alerts"][0]["text_source"] == "reused"
    assert s2["report"] is None
    s3 = AG.run(make(now=pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=10)), "daily")
    assert s3["report"] is not None


def test_llm_success_path(ctx_factory, monkeypatch):
    make, _, root = ctx_factory

    def fake(model, system, user, max_tokens, timeout):
        if "JSON" in system:  # answer for every hazard the agent asked about
            hazards = [h["hazard"] for h in json.loads(user.split("Hazards: ", 1)[1])]
            return json.dumps({"alerts": [{"hazard": h, "public": "p", "sensitive": "s", "workers": "w"}
                                          for h in hazards]})
        return "Headline\n" + " ".join(["word"] * 120)
    monkeypatch.setattr(llm, "_attempt", fake)
    state = AG.run(make(), "daily")
    assert state["alerts"][0]["messages"]["workers"] == "w"
    assert state["report"]["text_source"] not in ("template",)
    calls = LocalSink(root).read("agent_calls")
    assert (calls["status"] == "ok").sum() == 2


def test_model_drift_triggers_retrain_once(ctx_factory, monkeypatch):
    make, triggered, root = ctx_factory
    _fail_llm(monkeypatch)
    ctx = make(values={**HAZARD, "aqi": 40})
    feats = ctx.features
    bad = [{"ledger_id": f"{i}_aqi", "run_id": "x", "origin": t - pd.Timedelta(hours=24), "forecast_for": t,
            "metric": "aqi", "value": float(feats.loc[t, "aqi"]) + 50, "model": "m", "model_version": 1,
            "source": "hindcast", "created_at": t} for i, t in enumerate(feats.index[-100:])]
    ctx.sink.write("forecast_ledger", bad)
    s1 = AG.run(ctx, "hourly")
    assert s1["drift"]["retrain"] and s1["drift"]["action"] == "retrain_triggered" and len(triggered) == 1
    s2 = AG.run(make(values={**HAZARD, "aqi": 40}, now=pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=5)), "hourly")
    assert s2["drift"]["action"] == "retrain_skipped_cooldown" and len(triggered) == 1
    log = LocalSink(root).read("drift_log")
    assert (log["level"] == "significant").any()
