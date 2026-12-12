"""Agent logs and the Forecast Ledger, stored in the Hopsworks Feature Store (or local JSONL).

Tables (one feature group each, version 1, HUDI, offline):
- forecast_ledger : every forecast (time, metric, value, model) - also the agents' memory between runs
- alerts_log      : every alert with its three audience messages
- weather_reports : every news-style report
- agent_calls     : prompt, response, latency and status of every LLM call
- agent_failures  : failed LLM calls and agent errors
- drift_log       : every drift check result (time, metric, type, score, threshold, action)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from .config import ROOT

log = logging.getLogger(__name__)

TS = "timestamp"
SCHEMAS = {
    "forecast_ledger": {"pk": "ledger_id", "event_time": "forecast_for", "cols": {
        "ledger_id": str, "run_id": str, "origin": TS, "forecast_for": TS, "metric": str, "value": float,
        "model": str, "model_version": int, "source": str, "created_at": TS}},
    "alerts_log": {"pk": "alert_id", "event_time": "created_at", "cols": {
        "alert_id": str, "run_id": str, "created_at": TS, "forecast_for": TS, "metric": str, "hazard": str,
        "level": str, "severity": int, "title": str, "value": float, "threshold": float, "unit": str,
        "msg_public": str, "msg_sensitive": str, "msg_workers": str, "text_source": str, "is_new": int}},
    "weather_reports": {"pk": "report_id", "event_time": "created_at", "cols": {
        "report_id": str, "run_id": str, "created_at": TS, "forecast_for": TS, "trigger": str, "text": str,
        "text_source": str}},
    "agent_calls": {"pk": "call_id", "event_time": "created_at", "cols": {
        "call_id": str, "run_id": str, "created_at": TS, "agent": str, "model": str, "prompt": str,
        "response": str, "latency_ms": int, "status": str, "error": str}},
    "agent_failures": {"pk": "call_id", "event_time": "created_at", "cols": {
        "call_id": str, "run_id": str, "created_at": TS, "agent": str, "model": str, "prompt": str,
        "response": str, "latency_ms": int, "status": str, "error": str}},
    "drift_log": {"pk": "event_id", "event_time": "created_at", "cols": {
        "event_id": str, "run_id": str, "created_at": TS, "metric": str, "drift_type": str, "score": float,
        "threshold": float, "level": str, "action": str, "details": str}},
}


def _ts(v):
    """Epoch seconds, strings or Timestamps -> tz-aware UTC Timestamp (NaT for missing)."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return pd.NaT
    if isinstance(v, (int, float)):
        return pd.Timestamp(v, unit="s", tz="UTC")
    t = pd.Timestamp(v)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


def to_frame(table: str, rows: list[dict]) -> pd.DataFrame:
    """Rows -> DataFrame with exactly the table's columns and stable dtypes."""
    cols = SCHEMAS[table]["cols"]
    df = pd.DataFrame(rows).reindex(columns=list(cols))
    for c, typ in cols.items():
        if typ is TS:
            df[c] = pd.to_datetime(df[c].map(_ts), utc=True)
        elif typ is int:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype("int64")
        elif typ is float:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
        else:
            df[c] = df[c].astype(object).map(lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v))
                                             else v if isinstance(v, str) else json.dumps(v, default=str))
            df[c] = df[c].astype(object) if len(df) else pd.Series(dtype=object)
    return df


class LocalSink:
    """JSONL files under data/logs/ (dry runs and tests)."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root or ROOT / "data" / "logs")
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, table: str, rows: list[dict]):
        if not rows:
            return
        df = to_frame(table, rows)
        with open(self.root / f"{table}.jsonl", "a", encoding="utf-8") as fh:
            fh.write(df.to_json(orient="records", lines=True, date_format="iso"))
            if not df.empty:
                fh.write("\n")

    def read(self, table: str, since: pd.Timestamp | None = None) -> pd.DataFrame:
        p = self.root / f"{table}.jsonl"
        if not p.exists() or p.stat().st_size == 0:
            return to_frame(table, [])
        df = to_frame(table, pd.read_json(p, lines=True).to_dict("records"))
        if since is not None:
            df = df[df[SCHEMAS[table]["event_time"]] >= pd.Timestamp(since)]
        return df


class HopsworksSink:
    """One offline HUDI feature group per table (same settings as the feature groups, D10)."""

    def __init__(self, fs, wait: bool = False):
        self.fs, self.wait, self._groups = fs, wait, {}

    def _group(self, table):
        if table not in self._groups:
            s = SCHEMAS[table]
            self._groups[table] = self.fs.get_or_create_feature_group(
                name=table, version=1, primary_key=[s["pk"]], event_time=s["event_time"],
                description=f"SkySentinel agent log: {table}", online_enabled=False,
                time_travel_format="HUDI", statistics_config={"enabled": False})
        return self._groups[table]

    def write(self, table: str, rows: list[dict]):
        if rows:
            from .feature_store import insert

            insert(self._group(table), to_frame(table, rows), self.wait)
            log.info("logged %d rows to %s", len(rows), table)

    def read(self, table: str, since: pd.Timestamp | None = None) -> pd.DataFrame:
        """Rows of a log table (optionally only event_time >= since). Retries the fast Arrow Flight
        reader, then falls back to Hive (slower, but survives Flight timeouts)."""
        fg = self.fs.get_feature_group(table, 1)
        if fg is None:  # not created yet
            return to_frame(table, [])
        et = SCHEMAS[table]["event_time"]
        for attempt, opts in enumerate([{}, {}, {"use_hive": True}]):
            try:
                q = fg.select_all()
                if since is not None:
                    q = q.filter(fg.get_feature(et) >= pd.Timestamp(since).tz_convert("UTC").tz_localize(None))
                df = q.read(read_options=opts) if opts else q.read()
                return to_frame(table, df.to_dict("records"))
            except Exception as e:  # nothing materialised yet, or a Flight timeout
                log.info("%s read attempt %d failed (%s: %s)", table, attempt + 1, type(e).__name__, str(e)[:120])
        return to_frame(table, [])
