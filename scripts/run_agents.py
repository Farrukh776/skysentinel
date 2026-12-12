"""Run the LangGraph agent layer once (hourly after ingestion, or daily).

    python scripts/run_agents.py --mode hourly --ingest        # CI: fetch -> features -> agents
    python scripts/run_agents.py --mode daily                  # daily report + full drift snapshot
    python scripts/run_agents.py --local --mode daily          # dry run: cached data, local model, JSONL logs
    python scripts/run_agents.py --hindcast-days 14            # also seed the ledger with out-of-sample hindcasts
"""
import argparse
import logging
import sys

import pandas as pd

from skysentinel import agents as AG
from skysentinel import training as T
from skysentinel.config import ROOT


def load_inputs(a, log):
    if a.local:
        from skysentinel.logstore import LocalSink

        feats = pd.read_parquet(ROOT / "data" / "cache" / "store_features.parquet")
        fc = T.Forecaster.load(T.ARTIFACTS) if (T.ARTIFACTS / "forecaster.joblib").exists() else None
        if fc is None:
            raise SystemExit("no local model in artifacts/model (run scripts/train.py --no-registry first)")
        return feats, fc, None, LocalSink()

    import hopsworks

    from skysentinel import feature_store as store
    from skysentinel.config import settings
    from skysentinel.logstore import HopsworksSink

    project = hopsworks.login(api_key_value=settings.hopsworks_key, project=settings.hopsworks_project)
    fs = project.get_feature_store()
    feats = store.read_features(fs)
    if a.ingest:  # run the feature pipeline in-process and use its rows directly (no wait for materialisation)
        from skysentinel.features import build_features
        from skysentinel.ingest import collect_live

        # Rewrite the last 48 h (upsert), so one skipped or late cron run leaves no hole; 96 h fetched
        # keeps >= 48 h of context behind every written row (24 h lags/rolling windows, offsets).
        raw, status = collect_live(hours=96)
        log.info("ingest sources: %s", status)
        fresh = build_features(raw).tail(48)
        store.write(fs, raw.tail(48), fresh, wait=not a.no_wait)
        feats = pd.concat([feats[~feats.index.isin(fresh.index)], fresh]).sort_index()
        feats = feats.reindex(pd.date_range(feats.index.min(), feats.index.max(), freq="h", name="timestamp"))
    fc, version = T.load_champion(project.get_model_registry())
    return feats, fc, version, HopsworksSink(fs, wait=not a.no_wait)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["hourly", "daily"], default="hourly")
    p.add_argument("--ingest", action="store_true", help="fetch + build features in-process first")
    p.add_argument("--local", action="store_true", help="dry run with cached data, local model and JSONL logs")
    p.add_argument("--hindcast-days", type=int, default=0, help="seed the ledger with out-of-sample hindcasts")
    p.add_argument("--no-wait", action="store_true",
                   help="do not wait for (or retry) Hopsworks jobs: faster, but a refused job loses rows until the next write")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("agents")

    feats, fc, version, sink = load_inputs(a, log)
    rows = []
    if a.hindcast_days:
        rows = AG.hindcast_rows(fc, feats, a.hindcast_days, version)
        sink.write("forecast_ledger", rows)
        log.info("seeded %d hindcast ledger rows", len(rows))
    ctx = AG.Context(features=feats, forecaster=fc, model_version=version, sink=sink,
                     trigger_retrain=AG.github_dispatch, extra_ledger=rows)
    state = AG.run(ctx, a.mode)

    f = state.get("forecast") or {}
    log.info("forecast for %s: %s", f.get("forecast_for"), {k: round(v, 1) for k, v in f.get("values", {}).items()})
    for al in state.get("alerts", []):
        log.info("ALERT %-8s %-40s new=%s source=%s", al["level"], al["title"], al["is_new"], al.get("text_source"))
    if state.get("report"):
        log.info("REPORT (%s):\n%s", state["report"]["text_source"], state["report"]["text"])
    d = state.get("drift") or {}
    log.info("drift: %s | action: %s", d.get("reason"), d.get("action"))
    if state.get("errors"):
        log.error("agent errors: %s", state["errors"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
