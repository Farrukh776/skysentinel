"""Historical backfill: the SAME fuse/impute/feature code as the hourly pipeline, run over past dates.

    python scripts/backfill.py --dry-run                 # fetch + build + report, save parquet only
    python scripts/backfill.py --use-cache --wait        # write to Hopsworks from the cached fetch

Rows already in the feature group are skipped (the live pipeline owns them, and they carry
OpenWeather-current/AQICN values history cannot provide) unless --overwrite is given.
"""
import argparse
import logging
import sys

import pandas as pd

from skysentinel.config import ROOT, TARGETS
from skysentinel.features import add_targets, build_features
from skysentinel.ingest import collect_history

CACHE = ROOT / "data" / "cache"
CONTEXT_H = 48  # extra hours before --start so the first rows get full lags/rolling windows


def quality_report(feats: pd.DataFrame, log):
    t = add_targets(feats)
    n = len(t)
    log.info("rows: %d (%s .. %s), expected %d", n, t.index.min(), t.index.max(),
             int((t.index.max() - t.index.min()) / pd.Timedelta("1h")) + 1)
    rep = pd.DataFrame({
        "missing_value_%": (t[TARGETS].isna().mean() * 100).round(2),
        "usable_training_rows": [int(t[[c, f"target_{c}"]].notna().all(axis=1).sum()) for c in TARGETS],
    }, index=TARGETS)
    log.info("per metric:\n%s", rep.to_string())
    log.info("rows using a fallback source: %d (%.1f%%), imputed cells: %d",
             int((t["n_fallback"] > 0).sum()), 100 * (t["n_fallback"] > 0).mean(), int(t["n_imputed"].sum()))
    log.info("newest %d rows have no target (inference only): %s",
             int(t["target_aqi"].isna().tail(24).sum()), bool(t[[f"target_{c}" for c in TARGETS]].tail(24).isna().all().all()))
    return rep


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2024-12-01")
    p.add_argument("--end", default=None, help="default: last full UTC hour")
    p.add_argument("--chunk-days", type=int, default=90)
    p.add_argument("--use-cache", action="store_true", help="reuse data/cache/history_raw.parquet")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="also rewrite hours already stored")
    p.add_argument("--wait", action="store_true")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("backfill")

    start = pd.Timestamp(a.start, tz="UTC")
    end = pd.Timestamp(a.end, tz="UTC") if a.end else pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta("1h")
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / "history_raw.parquet"

    if a.use_cache and cache.exists():
        raw = pd.read_parquet(cache)
        log.info("loaded cached raw %s (%d rows)", cache, len(raw))
    else:
        raw, status = collect_history(start - pd.Timedelta(hours=CONTEXT_H), end, a.chunk_days)
        errors = {k: v for k, v in status.items() if not v.startswith("ok")}
        log.info("fetched %d chunks, %d failed", len(status), len(errors))
        for k, v in errors.items():
            log.warning("  %s: %s", k, v)
        raw.to_parquet(cache)
        log.info("cached raw to %s", cache)

    feats = build_features(raw)
    raw, feats = raw.loc[start:end], feats.loc[start:end]
    quality_report(feats, log)

    if a.dry_run:
        feats.to_parquet(CACHE / "history_features.parquet")
        log.info("dry run: saved features to %s", CACHE / "history_features.parquet")
        return 0

    from skysentinel import feature_store as store

    fs = store.login()
    if not a.overwrite:
        try:
            existing = set(store.feature_group(fs).read()["ts_unix"].astype("int64"))
        except Exception as e:  # empty group: nothing to skip
            log.info("could not read existing keys (%s); writing all rows", type(e).__name__)
            existing = set()
        keys = ((feats.index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")).astype("int64")
        keep = ~keys.isin(existing)
        log.info("skipping %d hours already stored", int((~keep).sum()))
        raw, feats = raw[keep], feats[keep]
    store.write(fs, raw, feats, wait=a.wait)
    log.info("backfill done: %d rows", len(feats))
    return 0


if __name__ == "__main__":
    sys.exit(main())
