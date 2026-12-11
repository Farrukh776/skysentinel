"""Hourly feature pipeline: fetch -> fuse -> impute -> features -> Hopsworks.

Fetches a 72h window (context for 24h lags and rolling means) and upserts the newest
`--write-hours` rows, so values that arrive late (OpenWeather air history lags 1-2h) get corrected.

    python scripts/feature_pipeline.py              # normal hourly run
    python scripts/feature_pipeline.py --dry-run    # no Hopsworks; saves CSVs to data/cache/
"""
import argparse
import logging
import sys

from skysentinel.config import ROOT, TARGETS
from skysentinel.features import build_features
from skysentinel.ingest import collect_live

# Without these the run is pointless: no weather and no air quality at all.
CRITICAL = [("openmeteo_weather",), ("openweather_air", "openmeteo_air")]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=int, default=72, help="window fetched for context")
    p.add_argument("--write-hours", type=int, default=24, help="newest rows written")
    p.add_argument("--dry-run", action="store_true", help="skip Hopsworks, write CSVs")
    p.add_argument("--wait", action="store_true", help="wait for the Hopsworks ingestion job")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("feature_pipeline")

    raw, status = collect_live(hours=a.hours)
    for src, st in status.items():
        log.info("source %-20s %s", src, st)
    failed_groups = [g for g in CRITICAL if not any(status.get(s, "").startswith("ok") for s in g)]
    if failed_groups:
        log.error("critical sources down: %s", failed_groups)
        return 2

    feats = build_features(raw)
    raw_w, feats_w = raw.tail(a.write_hours), feats.tail(a.write_hours)

    base = [t for t in TARGETS if t in feats_w.columns]
    log.info("rows %s .. %s (%d)", feats_w.index.min(), feats_w.index.max(), len(feats_w))
    log.info("missing per target in written rows: %s", feats_w[base].isna().sum().to_dict())
    log.info("rows using a fallback source: %d, imputed cells: %d",
             int((feats_w["n_fallback"] > 0).sum()), int(feats_w["n_imputed"].sum()))
    log.info("latest: %s", feats_w[base].iloc[-1].round(1).to_dict())

    if a.dry_run:
        out = ROOT / "data" / "cache"
        out.mkdir(parents=True, exist_ok=True)
        raw_w.to_csv(out / "raw_latest.csv")
        feats_w.to_csv(out / "features_latest.csv")
        log.info("dry run: wrote CSVs to %s", out)
        return 0

    from skysentinel import feature_store as store

    fs = store.login()
    store.write(fs, raw_w, feats_w, wait=a.wait)
    log.info("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
