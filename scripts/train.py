"""Daily / drift-triggered training pipeline.

    python scripts/train.py                    # Hopsworks in, champion/challenger, register if better
    python scripts/train.py --from-cache --no-registry --fast   # local dev: cached data, skip SARIMAX+LSTM

Steps: read features -> 24 h targets -> time split (last --val-days validation, 24 h purge gap)
-> fit persistence, Ridge, Random Forest, SARIMAX, LSTM per target -> best per target on validation
-> compare with the registered champion on the same rows -> register only if something improved
-> SHAP explanations and report files for the dashboard.
"""
import argparse
import logging
import sys
import time

import pandas as pd

from skysentinel import training as T
from skysentinel.models import make_dataset


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--val-days", type=int, default=150, help="model choice + champion/challenger")
    p.add_argument("--test-days", type=int, default=30, help="untouched, reported scores")
    p.add_argument("--no-winter", action="store_true", help="skip the winter (smog season) backtest")
    p.add_argument("--from-cache", action="store_true", help="use data/cache/store_features.parquet")
    p.add_argument("--no-registry", action="store_true", help="do not read or write the Model Registry")
    p.add_argument("--fast", action="store_true", help="skip SARIMAX and LSTM (quick local checks)")
    p.add_argument("--no-shap", action="store_true")
    p.add_argument("--reason", default="scheduled", help="why training runs (scheduled / drift / manual)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log = logging.getLogger("train")
    t0 = time.time()

    fs = mr = None
    if a.from_cache:
        feats = pd.read_parquet(T.ROOT / "data" / "cache" / "store_features.parquet")
    else:
        from skysentinel import feature_store as store

        fs = store.login()
        feats = store.read_features(fs)
    log.info("features: %d rows, %s .. %s", len(feats), feats.index.min(), feats.index.max())

    df = make_dataset(feats)
    challenger, results, fitted, val, test = T.train_and_select(df, a.val_days, a.test_days, use_lstm=not a.fast,
                                                                use_sarimax=not a.fast)
    challenger.meta |= {"reason": a.reason, "trained_at": str(pd.Timestamp.now(tz="UTC"))}

    champion, champ_version = None, None
    if not a.no_registry:
        import hopsworks

        from skysentinel.config import settings

        project = hopsworks.login(api_key_value=settings.hopsworks_key, project=settings.hopsworks_project)
        mr = project.get_model_registry()
        champion, champ_version = T.load_champion(mr)

    challenger = T.refit_for_deployment(challenger, df)  # serve on all data; holdout fits kept for scoring
    final, decisions, changed = T.champion_challenger(challenger, champion, df, val)
    final = T.rescore_on_test(final, df, test)
    for t, d in decisions.items():
        log.info("registry decision %-14s %s", t, d)

    path = final.save(T.ARTIFACTS)
    version = champ_version
    if mr is not None and changed:
        version = T.register(mr, final, path)
    elif mr is not None:
        log.info("champion v%s kept for every target; nothing registered", champ_version)
    final.meta["registry_version"] = version

    winter = {} if a.no_winter or a.fast else T.seasonal_backtest(df, final)
    table = T.write_report(results, final, decisions, winter)
    best = table[table["selected"]][["split", "metric", "model", "rmse", "mae", "r2", "skill_vs_persistence"]]
    log.info("selected models (chosen on validation, reported on test):\n%s",
             best.sort_values(["metric", "split"]).round(3).to_string(index=False))
    if not a.no_shap:
        T.explain(final, fitted, val)
        log.info("SHAP written to %s", T.SHAP_DIR)
    log.info("done in %.0fs (registry version: %s)", time.time() - t0, version)
    return 0


if __name__ == "__main__":
    sys.exit(main())
