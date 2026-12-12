import json

import numpy as np
import pandas as pd

from skysentinel import eda
from skysentinel import features as F


def test_run_all_on_synthetic_data(tmp_path):
    n = 24 * 40
    idx = F.hourly_index("2026-01-01", pd.Timestamp("2026-01-01") + pd.Timedelta(hours=n - 1))
    rng = np.random.default_rng(0)
    h = np.arange(n)
    raw = pd.DataFrame({
        "owa_aqi": 80 + 20 * np.sin(h / 24 * 2 * np.pi) + rng.normal(0, 5, n),
        "omaq_aqi": 90 + rng.normal(0, 5, n), "owa_pm2_5": 20 + rng.normal(0, 2, n),
        "om_temperature_c": 25 + 5 * np.sin(h / 24 * 2 * np.pi) + 0.05 * h,  # warming trend: persistence is 1.2 °C off
        "om_humidity_pct": 60 + rng.normal(0, 5, n), "om_precip_mm": np.where(h % 97 == 0, 1.0, 0.0),
        "om_rain_prob": np.where(h % 50 == 0, 30.0, 0.0), "om_uv_index": np.clip(5 * np.sin(h / 24 * 2 * np.pi), 0, None),
        "om_wind_speed_ms": 3 + rng.normal(0, 0.5, n), "om_wind_dir_deg": (250 + rng.normal(0, 30, n)) % 360,
        "om_pressure_hpa": 1010 + rng.normal(0, 2, n), "om_cloud_pct": 30.0,
        # a perfect day-ahead forecast: the value 24 h later, stored at origin (D14)
        "nwp24_temperature_c": 25 + 5 * np.sin((h + 24) / 24 * 2 * np.pi) + 0.05 * (h + 24),
    }, index=idx)
    f = F.build_features(raw)
    paths, s = eda.run_all(f, F.normalise_raw(raw), out_dir=tmp_path)
    assert len(paths) == 9 and all(p.exists() and p.stat().st_size > 10_000 for p in paths.values())
    saved = json.loads((tmp_path / "eda_summary.json").read_text())
    assert saved["rows"] == n
    assert saved["persistence_24h"]["temperature_c"]["r2"] > 0.9  # daily sine plus a slow trend
    assert saved["metrics"]["uv_index"]["zero_share"] > 0.4
    nwp = saved["nwp_vs_persistence"]["temperature_c"]
    assert abs(nwp["rmse_persistence"] - 1.2) < 0.05 and nwp["rmse_nwp"] < 0.05  # NWP scored at t+24, not t
