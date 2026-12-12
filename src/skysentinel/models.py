"""Forecasting models for every target, behind one interface.

Every model ("component") answers: given the feature frame `df` (hourly, gap-free index)
and the origin timestamps `idx`, what is each target at origin + 24 h?

    comp.fit(train_df)                 # train_df has target_* columns (features.add_targets)
    comp.predict(df, idx) -> ndarray   # (n,) or (n, 2) for the wind vector

Families (the brief needs statistical, classical ML and deep learning, plus a naive baseline):
- persistence : value at the origin = "the value 24 h before the target time" (baseline)
- ridge, rf   : scikit-learn on the 80-odd engineered features of the origin row
- sarimax     : statsmodels SARIMAX(1,0,1)(1,0,1,24) per series, exact 24-step state-space forecasts
- lstm        : one PyTorch LSTM over the last 48 h, predicting all targets at once

Wind direction is never regressed directly: models predict the wind vector (u, v) at t+24
and the angle is derived from it (no 359° -> 1° jump).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import TARGETS
from .features import HORIZON_H

log = logging.getLogger(__name__)

# internal regression targets: the 8 forecast metrics, wind direction replaced by the wind vector
MODEL_TARGETS = ["aqi", "temperature_c", "precip_mm", "rain_prob", "humidity_pct", "uv_index",
                 "wind_speed_ms", "wind_vec"]
TARGET_COLS = {t: [f"target_{t}"] for t in MODEL_TARGETS if t != "wind_vec"}
TARGET_COLS["wind_vec"] = ["target_wind_u", "target_wind_v"]
SOURCE_COLS = {t: [t] for t in MODEL_TARGETS if t != "wind_vec"}
SOURCE_COLS["wind_vec"] = ["wind_u", "wind_v"]

LOG_TARGETS = {"aqi", "precip_mm"}  # right-skewed: model log1p, report on the original scale (D12)
CLIP = {"aqi": (0, 500), "temperature_c": (-20, 60), "precip_mm": (0, None), "rain_prob": (0, 100),
        "humidity_pct": (0, 100), "uv_index": (0, None), "wind_speed_ms": (0, None)}

# never model inputs: data-quality counters and the raw circular angle
EXCLUDED_FEATURES = {"n_fallback", "n_imputed", "wind_dir_deg", "wind_dir_deg_lag24", "nwp24_wind_dir_deg"}


MIN_FEATURE_COVERAGE = 0.95


def feature_list(df: pd.DataFrame) -> list[str]:
    """Model inputs: everything except targets/excluded columns and features that are mostly
    empty in this data (an all-NaN source column would otherwise drop every row)."""
    cols = [c for c in df.columns if not c.startswith("target_") and c not in EXCLUDED_FEATURES]
    return [c for c in cols if df[c].notna().mean() >= MIN_FEATURE_COVERAGE]


# ----------------------------------------------------------------------------- dataset
def make_dataset(feats: pd.DataFrame) -> pd.DataFrame:
    """Features + target_* columns (+ wind vector targets).

    Missing hours (e.g. a skipped CI run) become all-NaN rows, so the 24 h shift stays aligned;
    rows with NaN inputs or targets are masked out by the models.
    """
    from .features import add_targets, hourly_index

    full = hourly_index(feats.index.min(), feats.index.max())
    if len(full) != len(feats.index):
        logging.getLogger(__name__).warning("features miss %d hour(s); filled with NaN rows",
                                            len(full.difference(feats.index)))
    df = add_targets(feats.reindex(full))
    df["target_wind_u"] = df["wind_u"].shift(-HORIZON_H)
    df["target_wind_v"] = df["wind_v"].shift(-HORIZON_H)
    return df


def time_split(df: pd.DataFrame, val_days: int = 150, test_days: int = 30, gap_h: int = HORIZON_H):
    """Chronological train | validation | test split on origin time (rows with targets only).

    - test: the newest `test_days`, never used for any choice; it gives the reported scores
    - validation: the `val_days` before that, used to pick models and for champion/challenger
    - train: everything earlier
    `gap_h` hours are purged before validation and before test, so no target of an earlier
    split falls inside a later one (a row's target sits 24 h after its origin).
    """
    one_h, gap = pd.Timedelta(hours=1), pd.Timedelta(hours=gap_h)
    end = df.index[df["target_aqi"].notna()].max()
    test_start = end - pd.Timedelta(days=test_days) + one_h
    val_end = test_start - gap - one_h if test_days else end
    val_start = val_end - pd.Timedelta(days=val_days) + one_h
    train = df.loc[: val_start - gap - one_h]
    val = df.loc[val_start:val_end]
    test = df.loc[test_start:end] if test_days else df.iloc[0:0]
    return train, val, test, val_start


def _y(df, t):
    y = df[TARGET_COLS[t]].to_numpy(dtype=float)
    return y[:, 0] if y.shape[1] == 1 else y


def _fwd(t, y):
    return np.log1p(np.clip(y, 0, None)) if t in LOG_TARGETS else y


def _inv(t, y):
    y = np.expm1(y) if t in LOG_TARGETS else y
    if t in CLIP:
        lo, hi = CLIP[t]
        y = np.clip(y, lo, hi)
    return y


# ----------------------------------------------------------------------------- metrics
def wind_dir_from_uv(u, v):
    """Meteorological 'from' direction in degrees [0, 360)."""
    return np.degrees(np.arctan2(-np.asarray(u), -np.asarray(v))) % 360


def circular_error(a_deg, b_deg):
    return (np.asarray(a_deg) - np.asarray(b_deg) + 180) % 360 - 180


def evaluate(t: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """RMSE / MAE / R² on the original scale. Wind vector -> circular errors of the direction."""
    if t == "wind_vec":
        err = circular_error(wind_dir_from_uv(y_pred[:, 0], y_pred[:, 1]),
                             wind_dir_from_uv(y_true[:, 0], y_true[:, 1]))
        return {"rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err))), "r2": None,
                "n": int(len(err))}
    err = y_pred - y_true
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    out = {"rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err))),
           "r2": float(1 - np.sum(err**2) / ss_tot) if ss_tot > 0 else None, "n": int(len(err))}
    if t == "precip_mm":  # rain events (> 0.1 mm/h): a regression score alone hides rare-event skill
        act, prd = y_true > 0.1, y_pred > 0.1
        tp = int((act & prd).sum())
        out |= {"rain_precision": tp / prd.sum() if prd.sum() else None,
                "rain_recall": tp / act.sum() if act.sum() else None, "rain_events": int(act.sum())}
    return out


def metric_name(t: str) -> str:
    return "wind_dir_deg" if t == "wind_vec" else t


# ----------------------------------------------------------------------------- components
class Component:
    kind = "base"

    def __init__(self, target: str):
        self.target = target
        self.trained_until = None  # last origin used in training (for honest champion checks)

    def fit(self, train: pd.DataFrame):
        raise NotImplementedError

    def predict(self, df: pd.DataFrame, idx: pd.DatetimeIndex) -> np.ndarray:
        raise NotImplementedError

    def describe(self) -> str:
        return self.kind


class Persistence(Component):
    kind = "persistence"

    def fit(self, train):
        self.trained_until = str(train.index.max())
        return self

    def predict(self, df, idx):
        y = df.loc[idx, SOURCE_COLS[self.target]].to_numpy(dtype=float)
        return y[:, 0] if y.shape[1] == 1 else y


class Sklearn(Component):
    """Ridge (scaled, alpha by time-series CV) or Random Forest on the origin-row features."""

    def __init__(self, target, kind="ridge", train_start=None):
        super().__init__(target)
        self.kind = kind
        self.train_start = train_start  # optional later start (AQI regime shift, D12)
        self.features = None
        self.model = None

    def _make(self):
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import RidgeCV
        from sklearn.model_selection import TimeSeriesSplit
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        if self.kind.startswith("ridge"):
            return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12), cv=TimeSeriesSplit(4)))
        return RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=8, max_features=0.5,
                                     n_jobs=-1, random_state=0)

    def fit(self, train):
        d = train if self.train_start is None else train.loc[self.train_start:]
        self.features = feature_list(train)
        X, y = d[self.features], _y(d, self.target)
        ok = X.notna().all(axis=1).to_numpy() & ~np.isnan(y).reshape(len(y), -1).any(axis=1)
        self.model = self._make().fit(X[ok].to_numpy(), _fwd(self.target, y[ok]))
        self.trained_until = str(d.index[ok].max())
        return self

    def predict(self, df, idx):
        X = df.loc[idx, self.features]
        ok = X.notna().all(axis=1).to_numpy()
        shape = (len(idx), 2) if self.target == "wind_vec" else (len(idx),)
        out = np.full(shape, np.nan)
        if ok.any():
            out[ok] = _inv(self.target, self.model.predict(X[ok].to_numpy()))
        return out

    def describe(self):
        return self.kind + (f" (trained from {self.train_start})" if self.train_start else "")


class Sarimax(Component):
    """SARIMAX(1,0,1)(1,0,1,24) with a constant and day-of-year Fourier exog.

    Fitted on the last `fit_days` of training (hourly SARIMAX on 13k points is too slow and
    old regimes would dominate). Forecasts are exact 24-step state-space predictions from the
    filtered state at every origin, computed in one vectorised pass instead of 24 refits.
    """
    kind = "sarimax"
    ORDER, SEASONAL = (1, 0, 1), (1, 0, 1, 24)
    BURN_IN_H = 14 * 24

    def __init__(self, target, fit_days=60):
        super().__init__(target)
        self.fit_days = fit_days
        self.params = {}

    @staticmethod
    def _exog(index):
        doy = index.dayofyear.to_numpy() + index.hour.to_numpy() / 24
        w = 2 * np.pi * doy / 365.25
        return np.column_stack([np.ones(len(index)), np.sin(w), np.cos(w)])

    def _model(self, series):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        return SARIMAX(series.to_numpy(), exog=self._exog(series.index), order=self.ORDER,
                       seasonal_order=self.SEASONAL, trend="n")

    def fit(self, train):
        import warnings

        d = train.iloc[-self.fit_days * 24:]
        for col in SOURCE_COLS[self.target]:
            s = pd.Series(_fwd(self.target, d[col].to_numpy(dtype=float)), index=d.index)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = self._model(s).fit(disp=False, maxiter=60)
            self.params[col] = res.params
        self.trained_until = str(d.index.max())
        return self

    def _forecast_series(self, col, df, idx):
        start = idx.min() - pd.Timedelta(hours=self.BURN_IN_H)
        span = df.loc[start: idx.max() + pd.Timedelta(hours=HORIZON_H)]
        s = pd.Series(_fwd(self.target, span[col].to_numpy(dtype=float)), index=span.index)
        fr = self._model(s).filter(self.params[col]).filter_results
        a = fr.filtered_state                      # (k, n): state at t given data up to t
        T = fr.transition[:, :, 0]
        c = fr.state_intercept[:, 0][:, None]
        for _ in range(HORIZON_H):                 # a_{t+24|t}
            a = T @ a + c
        Z = fr.design[0, :, 0]
        d = fr.obs_intercept[0]                    # exog * beta, known for future times
        pos = span.index.get_indexer(idx)
        out = Z @ a[:, pos] + d[pos + HORIZON_H]
        return out

    def predict(self, df, idx):
        need_end = idx.max() + pd.Timedelta(hours=HORIZON_H)
        if need_end > df.index.max():  # future rows: extend the index with NaN (unknown) values
            ext = pd.date_range(df.index.max() + pd.Timedelta(hours=1), need_end, freq="h", name="timestamp")
            df = pd.concat([df, pd.DataFrame(index=ext, columns=df.columns, dtype=float)])
        cols = [self._forecast_series(c, df, idx) for c in SOURCE_COLS[self.target]]
        out = np.column_stack(cols) if len(cols) == 2 else cols[0]
        return out if self.target == "wind_vec" else _inv(self.target, out)


# ----------------------------------------------------------------------------- LSTM
LSTM_INPUTS = ["aqi", "pm2_5", "pm10", "o3", "no2", "temperature_c", "humidity_pct", "precip_mm",
               "rain_prob", "uv_index", "wind_speed_ms", "wind_u", "wind_v", "pressure_hpa", "cloud_pct",
               "omaq_aqi", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
               # day-ahead NWP for t+24 (D14)
               "nwp24_temperature_c", "nwp24_humidity_pct", "nwp24_precip_mm", "nwp24_wind_speed_ms",
               "nwp24_wind_u", "nwp24_wind_v", "nwp24_pressure_hpa", "nwp24_cloud_pct", "nwp24_shortwave_wm2"]
LOG_INPUTS = {"aqi", "pm2_5", "pm10", "precip_mm", "omaq_aqi", "nwp24_precip_mm"}
LSTM_OUTPUTS = ["aqi", "temperature_c", "precip_mm", "rain_prob", "humidity_pct", "uv_index",
                "wind_speed_ms", "wind_u", "wind_v"]


class LSTMNet:
    """Multi-output LSTM over a 48 h window. Trained once, shared by every target's component."""
    WINDOW = 48

    def __init__(self, hidden=64, epochs=30, patience=5, lr=1e-3, batch=256, seed=0):
        self.hp = dict(hidden=hidden, epochs=epochs, patience=patience, lr=lr, batch=batch, seed=seed)
        self.state = None
        self.x_mu = self.x_sd = self.y_mu = self.y_sd = None
        self.trained_until = None
        self.history = []
        self.inputs = list(LSTM_INPUTS)

    def _inputs(self, df):
        x = df.reindex(columns=self.inputs).to_numpy(dtype=np.float32).copy()
        for j, c in enumerate(self.inputs):
            if c in LOG_INPUTS:
                x[:, j] = np.log1p(np.clip(x[:, j], 0, None))
        return x

    def _targets(self, df):
        cols = [f"target_{c}" for c in LSTM_OUTPUTS]
        y = df.reindex(columns=cols).to_numpy(dtype=np.float32).copy()
        for j, c in enumerate(LSTM_OUTPUTS):
            if c in LOG_TARGETS:
                y[:, j] = np.log1p(np.clip(y[:, j], 0, None))
        return y

    def _windows(self, x, pos):
        """(len(pos), WINDOW, n_features) windows ending at each position; NaN-containing ones flagged."""
        w = self.WINDOW
        valid = pos >= w - 1
        p = np.where(valid, pos, w - 1)
        offs = np.arange(-w + 1, 1)
        win = x[p[:, None] + offs[None, :]]
        valid &= ~np.isnan(win).any(axis=(1, 2))
        return np.nan_to_num(win), valid

    def _net(self, n_in):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.lstm = nn.LSTM(n_in, self.hp["hidden"], batch_first=True)
                s.head = nn.Sequential(nn.Linear(self.hp["hidden"], 64), nn.ReLU(), nn.Linear(64, len(LSTM_OUTPUTS)))

            def forward(s, x):
                out, _ = s.lstm(x)
                return s.head(out[:, -1])

        return Net()

    def fit(self, train):
        import torch

        torch.manual_seed(self.hp["seed"])
        np.random.seed(self.hp["seed"])
        # same coverage rule as the tabular models: skip inputs that are mostly empty here
        self.inputs = [c for c in LSTM_INPUTS if c in train and train[c].notna().mean() >= MIN_FEATURE_COVERAGE]
        x, y = self._inputs(train), self._targets(train)
        self.x_mu, self.x_sd = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6
        self.y_mu, self.y_sd = np.nanmean(y, 0), np.nanstd(y, 0) + 1e-6
        xs, ys = (x - self.x_mu) / self.x_sd, (y - self.y_mu) / self.y_sd
        pos = np.arange(len(train))
        win, ok = self._windows(xs, pos)
        ok &= ~np.isnan(ys).all(axis=1)
        win, ys = win[ok], ys[ok]
        n_es = max(int(len(win) * 0.1), 1)  # last 10% (chronological) for early stopping
        Xtr, Ytr = torch.tensor(win[:-n_es]), torch.tensor(ys[:-n_es])
        Xes, Yes = torch.tensor(win[-n_es:]), torch.tensor(ys[-n_es:])
        net = self._net(xs.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=self.hp["lr"])

        def masked_mse(p, t):
            m = ~torch.isnan(t)
            return ((p - torch.nan_to_num(t))[m] ** 2).mean()

        best, best_state, bad = np.inf, None, 0
        for ep in range(self.hp["epochs"]):
            net.train()
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(Xtr), self.hp["batch"]):
                b = perm[i:i + self.hp["batch"]]
                opt.zero_grad()
                loss = masked_mse(net(Xtr[b]), Ytr[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                es = float(masked_mse(net(Xes), Yes))
            self.history.append(es)
            if es < best - 1e-4:
                best, bad = es, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.hp["patience"]:
                    break
        if best_state is None:
            raise RuntimeError("LSTM training produced no finite early-stopping loss")
        self.state = best_state
        self.n_inputs = xs.shape[1]
        self.trained_until = str(train.index.max())
        log.info("LSTM: %d epochs, best early-stop loss %.4f", len(self.history), best)
        return self

    def predict_all(self, df, idx) -> np.ndarray:
        """(len(idx), len(LSTM_OUTPUTS)) on the original scale, NaN where the window is incomplete."""
        import torch

        net = self._net(self.n_inputs)
        net.load_state_dict(self.state)
        net.eval()
        x = (self._inputs(df) - self.x_mu) / self.x_sd
        pos = df.index.get_indexer(idx)
        win, ok = self._windows(x, pos)
        out = np.full((len(idx), len(LSTM_OUTPUTS)), np.nan, dtype=float)
        if ok.any():
            with torch.no_grad():
                p = net(torch.tensor(win[ok])).numpy() * self.y_sd + self.y_mu
            out[ok] = p
        return out


class LSTMComponent(Component):
    kind = "lstm"

    def __init__(self, target, net: LSTMNet):
        super().__init__(target)
        self.net = net
        self.trained_until = net.trained_until

    def fit(self, train):  # the shared net is trained once, outside
        return self

    def predict(self, df, idx):
        p = self.net.predict_all(df, idx)
        if self.target == "wind_vec":
            return p[:, [LSTM_OUTPUTS.index("wind_u"), LSTM_OUTPUTS.index("wind_v")]]
        return _inv(self.target, p[:, LSTM_OUTPUTS.index(self.target)])
