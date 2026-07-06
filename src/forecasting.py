from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

import numpy as np
import pandas as pd


TARGET_HINTS = (
    "负荷",
    "load",
    "电价",
    "price",
    "lmp",
    "demand",
    "power",
    "value",
)


@dataclass
class PreparedSeries:
    series: pd.Series
    raw_rows: int
    clean_rows: int
    missing_rows_added: int
    duplicated_timestamps: int
    target_column: str
    datetime_source: str
    freq: pd.DateOffset


@dataclass
class FeatureSpec:
    lags: list[int]
    roll_windows: list[int]
    freq: pd.DateOffset
    start_time: pd.Timestamp
    train_length: int


class RidgeRegressor:
    display_name = "岭回归"

    def __init__(self, alpha: float = 5.0) -> None:
        self.alpha = alpha
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.coef: np.ndarray | None = None

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "RidgeRegressor":
        self.x_mean = x_train.mean(axis=0)
        self.x_std = x_train.std(axis=0)
        self.x_std[self.x_std < 1e-8] = 1.0
        x_scaled = (x_train - self.x_mean) / self.x_std
        design = np.c_[np.ones(len(x_scaled)), x_scaled]
        penalty = np.eye(design.shape[1]) * self.alpha
        penalty[0, 0] = 0.0
        xtx = design.T @ design
        xty = design.T @ y_train
        self.coef = np.linalg.solve(xtx + penalty, xty)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.x_mean is None or self.x_std is None or self.coef is None:
            raise RuntimeError("model is not fitted")
        x_scaled = (x - self.x_mean) / self.x_std
        design = np.c_[np.ones(len(x_scaled)), x_scaled]
        return design @ self.coef


class KNNRegressor:
    display_name = "KNN 相似日"

    def __init__(self, k: int = 36, max_train_rows: int = 18000) -> None:
        self.k = k
        self.max_train_rows = max_train_rows
        self.x_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "KNNRegressor":
        if len(x_train) > self.max_train_rows:
            keep = np.r_[0 : len(x_train) : max(1, len(x_train) // 4000), len(x_train) - self.max_train_rows : len(x_train)]
            keep = np.unique(np.clip(keep, 0, len(x_train) - 1))
            x_train = x_train[keep]
            y_train = y_train[keep]
        self.x_mean = x_train.mean(axis=0)
        self.x_std = x_train.std(axis=0)
        self.x_std[self.x_std < 1e-8] = 1.0
        self.x_train = (x_train - self.x_mean) / self.x_std
        self.y_train = y_train
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.x_train is None or self.y_train is None or self.x_mean is None or self.x_std is None:
            raise RuntimeError("model is not fitted")
        x_scaled = (x - self.x_mean) / self.x_std
        out: list[np.ndarray] = []
        k = min(self.k, len(self.x_train))
        for start in range(0, len(x_scaled), 256):
            chunk = x_scaled[start : start + 256]
            distances = ((chunk[:, None, :] - self.x_train[None, :, :]) ** 2).sum(axis=2)
            nn = np.argpartition(distances, kth=k - 1, axis=1)[:, :k]
            weights = 1.0 / (np.take_along_axis(distances, nn, axis=1) + 1e-6)
            preds = (self.y_train[nn] * weights).sum(axis=1) / weights.sum(axis=1)
            out.append(preds)
        return np.concatenate(out)


class NumpyMLPRegressor:
    display_name = "MLP 神经网络"

    def __init__(
        self,
        hidden: tuple[int, int] = (64, 32),
        epochs: int = 60,
        learning_rate: float = 0.006,
        batch_size: int = 256,
        l2: float = 1e-4,
        patience: int = 10,
        seed: int = 42,
    ) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.l2 = l2
        self.patience = patience
        self.seed = seed
        self.x_mean: np.ndarray | None = None
        self.x_std: np.ndarray | None = None
        self.y_mean = 0.0
        self.y_std = 1.0
        self.weights: dict[str, np.ndarray] = {}
        self.training_history: list[dict[str, float]] = []

    def _init_weights(self, n_features: int) -> None:
        rng = np.random.default_rng(self.seed)
        h1, h2 = self.hidden
        self.weights = {
            "w1": rng.normal(0, np.sqrt(2 / n_features), size=(n_features, h1)),
            "b1": np.zeros(h1),
            "w2": rng.normal(0, np.sqrt(2 / h1), size=(h1, h2)),
            "b2": np.zeros(h2),
            "w3": rng.normal(0, np.sqrt(2 / h2), size=(h2, 1)),
            "b3": np.zeros(1),
        }

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(x, 0.0)

    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        w = self.weights
        z1 = x @ w["w1"] + w["b1"]
        a1 = self._relu(z1)
        z2 = a1 @ w["w2"] + w["b2"]
        a2 = self._relu(z2)
        y_hat = a2 @ w["w3"] + w["b3"]
        cache = {"x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2}
        return y_hat[:, 0], cache

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "NumpyMLPRegressor":
        self.x_mean = x_train.mean(axis=0)
        self.x_std = x_train.std(axis=0)
        self.x_std[self.x_std < 1e-8] = 1.0
        self.y_mean = float(y_train.mean())
        self.y_std = float(y_train.std() if y_train.std() > 1e-8 else 1.0)
        x = (x_train - self.x_mean) / self.x_std
        y = (y_train - self.y_mean) / self.y_std
        x_val_s = None if x_val is None else (x_val - self.x_mean) / self.x_std
        y_val_s = None if y_val is None else (y_val - self.y_mean) / self.y_std

        self._init_weights(x.shape[1])
        adam_m = {k: np.zeros_like(v) for k, v in self.weights.items()}
        adam_v = {k: np.zeros_like(v) for k, v in self.weights.items()}
        best_weights = {k: v.copy() for k, v in self.weights.items()}
        best_loss = np.inf
        stale_epochs = 0
        step = 0
        rng = np.random.default_rng(self.seed)

        for epoch in range(1, self.epochs + 1):
            order = rng.permutation(len(x))
            for start in range(0, len(x), self.batch_size):
                idx = order[start : start + self.batch_size]
                xb = x[idx]
                yb = y[idx]
                pred, cache = self._forward(xb)
                n = len(xb)
                grad_pred = 2.0 * (pred - yb) / n

                dw3 = cache["a2"].T @ grad_pred[:, None] + self.l2 * self.weights["w3"]
                db3 = np.array([grad_pred.sum()])
                da2 = grad_pred[:, None] @ self.weights["w3"].T
                dz2 = da2 * (cache["z2"] > 0)
                dw2 = cache["a1"].T @ dz2 + self.l2 * self.weights["w2"]
                db2 = dz2.sum(axis=0)
                da1 = dz2 @ self.weights["w2"].T
                dz1 = da1 * (cache["z1"] > 0)
                dw1 = cache["x"].T @ dz1 + self.l2 * self.weights["w1"]
                db1 = dz1.sum(axis=0)
                grads = {"w1": dw1, "b1": db1, "w2": dw2, "b2": db2, "w3": dw3, "b3": db3}

                step += 1
                for key, grad in grads.items():
                    adam_m[key] = 0.9 * adam_m[key] + 0.1 * grad
                    adam_v[key] = 0.999 * adam_v[key] + 0.001 * (grad**2)
                    m_hat = adam_m[key] / (1 - 0.9**step)
                    v_hat = adam_v[key] / (1 - 0.999**step)
                    self.weights[key] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + 1e-8)

            train_pred, _ = self._forward(x)
            train_loss = float(np.mean((train_pred - y) ** 2))
            if x_val_s is not None and y_val_s is not None and len(x_val_s) > 0:
                val_pred, _ = self._forward(x_val_s)
                val_loss = float(np.mean((val_pred - y_val_s) ** 2))
            else:
                val_loss = train_loss
            self.training_history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})

            if val_loss < best_loss - 1e-5:
                best_loss = val_loss
                best_weights = {k: v.copy() for k, v in self.weights.items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience:
                    break

        self.weights = best_weights
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self.x_mean is None or self.x_std is None:
            raise RuntimeError("model is not fitted")
        x_scaled = (x - self.x_mean) / self.x_std
        y_scaled, _ = self._forward(x_scaled)
        return y_scaled * self.y_std + self.y_mean


def list_data_files(root: str | Path = ".") -> list[Path]:
    root = Path(root)
    files: list[Path] = []
    for pattern in ("*.csv", "*.CSV", "*.xlsx", "*.xls"):
        files.extend(root.glob(pattern))
    return sorted(files)


def read_table(source: str | Path | BinaryIO) -> pd.DataFrame:
    name = str(getattr(source, "name", source)).lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(source)
    encodings = ("utf-8-sig", "gbk", "utf-8", "latin1")
    last_error: Exception | None = None
    for encoding in encodings:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, encoding=encoding)
        except Exception as exc:  # pragma: no cover - used for encoding fallbacks
            last_error = exc
    if last_error is not None:
        raise last_error
    raise ValueError("unsupported table source")


def infer_target_column(df: pd.DataFrame) -> str:
    numeric_cols = [col for col in df.columns if pd.to_numeric(df[col], errors="coerce").notna().sum() > 0]
    for hint in TARGET_HINTS:
        for col in numeric_cols:
            if hint.lower() in str(col).lower():
                return str(col)
    if not numeric_cols:
        raise ValueError("没有找到可预测的数值列")
    return str(numeric_cols[-1])


def infer_datetime_candidates(df: pd.DataFrame) -> list[str]:
    candidates: list[str] = []
    for col in df.columns:
        name = str(col).lower()
        if any(token in name for token in ("datetime", "timestamp", "date", "time", "日期", "时间")):
            candidates.append(str(col))
    return candidates


def _parse_datetime(values: Iterable[object], dayfirst: bool = False) -> pd.Series:
    raw = pd.Series(values).astype("string")
    for kwargs in ({"format": "mixed"}, {}):
        try:
            parsed = pd.to_datetime(raw, errors="coerce", dayfirst=dayfirst, **kwargs)
        except (TypeError, ValueError):
            continue
        if parsed.notna().mean() >= 0.8:
            return parsed
    return pd.to_datetime(raw, errors="coerce", dayfirst=dayfirst)


def _day_month_match_score(parsed: pd.Series, df: pd.DataFrame) -> float:
    day_col = next((c for c in df.columns if str(c).lower() in {"日", "day", "dd"}), None)
    month_col = next((c for c in df.columns if str(c).lower() in {"月", "month", "mm"}), None)
    if day_col is None or month_col is None:
        return -1.0
    day = pd.to_numeric(df[day_col], errors="coerce")
    month = pd.to_numeric(df[month_col], errors="coerce")
    valid = parsed.notna() & day.notna() & month.notna()
    if valid.sum() == 0:
        return -1.0
    return float(((parsed.dt.day == day) & (parsed.dt.month == month) & valid).sum() / valid.sum())


def infer_datetime(df: pd.DataFrame, selected: str | None = None) -> tuple[pd.Series, str]:
    cols = {str(c): c for c in df.columns}
    if selected and selected in cols:
        return _parse_datetime(df[cols[selected]]), selected

    date_col = next((c for c in df.columns if str(c).lower() in {"日期", "date", "day_date"}), None)
    time_col = next((c for c in df.columns if str(c).lower() in {"时间", "time", "hour"}), None)
    if date_col is not None and time_col is not None:
        combined = df[date_col].astype("string").str.strip() + " " + df[time_col].astype("string").str.strip()
        month_first = _parse_datetime(combined, dayfirst=False)
        day_first = _parse_datetime(combined, dayfirst=True)
        parsed = day_first if _day_month_match_score(day_first, df) > _day_month_match_score(month_first, df) else month_first
        return parsed, f"{date_col}+{time_col}"

    candidates = infer_datetime_candidates(df)
    for candidate in candidates:
        parsed = _parse_datetime(df[candidate])
        if parsed.notna().mean() >= 0.8:
            return parsed, candidate

    col_map = {str(c).lower(): c for c in df.columns}
    year_col = next((col_map[k] for k in ("年", "year", "yyyy") if k in col_map), None)
    month_col = next((col_map[k] for k in ("月", "month", "mm") if k in col_map), None)
    day_col = next((col_map[k] for k in ("日", "day", "dd") if k in col_map), None)
    hour_col = next((col_map[k] for k in ("小时", "hour", "hh") if k in col_map), None)
    if year_col is not None and month_col is not None and day_col is not None:
        parts = {
            "year": pd.to_numeric(df[year_col], errors="coerce"),
            "month": pd.to_numeric(df[month_col], errors="coerce"),
            "day": pd.to_numeric(df[day_col], errors="coerce"),
        }
        if hour_col is not None:
            parts["hour"] = pd.to_numeric(df[hour_col], errors="coerce").fillna(0)
        return pd.to_datetime(pd.DataFrame(parts), errors="coerce"), "year/month/day/hour"

    raise ValueError("没有找到时间列，请提供日期/时间或 datetime/timestamp 字段")


def infer_offset(index: pd.DatetimeIndex) -> pd.DateOffset:
    freq = pd.infer_freq(index)
    if freq:
        return pd.tseries.frequencies.to_offset(freq)
    diffs = pd.Series(index).diff().dropna()
    if diffs.empty:
        return pd.tseries.frequencies.to_offset("h")
    median_delta = diffs.median()
    return pd.tseries.frequencies.to_offset(median_delta)


def prepare_series(
    df: pd.DataFrame,
    target_column: str | None = None,
    datetime_column: str | None = None,
) -> PreparedSeries:
    raw_rows = len(df)
    df = df.dropna(how="all").copy()
    if target_column is None:
        target_column = infer_target_column(df)
    datetime_values, source = infer_datetime(df, datetime_column)
    values = pd.to_numeric(df[target_column], errors="coerce")
    work = pd.DataFrame({"ds": datetime_values, "y": values}).dropna()
    work = work.sort_values("ds")
    duplicated = int(work["ds"].duplicated().sum())
    work = work.groupby("ds", as_index=False)["y"].mean()
    work = work.set_index("ds")

    if len(work) < 30:
        raise ValueError("有效数据太少，至少需要 30 个时间点")

    freq = infer_offset(pd.DatetimeIndex(work.index))
    full_index = pd.date_range(work.index.min(), work.index.max(), freq=freq)
    missing_added = max(0, len(full_index) - len(work))
    work = work.reindex(full_index)
    work["y"] = work["y"].interpolate(method="time").ffill().bfill()
    series = work["y"].astype(float)
    series.name = target_column

    return PreparedSeries(
        series=series,
        raw_rows=raw_rows,
        clean_rows=len(series),
        missing_rows_added=missing_added,
        duplicated_timestamps=duplicated,
        target_column=target_column,
        datetime_source=source,
        freq=freq,
    )


def periods_per_day(freq: pd.DateOffset) -> int:
    delta = pd.Timedelta(freq)
    seconds = max(delta.total_seconds(), 1)
    if seconds >= 86400:
        return 1
    return max(1, int(round(86400 / seconds)))


def default_feature_spec(series: pd.Series, freq: pd.DateOffset) -> FeatureSpec:
    ppd = periods_per_day(freq)
    ppw = ppd * 7
    lag_candidates = [1, 2, 3, ppd, ppd * 2, ppd * 3, ppw, ppw + ppd]
    max_allowed = max(2, len(series) // 3)
    lags = sorted({int(lag) for lag in lag_candidates if 1 <= int(lag) <= max_allowed})
    roll_candidates = [ppd, ppd * 2, ppw]
    roll_windows = sorted({int(w) for w in roll_candidates if 2 <= int(w) <= max_allowed})
    return FeatureSpec(lags=lags, roll_windows=roll_windows, freq=freq, start_time=series.index[0], train_length=len(series))


def calendar_features(timestamp: pd.Timestamp, step: int, train_length: int) -> list[float]:
    hour = timestamp.hour + timestamp.minute / 60
    dow = timestamp.dayofweek
    doy = timestamp.dayofyear
    month = timestamp.month
    return [
        np.sin(2 * np.pi * hour / 24),
        np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7),
        np.cos(2 * np.pi * dow / 7),
        np.sin(2 * np.pi * doy / 366),
        np.cos(2 * np.pi * doy / 366),
        np.sin(2 * np.pi * month / 12),
        np.cos(2 * np.pi * month / 12),
        1.0 if dow >= 5 else 0.0,
        step / max(train_length, 1),
    ]


def feature_names(spec: FeatureSpec) -> list[str]:
    names = [f"lag_{lag}" for lag in spec.lags]
    for window in spec.roll_windows:
        names.extend([f"roll_mean_{window}", f"roll_std_{window}"])
    names.extend(["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "month_sin", "month_cos", "is_weekend", "trend"])
    return names


def _row_features(values: np.ndarray, timestamp: pd.Timestamp, step: int, spec: FeatureSpec) -> list[float]:
    feats: list[float] = []
    for lag in spec.lags:
        feats.append(float(values[step - lag] if step - lag >= 0 else values[0]))
    for window in spec.roll_windows:
        start = max(0, step - window)
        window_values = values[start:step]
        if len(window_values) == 0:
            window_values = values[:1]
        feats.append(float(np.mean(window_values)))
        feats.append(float(np.std(window_values)))
    feats.extend(calendar_features(timestamp, step, spec.train_length))
    return feats


def make_supervised(series: pd.Series, spec: FeatureSpec) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    values = series.to_numpy(dtype=float)
    max_history = max(spec.lags + spec.roll_windows)
    rows: list[list[float]] = []
    y: list[float] = []
    times: list[pd.Timestamp] = []
    for i in range(max_history, len(series)):
        rows.append(_row_features(values, pd.Timestamp(series.index[i]), i, spec))
        y.append(float(values[i]))
        times.append(pd.Timestamp(series.index[i]))
    return np.asarray(rows, dtype=float), np.asarray(y, dtype=float), pd.DatetimeIndex(times)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    scale = max(float(np.nanmedian(np.abs(y_true))), 1e-6)
    mape_mask = np.abs(y_true) > 0.05 * scale
    mape = float(np.mean(np.abs(err[mape_mask]) / np.abs(y_true[mape_mask])) * 100) if mape_mask.any() else np.nan
    wape = float(np.sum(np.abs(err)) / max(np.sum(np.abs(y_true)), 1e-6) * 100)
    smape = float(np.mean(2 * np.abs(err) / np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-6)) * 100)
    r2 = float(1 - np.sum(err**2) / max(np.sum((y_true - y_true.mean()) ** 2), 1e-9))
    return {"MAE": mae, "RMSE": rmse, "MAPE%": mape, "WAPE%": wape, "sMAPE%": smape, "R2": r2}


def seasonal_validation_predictions(series: pd.Series, index: pd.DatetimeIndex, seasonal_lag: int) -> np.ndarray:
    lagged = series.shift(seasonal_lag).reindex(index)
    fallback = series.shift(1).reindex(index)
    preds = lagged.fillna(fallback).fillna(series.median())
    return preds.to_numpy(dtype=float)


def recursive_model_forecast(model: object, series: pd.Series, horizon: int, spec: FeatureSpec) -> pd.Series:
    history_values = list(series.to_numpy(dtype=float))
    times = pd.date_range(series.index[-1] + spec.freq, periods=horizon, freq=spec.freq)
    preds: list[float] = []
    for ts in times:
        values = np.asarray(history_values, dtype=float)
        row = np.asarray([_row_features(values, pd.Timestamp(ts), len(values), spec)], dtype=float)
        pred = float(model.predict(row)[0])
        preds.append(pred)
        history_values.append(pred)
    return pd.Series(preds, index=times, name="forecast")


def recursive_seasonal_forecast(series: pd.Series, horizon: int, seasonal_lag: int, freq: pd.DateOffset) -> pd.Series:
    history = list(series.to_numpy(dtype=float))
    times = pd.date_range(series.index[-1] + freq, periods=horizon, freq=freq)
    preds: list[float] = []
    for _ in range(horizon):
        pred = float(history[-seasonal_lag] if len(history) >= seasonal_lag else history[-1])
        preds.append(pred)
        history.append(pred)
    return pd.Series(preds, index=times, name="forecast")


def build_model(model_key: str, mlp_epochs: int) -> object:
    if model_key == "ridge":
        return RidgeRegressor(alpha=5.0)
    if model_key == "knn":
        return KNNRegressor(k=36)
    if model_key == "mlp":
        return NumpyMLPRegressor(epochs=mlp_epochs)
    raise ValueError(f"unknown model: {model_key}")


MODEL_LABELS = {
    "seasonal": "季节基线",
    "ridge": "岭回归",
    "knn": "KNN 相似日",
    "mlp": "MLP 神经网络",
}


def run_forecast_pipeline(
    series: pd.Series,
    freq: pd.DateOffset,
    horizon: int,
    validation_size: int,
    selected_models: list[str],
    mlp_epochs: int = 60,
) -> dict[str, object]:
    spec = default_feature_spec(series, freq)
    x, y, idx = make_supervised(series, spec)
    if len(x) < 40:
        raise ValueError("特征样本太少，请增加历史数据长度")
    validation_size = int(np.clip(validation_size, 12, max(12, len(x) // 2)))
    validation_size = min(validation_size, len(x) - 20)
    split = len(x) - validation_size
    x_train, x_val = x[:split], x[split:]
    y_train, y_val = y[:split], y[split:]
    idx_val = idx[split:]

    ppd = periods_per_day(freq)
    seasonal_lag = ppd * 7 if len(series) > ppd * 14 else ppd
    seasonal_lag = max(1, min(seasonal_lag, len(series) // 2))

    models: dict[str, object] = {}
    val_predictions: dict[str, np.ndarray] = {}
    future_predictions: dict[str, pd.Series] = {}
    metrics_rows: list[dict[str, float | str]] = []

    if "seasonal" in selected_models:
        pred = seasonal_validation_predictions(series, idx_val, seasonal_lag)
        val_predictions["seasonal"] = pred
        future_predictions["seasonal"] = recursive_seasonal_forecast(series, horizon, seasonal_lag, freq)
        row = {"model": MODEL_LABELS["seasonal"], **regression_metrics(y_val, pred)}
        metrics_rows.append(row)

    for key in [m for m in selected_models if m in {"ridge", "knn", "mlp"}]:
        model = build_model(key, mlp_epochs)
        model.fit(x_train, y_train, x_val, y_val)
        models[key] = model
        pred = model.predict(x_val)
        val_predictions[key] = pred
        future_predictions[key] = recursive_model_forecast(model, series, horizon, spec)
        row = {"model": MODEL_LABELS[key], **regression_metrics(y_val, pred)}
        metrics_rows.append(row)

    if not val_predictions:
        raise ValueError("至少选择一个模型")

    errors = {key: regression_metrics(y_val, pred)["MAE"] for key, pred in val_predictions.items()}
    inv = np.array([1 / max(errors[key], 1e-6) for key in val_predictions], dtype=float)
    weights = inv / inv.sum()
    keys = list(val_predictions)
    ensemble_val = np.sum([val_predictions[key] * weights[i] for i, key in enumerate(keys)], axis=0)
    ensemble_future = np.sum([future_predictions[key].to_numpy() * weights[i] for i, key in enumerate(keys)], axis=0)
    future_index = next(iter(future_predictions.values())).index
    val_predictions["ensemble"] = ensemble_val
    future_predictions["ensemble"] = pd.Series(ensemble_future, index=future_index, name="forecast")
    metrics_rows.append({"model": "验证集加权集成", **regression_metrics(y_val, ensemble_val)})

    residuals = y_val - ensemble_val
    lower_resid = float(np.quantile(residuals, 0.1))
    upper_resid = float(np.quantile(residuals, 0.9))
    forecast_df = pd.DataFrame(
        {
            "时间": future_index,
            "预测值": ensemble_future,
            "下界P10": ensemble_future + lower_resid,
            "上界P90": ensemble_future + upper_resid,
        }
    )
    validation_df = pd.DataFrame({"时间": idx_val, "实际值": y_val})
    for key, pred in val_predictions.items():
        validation_df[MODEL_LABELS.get(key, "验证集加权集成")] = pred

    weight_df = pd.DataFrame(
        {
            "model": [MODEL_LABELS.get(key, key) for key in keys],
            "weight": weights,
            "validation_MAE": [errors[key] for key in keys],
        }
    ).sort_values("weight", ascending=False)

    return {
        "spec": spec,
        "metrics": pd.DataFrame(metrics_rows).sort_values("MAE"),
        "weights": weight_df,
        "forecast": forecast_df,
        "validation": validation_df,
        "feature_names": feature_names(spec),
        "selected_model_keys": selected_models,
        "seasonal_lag": seasonal_lag,
        "validation_size": validation_size,
    }
