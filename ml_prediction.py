from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegressionResult:
    y_true: np.ndarray
    y_pred: np.ndarray
    t_true: np.ndarray
    metrics: dict[str, float]


def make_lagged_supervised(
    df: pd.DataFrame,
    *,
    feature_channels: list[str],
    target_channel: str,
    n_lags: int,
    horizon: int,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    Build a supervised dataset for time series regression.

    X: lagged values of feature_channels at times t, t-1, ..., t-(n_lags-1)
    y: target_channel at time t + horizon
    t_y: time value corresponding to y
    """
    if n_lags < 1:
        raise ValueError("n_lags must be >= 1")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    if "t" not in df.columns:
        raise ValueError('df must include a time column "t"')
    if target_channel not in df.columns:
        raise ValueError(f"target_channel not found: {target_channel}")

    use_ch = [c for c in feature_channels if c in df.columns and c != "t"]
    if not use_ch:
        raise ValueError("No valid feature channels were provided.")

    base = df[["t", target_channel] + use_ch].copy()

    X_parts: list[pd.DataFrame] = []
    for lag in range(n_lags):
        shifted = base[use_ch].shift(lag)
        shifted.columns = [f"{c}_lag{lag}" for c in use_ch]
        X_parts.append(shifted)

    X = pd.concat(X_parts, axis=1)
    y = base[target_channel].shift(-horizon)
    t_y = base["t"].shift(-horizon)

    keep = X.notna().all(axis=1) & y.notna() & t_y.notna()
    return X.loc[keep], y.loc[keep], t_y.loc[keep]


def train_and_predict(
    X: pd.DataFrame,
    y: pd.Series,
    t_y: pd.Series,
    *,
    model_type: str,
    train_frac: float,
    random_state: int = 0,
) -> RegressionResult:
    """
    Time-ordered split: first train_frac is train, remainder is test.
    Returns predictions on the test split.
    """
    if not (0.5 <= train_frac <= 0.95):
        raise ValueError("train_frac should be in [0.5, 0.95]")

    n = len(X)
    if n < 50:
        raise ValueError("Not enough samples for ML (need at least ~50 after lagging).")

    split = int(round(n * train_frac))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    t_test = t_y.iloc[split:]

    try:
        from sklearn.linear_model import LinearRegression
        from sklearn.ensemble import RandomForestRegressor
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "scikit-learn is required for ML prediction. Install it with: pip install scikit-learn"
        ) from e

    if model_type == "linear":
        model = LinearRegression()
    elif model_type == "rf":
        model = RandomForestRegressor(
            n_estimators=300,
            random_state=random_state,
            n_jobs=-1,
            min_samples_leaf=2,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.fit(X_train.to_numpy(), y_train.to_numpy())
    y_pred = model.predict(X_test.to_numpy())

    yt = y_test.to_numpy(dtype=float)
    yp = y_pred.astype(float)
    err = yp - yt
    mae = float(np.nanmean(np.abs(err)))
    rmse = float(np.sqrt(np.nanmean(err * err)))

    # R^2 may be negative; handle constant targets gracefully
    denom = float(np.nanvar(yt))
    r2 = float("nan") if denom == 0 else float(1.0 - np.nanvar(err) / denom)

    return RegressionResult(
        y_true=yt,
        y_pred=yp,
        t_true=t_test.to_numpy(dtype=float),
        metrics={"mae": mae, "rmse": rmse, "r2": r2},
    )

