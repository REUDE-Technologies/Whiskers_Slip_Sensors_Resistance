from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_df(
    df: pd.DataFrame,
    channels: list[str],
    *,
    mode: str,
    baseline_range_s: tuple[float, float],
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Return (df_with_channels_normalized, R0_per_channel)."""
    if mode == "none":
        return df.copy(), {c: float("nan") for c in channels}

    t0, t1 = baseline_range_s
    base = df[(df["t"] >= t0) & (df["t"] <= t1)]
    if base.empty:
        base = df.iloc[: max(3, min(25, len(df)))]

    r0: dict[str, float] = {}
    out = df.copy()
    for c in channels:
        if c not in out.columns:
            r0[c] = float("nan")
            continue
        v0 = float(np.nanmedian(base[c].to_numpy(dtype=float)))
        r0[c] = v0
        if not np.isfinite(v0) or v0 == 0:
            out[c] = np.nan
            continue
        if mode == "ratio":
            out[c] = out[c] / v0
        elif mode == "frac":
            out[c] = (out[c] - v0) / v0
        else:
            raise ValueError(f"Unknown normalization mode: {mode}")
    return out, r0


def window_features(
    df: pd.DataFrame,
    *,
    dataset_name: str,
    channels: list[str],
    window_s: float,
    step_s: float,
) -> pd.DataFrame:
    t = df["t"].to_numpy(dtype=float)
    if t.size < 3:
        return pd.DataFrame()

    dt = float(np.nanmedian(np.diff(t[np.isfinite(t)])))
    if not np.isfinite(dt) or dt <= 0:
        return pd.DataFrame()

    w = max(3, int(round(window_s / dt)))
    step = max(1, int(round(step_s / dt)))

    # Precompute derivatives
    ddf = df.copy()
    for c in channels:
        if c in ddf.columns:
            ddf[c] = np.gradient(ddf[c].to_numpy(dtype=float), dt)

    finger_map = {
        "F1": ["CH1", "CH2", "CH3"],
        "F2": ["CH4", "CH5", "CH6"],
        "F3": ["CH7", "CH8", "CH9"],
    }

    rows: list[dict[str, float | str]] = []
    for start in range(0, len(df) - w + 1, step):
        end = start + w
        seg = df.iloc[start:end]
        dseg = ddf.iloc[start:end]

        r: dict[str, float | str] = {
            "dataset": dataset_name,
            "t_start": float(seg["t"].iloc[0]),
            "t_end": float(seg["t"].iloc[-1]),
        }

        for c in channels:
            if c not in seg.columns:
                continue
            x = seg[c].to_numpy(dtype=float)
            dx = dseg[c].to_numpy(dtype=float)
            r[f"{c}__mean"] = float(np.nanmean(x))
            r[f"{c}__std"] = float(np.nanstd(x))
            r[f"{c}__rms"] = float(np.sqrt(np.nanmean(x * x)))
            r[f"{c}__min"] = float(np.nanmin(x))
            r[f"{c}__max"] = float(np.nanmax(x))
            r[f"{c}__ptp"] = float(np.nanmax(x) - np.nanmin(x))
            r[f"{c}__abs_d_mean"] = float(np.nanmean(np.abs(dx)))
            r[f"{c}__abs_d_max"] = float(np.nanmax(np.abs(dx)))
            r[f"{c}__nan_frac"] = float(np.mean(~np.isfinite(x)))

        # Finger-level aggregates (mean/spread across 3 sensors)
        for f, chs in finger_map.items():
            chs = [c for c in chs if c in seg.columns and c in channels]
            if not chs:
                continue
            M = seg[chs].to_numpy(dtype=float)
            m = np.nanmean(M, axis=1)
            s = np.nanstd(M, axis=1)
            r[f"{f}__mean_mean"] = float(np.nanmean(m))
            r[f"{f}__mean_std"] = float(np.nanstd(m))
            r[f"{f}__spread_mean"] = float(np.nanmean(s))
            r[f"{f}__spread_std"] = float(np.nanstd(s))

        rows.append(r)

    out = pd.DataFrame(rows)
    if not out.empty:
        out["label"] = ""  # user can fill slip/non-slip later
    return out

