from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ParseResult:
    df: pd.DataFrame
    meta: dict[str, str]
    source_format: str  # "export" or "csv"


def _strip_empty_lines(lines: list[str]) -> list[str]:
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def _looks_like_export(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    # Strong signal: the table header line
    if "Scan Relative Time" in t:
        return True
    # Weak signal: known header keys near top
    head = "\n".join(t.splitlines()[:20])
    return any(k in head for k in ["Append Mode", "Fill Mode", "Base Time", "Capacity", "Count"])


def parse_export_text(raw_text: str) -> ParseResult:
    """Parse the pasted export into a DataFrame.

    Expected format:
    - Header section with key/value-ish lines
    - A header line starting with "Scan Relative Time" and channel columns (CH1..)
    - Numeric rows thereafter (may be ragged with missing trailing values)
    """

    lines = _strip_empty_lines([ln.rstrip("\n") for ln in raw_text.splitlines()])
    if not lines:
        raise ValueError("No text provided.")

    header_idx = None
    for i, ln in enumerate(lines):
        if ln.strip().startswith("Scan Relative Time"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError('Could not find table header line starting with "Scan Relative Time".')

    meta_lines = lines[:header_idx]
    table_lines = lines[header_idx:]

    meta: dict[str, str] = {}
    for ln in meta_lines:
        if not ln.strip():
            continue
        s = ln.strip()
        # Common formats:
        # - "Style, Something" (CSV-like 2 columns)
        # - "Style: Something"
        # - "Style<TAB>Something" or "Style  Something"
        if "," in s:
            k, v = (p.strip() for p in s.split(",", 1))
            if k and v:
                meta[k] = v
                continue
        if ":" in s:
            k, v = (p.strip() for p in s.split(":", 1))
            if k and v:
                meta[k] = v
                continue

        parts = [p for p in re.split(r"\t+|\s{2,}", s) if p]
        if len(parts) >= 2:
            meta[parts[0]] = parts[1]

    table_text = "\n".join(table_lines)

    # The export table is sometimes whitespace/tab-separated, and sometimes comma-separated.
    # Detect commas on the header line to pick the right parser.
    header_line = table_lines[0] if table_lines else ""
    if "," in header_line:
        df = pd.read_csv(
            io.StringIO(table_text),
            sep=",",
            engine="python",
            skipinitialspace=True,
        )
    else:
        # Use a whitespace separator to handle both tabs and spaces.
        # engine="python" tolerates ragged rows by filling missing with NaN.
        df = pd.read_csv(
            io.StringIO(table_text),
            sep=r"\s+",
            engine="python",
        )

    # If we still ended up with comma-embedded column names, retry as CSV.
    if any("," in str(c) for c in df.columns):
        df = pd.read_csv(
            io.StringIO(table_text),
            sep=",",
            engine="python",
            skipinitialspace=True,
        )

    # Normalize time column name: sometimes the header splits into 3 tokens.
    if "Scan" in df.columns and "Relative" in df.columns and "Time" in df.columns:
        cols = list(df.columns)
        scan_i = cols.index("Scan")
        if cols[scan_i : scan_i + 3] == ["Scan", "Relative", "Time"]:
            df = df.rename(columns={"Scan": "t"}).drop(columns=["Relative", "Time"])
    elif "Scan Relative Time" in df.columns:
        df = df.rename(columns={"Scan Relative Time": "t"})

    if "t" not in df.columns:
        raise ValueError(f"Could not identify time column. Columns found: {list(df.columns)}")

    df["t"] = pd.to_numeric(df["t"], errors="coerce")
    for c in df.columns:
        if c == "t":
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)

    return ParseResult(df=df, meta=meta, source_format="export")


def parse_csv_bytes(data: bytes) -> ParseResult:
    df = pd.read_csv(io.BytesIO(data))
    if "t" not in df.columns:
        # Common alternative naming
        if "Scan Relative Time" in df.columns:
            df = df.rename(columns={"Scan Relative Time": "t"})
        elif "time" in df.columns:
            df = df.rename(columns={"time": "t"})

    if "t" not in df.columns:
        raise ValueError('CSV must include a time column named "t" (seconds).')

    df["t"] = pd.to_numeric(df["t"], errors="coerce")
    for c in df.columns:
        if c == "t":
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["t"]).sort_values("t").reset_index(drop=True)
    return ParseResult(df=df, meta={}, source_format="csv")


def parse_any(name: str, data: bytes) -> ParseResult:
    """Parse either an export-text file or a CSV."""
    text: str | None = None
    try:
        text = data.decode("utf-8", errors="ignore")
    except Exception:
        text = None

    if text and _looks_like_export(text):
        return parse_export_text(text)

    # Fallback to CSV
    return parse_csv_bytes(data)


def estimate_dt_seconds(t: np.ndarray) -> float:
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size == 0:
        raise ValueError("Could not estimate dt from time column.")
    return float(np.median(dt))


def corr_and_lag(df: pd.DataFrame, max_lag_s: float = 5.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (corr_matrix, lag_matrix_seconds).

    Lag definition: positive means *column channel lags row channel*.
    """

    ch_cols = [c for c in df.columns if c != "t"]
    if not ch_cols:
        raise ValueError("No channel columns found (expected CH* columns).")

    t = df["t"].to_numpy()
    dt = estimate_dt_seconds(t)
    max_lag = int(round(max_lag_s / dt))

    data = df[ch_cols].to_numpy(dtype=float)

    # z-score each channel ignoring NaNs
    z = np.empty_like(data)
    for j in range(data.shape[1]):
        x = data[:, j]
        m = np.nanmean(x)
        s = np.nanstd(x)
        if not np.isfinite(s) or s == 0:
            z[:, j] = np.nan
        else:
            z[:, j] = (x - m) / s

    corr = df[ch_cols].corr(method="pearson")

    lag_sec = pd.DataFrame(index=ch_cols, columns=ch_cols, dtype=float)
    for i, ci in enumerate(ch_cols):
        for j, cj in enumerate(ch_cols):
            if i == j:
                lag_sec.loc[ci, cj] = 0.0
                continue

            xi = z[:, i]
            xj = z[:, j]
            mask = np.isfinite(xi) & np.isfinite(xj)
            xi = xi[mask]
            xj = xj[mask]
            if xi.size < 10:
                lag_sec.loc[ci, cj] = np.nan
                continue

            xi = xi - xi.mean()
            xj = xj - xj.mean()

            # Cross-correlation: positive lag => xj lags xi (i leads j)
            cc_full = np.correlate(xj, xi, mode="full")
            lags = np.arange(-xi.size + 1, xi.size)
            w = (lags >= -max_lag) & (lags <= max_lag)
            cc = cc_full[w]
            l = lags[w]
            k = int(np.nanargmax(np.abs(cc)))
            lag_sec.loc[ci, cj] = float(l[k] * dt)

    return corr, lag_sec


def to_long(
    df: pd.DataFrame, *, dataset: str, channels: list[str]
) -> pd.DataFrame:
    keep = ["t"] + [c for c in channels if c in df.columns and c != "t"]
    out = df[keep].melt(id_vars=["t"], var_name="channel", value_name="value")
    out["dataset"] = dataset
    return out


def summarize(df: pd.DataFrame) -> dict[str, Any]:
    ch_cols = [c for c in df.columns if c != "t"]
    t = df["t"].to_numpy()
    dt = estimate_dt_seconds(t)
    return {
        "rows": int(len(df)),
        "t_min": float(np.nanmin(t)) if len(t) else np.nan,
        "t_max": float(np.nanmax(t)) if len(t) else np.nan,
        "dt_median": float(dt),
        "channels": ch_cols,
    }

