from __future__ import annotations

import pandas as pd
import plotly.express as px  # type: ignore[import-not-found]
import plotly.graph_objects as go  # type: ignore[import-not-found]
from plotly.subplots import make_subplots  # type: ignore[import-not-found]


def line_chart(long_df: pd.DataFrame, *, normalize: bool, smooth_window: int):
    df = long_df.copy()
    if normalize:
        # z-score within each (dataset, channel)
        g = df.groupby(["dataset", "channel"], sort=False)["value"]
        df["value"] = (df["value"] - g.transform("mean")) / g.transform("std")

    if smooth_window > 1:
        # rolling mean per (dataset, channel)
        df = df.sort_values(["dataset", "channel", "t"])
        df["value"] = (
            df.groupby(["dataset", "channel"], sort=False)["value"]
            .transform(lambda s: s.rolling(smooth_window, min_periods=max(2, smooth_window // 3)).mean())
        )

    fig = px.line(
        df,
        x="t",
        y="value",
        color="channel",
        line_dash="dataset" if df["dataset"].nunique() > 1 else None,
        hover_data={"dataset": True, "channel": True, "t": ":.3f", "value": ":.4g"},
    )
    fig.update_traces(mode="lines")
    fig.update_layout(
        height=520,
        legend_title_text="",
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis_title="t (s)",
        yaxis_title="value",
        xaxis=dict(tickfont=dict(family="Arial Black"), title=dict(font=dict(family="Arial Black"))),
        yaxis=dict(tickfont=dict(family="Arial Black"), title=dict(font=dict(family="Arial Black"))),
    )
    return fig


def heatmap(df: pd.DataFrame, *, title: str, value_title: str, color_scale: str = "RdBu"):
    m = df.copy()
    fig = px.imshow(
        m.to_numpy(),
        x=list(m.columns),
        y=list(m.index),
        aspect="auto",
        color_continuous_scale=color_scale,
        origin="lower",
    )
    fig.update_layout(
        title=title,
        height=380,
        margin=dict(l=20, r=20, t=45, b=20),
        coloraxis_colorbar=dict(title=value_title),
        xaxis=dict(tickfont=dict(family="Arial Black")),
        yaxis=dict(tickfont=dict(family="Arial Black")),
    )
    fig.update_traces(hovertemplate="row=%{y}<br>col=%{x}<br>value=%{z:.4g}<extra></extra>")
    return fig


def compare_chart(compare_df: pd.DataFrame, *, channel_name: str):
    fig = px.line(
        compare_df,
        x="t",
        y="value",
        color="dataset",
        hover_data={"dataset": True, "t": ":.3f", "value": ":.4g"},
    )
    fig.update_layout(
        height=420,
        margin=dict(l=20, r=20, t=20, b=20),
        xaxis_title="t (s)",
        yaxis_title=channel_name,
        xaxis=dict(tickfont=dict(family="Arial Black"), title=dict(font=dict(family="Arial Black"))),
        yaxis=dict(tickfont=dict(family="Arial Black"), title=dict(font=dict(family="Arial Black"))),
    )
    return fig


def compare_chart_multi(compare_df: pd.DataFrame, *, channel_names: list[str]):
    """
    compare_df columns: t, dataset, channel, value
    Plots one panel per channel (facet row).
    """
    if not channel_names:
        channel_names = sorted(compare_df["channel"].unique().tolist())
    df = compare_df[compare_df["channel"].isin(channel_names)].copy()
    fig = px.line(
        df,
        x="t",
        y="value",
        color="dataset",
        facet_row="channel",
        hover_data={"dataset": True, "channel": True, "t": ":.3f", "value": ":.4g"},
        title="Cross-dataset comparison (selected channels)",
    )
    fig.update_layout(
        height=max(420, 260 * max(1, len(channel_names))),
        margin=dict(l=20, r=20, t=60, b=40),
        xaxis_title="t (s)",
        yaxis_title="value",
        legend_title_text="",
    )
    return fig


def compare_chart_single(compare_df: pd.DataFrame, *, title: str = "Cross-dataset comparison (single plot)"):
    """
    Single overlay plot for multiple datasets + channels.
    compare_df columns: t, dataset, channel, value
    Color = channel, line dash = dataset.
    """
    df = compare_df.copy()
    fig = px.line(
        df,
        x="t",
        y="value",
        color="channel",
        line_dash="dataset" if df["dataset"].nunique() > 1 else None,
        hover_data={"dataset": True, "channel": True, "t": ":.3f", "value": ":.4g"},
        title=title,
    )
    fig.update_layout(
        height=560,
        margin=dict(l=20, r=20, t=60, b=40),
        xaxis_title="t (s)",
        yaxis_title="value",
        legend_title_text="",
        xaxis=dict(tickfont=dict(family="Arial Black"), title=dict(font=dict(family="Arial Black"))),
        yaxis=dict(tickfont=dict(family="Arial Black"), title=dict(font=dict(family="Arial Black"))),
    )
    return fig


def actual_vs_pred_chart(t: pd.Series | pd.Index | list[float], y_true, y_pred, *, title: str):
    d = pd.DataFrame({"t": list(t), "actual": y_true, "predicted": y_pred})
    fig = px.line(d, x="t", y=["actual", "predicted"])
    fig.update_layout(
        title=title,
        height=420,
        margin=dict(l=20, r=20, t=45, b=20),
        xaxis_title="t (s)",
        yaxis_title="value",
        xaxis=dict(tickfont=dict(family="Arial Black"), title=dict(font=dict(family="Arial Black"))),
        yaxis=dict(tickfont=dict(family="Arial Black"), title=dict(font=dict(family="Arial Black"))),
        legend_title_text="",
    )
    return fig


FINGER_MAP = {
    "Finger 1": ["CH1", "CH2", "CH3"],
    "Finger 2": ["CH4", "CH5", "CH6"],
    "Finger 3": ["CH7", "CH8", "CH9"],
}


def finger_group_chart(
    df: pd.DataFrame,
    *,
    title: str,
    fingers: list[str] | None = None,
    show_mean: bool = True,
    height_per_row: int = 260,
):
    """
    Plot three subplots (one per finger) with the 3 sensors per finger.
    Expects wide df with columns: t, CH1..CH9 (subset ok).
    """
    available = list(FINGER_MAP.keys())
    if fingers is None:
        fingers = available
    fingers = [f for f in fingers if f in FINGER_MAP]
    if not fingers:
        fingers = available

    fig = make_subplots(
        rows=len(fingers),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
    )

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for r, finger in enumerate(fingers, start=1):
        chs = FINGER_MAP[finger]
        present = [c for c in chs if c in df.columns]
        for i, c in enumerate(present):
            fig.add_trace(
                go.Scatter(x=df["t"], y=df[c], mode="lines", name=c, legendgroup=c, line=dict(color=colors[i])),
                row=r,
                col=1,
            )
        if show_mean and len(present) >= 2:
            m = df[present].mean(axis=1, skipna=True)
            fig.add_trace(
                go.Scatter(
                    x=df["t"],
                    y=m,
                    mode="lines",
                    name=f"{finger} mean",
                    legendgroup=finger,
                    line=dict(color="black", width=3),
                ),
                row=r,
                col=1,
            )

    fig.update_layout(
        title=title,
        height=height_per_row * len(fingers),
        margin=dict(l=70, r=20, t=60, b=35),
        legend_title_text="",
    )
    # Put finger labels on the y-axis (outside plot area) to avoid overlapping traces.
    for r, finger in enumerate(fingers, start=1):
        fig.update_yaxes(
            title_text=finger,
            row=r,
            col=1,
            tickfont=dict(family="Arial Black"),
            title=dict(font=dict(family="Arial Black")),
        )
    fig.update_xaxes(
        title_text="t (s)",
        row=len(fingers),
        col=1,
        tickfont=dict(family="Arial Black"),
        title=dict(font=dict(family="Arial Black")),
    )
    return fig


def all_sensors_chart(df: pd.DataFrame, *, title: str, channels: list[str]):
    d = df[["t"] + [c for c in channels if c in df.columns]].copy()
    d = d.melt(id_vars=["t"], var_name="channel", value_name="value")
    fig = px.line(d, x="t", y="value", color="channel", title=title)
    fig.update_layout(
        height=520,
        margin=dict(l=20, r=20, t=60, b=20),
        legend_title_text="",
        xaxis_title="t (s)",
        yaxis_title="value",
        xaxis=dict(tickfont=dict(family="Arial Black"), title=dict(font=dict(family="Arial Black"))),
        yaxis=dict(tickfont=dict(family="Arial Black"), title=dict(font=dict(family="Arial Black"))),
    )
    return fig

