from __future__ import annotations

import textwrap
from typing import Iterable

import numpy as np
import pandas as pd
import streamlit as st

from pathlib import Path

from app_constants import META_KEYS, PLOTLY_CONFIG
from data_loaders import list_dataset_folder_files, load_from_paths, load_from_paste, load_from_uploads
from feature_engineering import normalize_df, window_features
from ml_prediction import make_lagged_supervised, train_and_predict
from plot_helpers import (
    actual_vs_pred_chart,
    all_sensors_chart,
    compare_chart,
    compare_chart_single,
    compare_chart_multi,
    finger_group_chart,
    heatmap,
    line_chart,
)
from timeseries_parser import ParseResult, corr_and_lag, summarize, to_long
from ui_state import sync_to_shared_state


st.set_page_config(page_title="Multi-export viewer", layout="wide")


st.title("Whisker-Inspired Multi-Sensor Slip Detection and Prediction Using Normalized Resistance Time-Series")

def _show_object_image_for_filename(filename: str) -> None:
    n = (filename or "").lower()
    root = Path(__file__).resolve().parent
    assets_dir = root / "assets"

    def _find_asset(stems: list[str]) -> Path | None:
        exts = {".png", ".jpg", ".jpeg", ".webp"}
        search_dirs = [assets_dir, root]
        stems_l = {s.lower() for s in stems}
        for d in search_dirs:
            if not d.exists() or not d.is_dir():
                continue
            # Case-insensitive match on filename stem (without extension).
            for p in d.iterdir():
                if not p.is_file() or p.suffix.lower() not in exts:
                    continue
                if p.stem.lower() in stems_l:
                    return p
        exts = {".png", ".jpg", ".jpeg", ".webp"}
        return None

    if "cylinder" in n:
        p = _find_asset(["Whiskers_Slip_Cylinder_4cm", "Whiskers_Slip_Cylinder_4cmDia"])
        if p:
            c1, c2 = st.columns([1, 2])
            with c1:
                st.image(str(p), caption=p.stem, width=320)
        else:
            st.info(
                "Add image to show here: `Whiskers_Slip_Cylinder_4cmDia.(png/jpg/jpeg/webp)` "
                "in the project root or `assets/`"
            )

    if "orange" in n:
        p = _find_asset(["Whiskers_Slip_Orange"])
        if p:
            c1, c2 = st.columns([1, 2])
            with c1:
                st.image(str(p), caption=p.stem, width=320)
        else:
            st.info("Add image to show here: `Whiskers_Slip_Orange.(png/jpg/jpeg/webp)` in the project root or `assets/`")

with st.sidebar:
    st.subheader("Load data")
    # Use the project `Dataset/` folder as the default source of truth.
    data_dir = Path(__file__).resolve().parent / "Dataset"
    folder_files: list[Path] = []
    if data_dir.exists() and data_dir.is_dir():
        exts = {".csv", ".tsv", ".txt"}
        folder_files = sorted(
            [p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() in exts],
            key=lambda p: p.name.lower(),
        )[:200]
    else:
        st.warning(f"Dataset folder not found: {data_dir}")

    source = st.radio(
        "Source",
        options=["From folder", "Upload"],
        index=0 if folder_files else 1,
        horizontal=True,
    )

    uploaded = st.file_uploader(
        "Upload up to 6 files (.txt export or .csv)",
        type=["txt", "csv", "tsv"],
        accept_multiple_files=True,
        disabled=(source != "Upload"),
    )
    st.divider()
    st.subheader("Or paste export text")
    paste_slots = st.number_input("Paste slots", min_value=0, max_value=6, value=0, step=1)
    pasted_texts: list[str] = []
    for i in range(int(paste_slots)):
        pasted_texts.append(st.text_area(f"Paste export #{i+1}", height=140))


META_KEYS = [
    "Style",
    "Append Mode",
    "Fill Mode",
    "Capacity",
    "Count",
    "Base Time Seconds",
    "Base Time Fractional",
    "Base Time",
]

main_tabs = st.tabs(
    [
        "Data & metadata",
        "Processing & plot",
        "Correlation & lag",
        "Cross-data assessment",
        "Slip patterns",
        "Feature extraction (ML)",
        "ML prediction",
        "Discussion",
        "Mathematical modeling",
    ]
)

datasets: list[tuple[str, ParseResult]] = []
selected_channels: list[str] = []
t_range: tuple[float, float] = (0.0, 0.0)
normalize = bool(st.session_state.get("normalize", False))
smooth_window = int(st.session_state.get("smooth_window", 1))
max_lag_s = float(st.session_state.get("max_lag_s", 5.0))

with main_tabs[0]:
    st.subheader("Select file")
    folder_choice = "All folder files"
    uploaded_choice = "All uploaded"
    if source == "From folder":
        if folder_files:
            folder_labels = [f"{i+1}. {p.name}" for i, p in enumerate(folder_files[:6])]
            folder_choice = st.selectbox(
                "From Dataset folder",
                options=["All folder files", *folder_labels],
                index=0,
                key="folder_choice",
            )
        else:
            st.selectbox(
                "From Dataset folder",
                options=["(no .csv/.tsv/.txt found in Dataset folder)"],
                index=0,
                disabled=True,
                key="folder_choice_empty",
            )
    else:
        if uploaded:
            uploaded_labels = [f"{i+1}. {f.name}" for i, f in enumerate(uploaded[:6])]
            uploaded_choice = st.selectbox(
                "From upload",
                options=["All uploaded", *uploaded_labels],
                index=0,
                key="uploaded_choice",
            )
        else:
            st.selectbox(
                "From upload",
                options=["(upload files in the sidebar)"],
                index=0,
                disabled=True,
                key="uploaded_choice_empty",
            )

    datasets = []
    if source == "From folder":
        if folder_files:
            if folder_choice == "All folder files":
                datasets.extend(load_from_paths(folder_files[:6]))
            else:
                try:
                    picked_idx = int(folder_choice.split(".", 1)[0]) - 1
                except Exception:
                    picked_idx = 0
                picked = folder_files[picked_idx : picked_idx + 1]
                datasets.extend(load_from_paths(picked))
    elif uploaded:
        if uploaded_choice == "All uploaded":
            datasets.extend(load_from_uploads(uploaded))
        else:
            # uploaded_choice like "2. filename.csv" -> index 1
            try:
                picked_idx = int(uploaded_choice.split(".", 1)[0]) - 1
            except Exception:
                picked_idx = 0
            picked = uploaded[picked_idx : picked_idx + 1]
            datasets.extend(load_from_uploads(picked))
    if pasted_texts:
        datasets.extend(load_from_paste(pasted_texts))

    # Show object reference image for the current selection (folder/upload only).
    if source == "From folder":
        if folder_choice != "All folder files":
            _show_object_image_for_filename(folder_choice)
        else:
            # If multiple, show both if available.
            _show_object_image_for_filename("cylinder")
            _show_object_image_for_filename("orange")
    elif source == "Upload" and uploaded_choice != "All uploaded":
        _show_object_image_for_filename(uploaded_choice)

    datasets = datasets[:6]
    if not datasets:
        st.info("Upload a CSV (or TXT export) in the sidebar to start plotting.")
        st.stop()

    summ_rows = []
    for name, res in datasets:
        s = summarize(res.df)
        row = {
            "dataset": name,
            "format": res.source_format,
            "rows": s["rows"],
            "t_min": s["t_min"],
            "t_max": s["t_max"],
            "dt_median": s["dt_median"],
            "channels": len(s["channels"]),
        }
        # When "All folder files" is selected, include metadata values in the summary table.
        if source == "From folder" and folder_choice == "All folder files":
            meta = res.meta or {}
            row.update({k: meta.get(k, "") for k in META_KEYS})
        summ_rows.append(row)

    st.subheader("Loaded datasets")
    st.dataframe(pd.DataFrame(summ_rows), use_container_width=True, hide_index=True)

    if len(datasets) == 1:
        _name, _res = datasets[0]
        meta_rows = [{"field": k, "value": (_res.meta or {}).get(k, "")} for k in META_KEYS]
        meta_df = pd.DataFrame(meta_rows)
        if meta_df["value"].astype(str).str.strip().ne("").any():
            st.subheader("Metadata")
            st.dataframe(meta_df, use_container_width=True, hide_index=True)

with main_tabs[1]:
    if not datasets:
        st.stop()

    top_left, top_right = st.columns([3, 1])

    with top_left:
        st.subheader("Select data for plots")
        plot_dataset_names = [name for name, _ in datasets]
        plot_dataset_choice = st.selectbox(
            "Dataset",
            options=["All loaded", *plot_dataset_names],
            index=0,
            key="plot_dataset_choice",
        )
        plot_datasets = (
            datasets if plot_dataset_choice == "All loaded" else [(n, r) for (n, r) in datasets if n == plot_dataset_choice]
        )

        st.subheader("Processing settings")
        p1, p2 = st.columns([1, 2])
        with p1:
            normalize = st.checkbox(
                "Normalize (z-score) per channel",
                value=normalize,
                key="normalize_processing",
                on_change=sync_to_shared_state,
                args=("normalize_processing", "normalize"),
            )
        with p2:
            smooth_window = st.slider(
                "Smoothing window (samples)",
                min_value=1,
                max_value=200,
                value=smooth_window,
                key="smooth_window",
            )

        all_channels: list[str] = sorted({c for _, r in plot_datasets for c in r.df.columns if c != "t"})
        default_channels = all_channels[: min(6, len(all_channels))]

        ctrlA, ctrlB = st.columns([2, 2])
        with ctrlA:
            selected_channels = st.multiselect("Channels", options=all_channels, default=default_channels)
        with ctrlB:
            t_min_all = float(min(r.df["t"].min() for _, r in plot_datasets))
            t_max_all = float(max(r.df["t"].max() for _, r in plot_datasets))
            t_range = st.slider(
                "Time range (s)",
                min_value=t_min_all,
                max_value=t_max_all,
                value=(t_min_all, t_max_all),
            )

    with top_right:
        # Object reference image on the right
        if plot_dataset_choice == "All loaded":
            _show_object_image_for_filename("cylinder")
            _show_object_image_for_filename("orange")
        else:
            _show_object_image_for_filename(plot_dataset_choice)

    if not selected_channels:
        st.warning("Select at least one channel to plot.")
        st.stop()

    long_parts = []
    for name, res in plot_datasets:
        df = res.df
        df = df[(df["t"] >= t_range[0]) & (df["t"] <= t_range[1])]
        long_parts.append(to_long(df, dataset=name, channels=selected_channels))
    long_df = pd.concat(long_parts, ignore_index=True)

    plot_cols = st.columns([1, 2, 5])
    with plot_cols[0]:
        st.download_button(
            "Download plotted data (CSV)",
            data=long_df.to_csv(index=False).encode("utf-8"),
            file_name="plotted_timeseries.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with plot_cols[1]:
        st.caption("Use the chart toolbar to reset / zoom / save image.")

    st.plotly_chart(
        line_chart(long_df, normalize=normalize, smooth_window=smooth_window),
        use_container_width=True,
        config=PLOTLY_CONFIG,
    )

with main_tabs[2]:
    if not datasets or not selected_channels:
        st.info("Go to the “Processing & plot” tab to select channels/time range first.")
        st.stop()

    max_lag_s = st.slider(
        "Max lag for xcorr (seconds)",
        min_value=0.5,
        max_value=20.0,
        value=max_lag_s,
        step=0.5,
        key="max_lag_s",
    )

    st.subheader("Per-dataset correlation & lag")
    tab_names = [name for name, _ in datasets]
    tabs = st.tabs(tab_names)
    for tab, (name, res) in zip(tabs, datasets):
        with tab:
            meta_rows = [{"field": k, "value": (res.meta or {}).get(k, "")} for k in META_KEYS]
            meta_df = pd.DataFrame(meta_rows)
            if meta_df["value"].astype(str).str.strip().ne("").any():
                with st.expander("Metadata", expanded=False):
                    st.dataframe(meta_df, use_container_width=True, hide_index=True)

            df = res.df[["t"] + [c for c in selected_channels if c in res.df.columns]].copy()
            if df.shape[1] <= 2:
                st.warning("Need at least 2 channels for correlation/lag.")
                continue

            corr, lag_s = corr_and_lag(df.dropna(subset=["t"]), max_lag_s=float(max_lag_s))
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    heatmap(corr, title="Pearson correlation", value_title="r", color_scale="RdBu"),
                    use_container_width=True,
                    config=PLOTLY_CONFIG,
                )
            with c2:
                st.plotly_chart(
                    heatmap(
                        lag_s,
                        title=f"Lag (s) @ max |xcorr| (±{max_lag_s:g}s)",
                        value_title="s",
                        color_scale="Viridis",
                    ),
                    use_container_width=True,
                    config=PLOTLY_CONFIG,
                )

            # Top correlated pairs
            ch = list(corr.columns)
            pairs = []
            for i in range(len(ch)):
                for j in range(i + 1, len(ch)):
                    ci, cj = ch[i], ch[j]
                    r = float(corr.loc[ci, cj])
                    pairs.append(
                        {
                            "abs_r": abs(r),
                            "r": r,
                            "ch_i": ci,
                            "ch_j": cj,
                            "lag_s (ch_j lags ch_i)": float(lag_s.loc[ci, cj]),
                        }
                    )
            pairs = sorted(pairs, key=lambda d: d["abs_r"], reverse=True)[:15]
            st.dataframe(pd.DataFrame(pairs), use_container_width=True, hide_index=True)

with main_tabs[3]:
    if not datasets or not selected_channels:
        st.info("Go to the “Processing & plot” tab to select channels/time range first.")
        st.stop()

    st.subheader("Cross-dataset comparisons (selected channels)")

    normalize = st.checkbox(
        "Normalize (z-score) per channel",
        value=bool(st.session_state.get("normalize", False)),
        key="normalize_cross",
        on_change=sync_to_shared_state,
        args=("normalize_cross", "normalize"),
    )

    # In "From folder" mode, allow selecting from *all* files in the folder,
    # not just the (up to 6) datasets loaded in the main workflow.
    compare_datasets: list[tuple[str, ParseResult]] = datasets
    if source == "From folder" and folder_files:
        all_folder_names = [p.name for p in folder_files]
        default_names = all_folder_names[:2] if len(all_folder_names) >= 2 else all_folder_names
        selected_file_names = st.multiselect(
            "Select files to compare (from Dataset folder)",
            options=all_folder_names,
            default=default_names,
        )
        selected_paths = [p for p in folder_files if p.name in set(selected_file_names)]
        if len(selected_paths) > 20:
            st.warning("Loading many files can be slow. Showing first 20 selected files.")
            selected_paths = selected_paths[:20]
        if selected_paths:
            compare_datasets = load_from_paths(selected_paths)
    else:
        dataset_names = [name for name, _ in datasets]
        datasets_to_compare = st.multiselect(
            "Select datasets to compare",
            options=dataset_names,
            default=dataset_names[:2] if len(dataset_names) >= 2 else dataset_names,
        )
        if datasets_to_compare:
            compare_datasets = [(n, r) for (n, r) in datasets if n in set(datasets_to_compare)]

    # Finger filter (maps to CH groups)
    finger_map = {
        "Finger 1": ["CH1", "CH2", "CH3"],
        "Finger 2": ["CH4", "CH5", "CH6"],
        "Finger 3": ["CH7", "CH8", "CH9"],
    }
    fingers_for_compare = st.multiselect(
        "Select fingers",
        options=list(finger_map.keys()),
        default=list(finger_map.keys()),
        key="cross_compare_fingers",
    )
    allowed_channels = sorted({ch for f in fingers_for_compare for ch in finger_map.get(f, [])})

    # Show ALL channels available in the selected datasets (not just the 6 default selected in Processing tab).
    available_compare_channels = sorted({c for _, r in compare_datasets for c in r.df.columns if c != "t"})
    if fingers_for_compare:
        available_compare_channels = [c for c in available_compare_channels if c in set(allowed_channels)]
    default_compare = [c for c in selected_channels if c in available_compare_channels]
    if not default_compare and available_compare_channels:
        default_compare = available_compare_channels[:3]

    channels_for_compare = st.multiselect(
        "Compare channels",
        options=available_compare_channels,
        default=default_compare,
        key="cross_compare_channels",
    )
    if not channels_for_compare:
        st.warning("Select at least one channel to compare.")
        st.stop()

    compare_parts: list[pd.DataFrame] = []
    for name, res in compare_datasets:
        keep = [c for c in channels_for_compare if c in res.df.columns]
        if not keep:
            continue
        d = res.df[["t"] + keep].copy()
        d = d[(d["t"] >= t_range[0]) & (d["t"] <= t_range[1])]
        d = d.melt(id_vars=["t"], var_name="channel", value_name="value")
        d["dataset"] = name
        compare_parts.append(d)

    if compare_parts:
        compare_df = pd.concat(compare_parts, ignore_index=True)
        if normalize:
            g = compare_df.groupby(["dataset", "channel"], sort=False)["value"]
            compare_df["value"] = (compare_df["value"] - g.transform("mean")) / g.transform("std")

        st.plotly_chart(
            compare_chart_single(compare_df, title="Cross-dataset comparison (single plot)"),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

        # Summary metrics per dataset × channel
        summary = (
            compare_df.groupby(["dataset", "channel"], sort=False)["value"]
            .agg(["count", "mean", "std", "min", "max"])
            .reset_index()
            .sort_values(["dataset", "channel"])
        )
        st.dataframe(summary, use_container_width=True, hide_index=True)
    else:
        st.info("Selected channels not present in any chosen dataset(s).")

with main_tabs[4]:
    if not datasets:
        st.stop()

    st.subheader("Slip patterns (trend-based)")

    # Choose dataset for pattern exploration
    sp_names = [name for name, _ in datasets]
    sp_choice = st.selectbox("Dataset", options=sp_names, index=0, key="sp_dataset")
    sp_res = next(r for (n, r) in datasets if n == sp_choice)
    sp_df = sp_res.df.copy()
    sp_df = sp_df[(sp_df["t"] >= t_range[0]) & (sp_df["t"] <= t_range[1])] if t_range != (0.0, 0.0) else sp_df

    ch9 = [c for c in sp_df.columns if c.startswith("CH")]
    ch9 = sorted(ch9, key=lambda s: int(s[2:]) if s[2:].isdigit() else 999)

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        phys_norm_mode = st.selectbox(
            "Signal normalization",
            options=[("none", "None (raw)"), ("ratio", "R/R0"), ("frac", "ΔR/R0")],
            index=2,
            format_func=lambda kv: kv[1],
            key="sp_phys_norm_mode",
        )[0]
    with c2:
        base_len = st.number_input("Baseline length (s)", min_value=0.1, max_value=30.0, value=2.0, step=0.1, key="sp_base_len")
    with c3:
        st.caption("Tip: use a stable pre-slip grasp segment for baseline if possible.")

    base_range = (float(sp_df["t"].min()), float(sp_df["t"].min() + float(base_len)))
    sp_norm, _r0 = normalize_df(sp_df, ch9, mode=phys_norm_mode, baseline_range_s=base_range)

    fingers_selected = st.multiselect(
        "Select fingers to visualize",
        options=["Finger 1", "Finger 2", "Finger 3"],
        default=["Finger 1", "Finger 2", "Finger 3"],
        key="sp_fingers",
    )

    st.plotly_chart(
        finger_group_chart(
            sp_norm,
            title="Finger-grouped signals (3 sensors per finger)",
            fingers=fingers_selected,
            show_mean=True,
        ),
        use_container_width=True,
        config=PLOTLY_CONFIG,
    )

    show_all9 = st.checkbox("Show all 9 sensors overlay", value=False, key="sp_show_all9")
    if show_all9:
        st.plotly_chart(
            all_sensors_chart(sp_norm, title="All sensors (CH1..CH9)", channels=ch9),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

    # Simple trend indicators
    st.subheader("Trend indicators")
    dt = float(np.nanmedian(np.diff(sp_norm["t"].to_numpy(dtype=float)))) if len(sp_norm) > 3 else float("nan")
    if np.isfinite(dt) and dt > 0:
        # Finger means/spreads
        f1 = [c for c in ["CH1", "CH2", "CH3"] if c in sp_norm.columns]
        f2 = [c for c in ["CH4", "CH5", "CH6"] if c in sp_norm.columns]
        f3 = [c for c in ["CH7", "CH8", "CH9"] if c in sp_norm.columns]

        def _agg(chs):
            if not chs:
                return pd.Series(np.nan, index=sp_norm.index), pd.Series(np.nan, index=sp_norm.index)
            m = sp_norm[chs].mean(axis=1, skipna=True)
            s = sp_norm[chs].std(axis=1, skipna=True)
            return m, s

        f1m, f1s = _agg(f1)
        f2m, f2s = _agg(f2)
        f3m, f3s = _agg(f3)

        ind = pd.DataFrame(
            {
                "t": sp_norm["t"],
                "F1_mean": f1m,
                "F2_mean": f2m,
                "F3_mean": f3m,
                "F1_spread": f1s,
                "F2_spread": f2s,
                "F3_spread": f3s,
            }
        )
        # Derivative magnitudes
        for col in ["F1_mean", "F2_mean", "F3_mean", "F1_spread", "F2_spread", "F3_spread"]:
            ind[f"d_{col}"] = np.abs(np.gradient(ind[col].to_numpy(dtype=float), dt))
        # Imbalance
        ind["F1-F2"] = ind["F1_mean"] - ind["F2_mean"]
        ind["F2-F3"] = ind["F2_mean"] - ind["F3_mean"]
        ind["F1-F3"] = ind["F1_mean"] - ind["F3_mean"]

        st.plotly_chart(
            all_sensors_chart(
                ind.rename(columns={"F1_mean": "CH1", "F2_mean": "CH2", "F3_mean": "CH3"}),
                title="Finger mean (proxy channels)",
                channels=["CH1", "CH2", "CH3"],
            ),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
        st.plotly_chart(
            all_sensors_chart(
                ind.rename(columns={"F1_spread": "CH1", "F2_spread": "CH2", "F3_spread": "CH3"}),
                title="Finger spread (within-finger disagreement)",
                channels=["CH1", "CH2", "CH3"],
            ),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )
    else:
        st.info("Not enough samples to compute trend indicators.")

with main_tabs[5]:
    if not datasets:
        st.stop()

    st.subheader("Feature extraction (ML)")

    fx1, fx2, fx3 = st.columns([2, 1, 1])
    with fx1:
        norm_mode = st.selectbox(
            "Normalization",
            options=[
                ("none", "None (raw)"),
                ("ratio", "R/R0"),
                ("frac", "ΔR/R0"),
            ],
            index=2,
            format_func=lambda kv: kv[1],
            key="feat_norm_mode",
        )[0]
    with fx2:
        baseline_s = st.number_input("Baseline length (s)", min_value=0.1, max_value=30.0, value=2.0, step=0.1)
    with fx3:
        window_s = st.number_input("Window (s)", min_value=0.2, max_value=30.0, value=2.0, step=0.1)

    step_s = st.number_input("Step (s)", min_value=0.1, max_value=30.0, value=0.5, step=0.1)

    # Choose datasets (folder mode: allow all Dataset files)
    feat_datasets: list[tuple[str, ParseResult]] = datasets
    if source == "From folder" and folder_files:
        all_names = [p.name for p in folder_files]
        default_names = all_names[: min(6, len(all_names))]
        selected_names = st.multiselect(
            "Select files (from Dataset folder)",
            options=all_names,
            default=default_names,
            key="feat_files",
        )
        selected_paths = [p for p in folder_files if p.name in set(selected_names)]
        if len(selected_paths) > 20:
            st.warning("Loading many files can be slow. Showing first 20 selected files.")
            selected_paths = selected_paths[:20]
        if selected_paths:
            feat_datasets = load_from_paths(selected_paths)

    # Channel selection
    all_ch = sorted({c for _, r in feat_datasets for c in r.df.columns if c != "t"})
    sel_ch = st.multiselect("Channels to use", options=all_ch, default=all_ch, key="feat_channels")
    if not sel_ch:
        st.warning("Select at least one channel.")
        st.stop()

    # Baseline interval uses beginning of selected time range
    base_range = (float(t_range[0]), float(t_range[0] + float(baseline_s)))

    feat_frames: list[pd.DataFrame] = []
    for name, res in feat_datasets:
        d = res.df.copy()
        d = d[(d["t"] >= t_range[0]) & (d["t"] <= t_range[1])]
        if d.empty:
            continue
        d_norm, _r0 = normalize_df(d, sel_ch, mode=norm_mode, baseline_range_s=base_range)
        feat = window_features(d_norm, dataset_name=name, channels=sel_ch, window_s=float(window_s), step_s=float(step_s))
        if not feat.empty:
            feat_frames.append(feat)

    if not feat_frames:
        st.info("No features produced (check window/step and time range).")
        st.stop()

    feat_df = pd.concat(feat_frames, ignore_index=True)
    st.dataframe(feat_df.head(50), use_container_width=True, hide_index=True)
    st.download_button(
        "Download features (CSV)",
        data=feat_df.to_csv(index=False).encode("utf-8"),
        file_name="features_ml.csv",
        mime="text/csv",
        use_container_width=True,
    )

with main_tabs[6]:
    if not datasets:
        st.stop()

    st.subheader("ML prediction (time-series regression)")
    st.caption("Predict a future resistance value using lagged sensor history. Best for forecasting/denoising; slip classification is a separate model.")

    # Choose dataset for ML (single dataset recommended)
    ml_dataset_names = [name for name, _ in datasets]
    ml_dataset_choice = st.selectbox("Dataset", options=ml_dataset_names, index=0, key="ml_dataset")
    ml_res = next(r for (n, r) in datasets if n == ml_dataset_choice)
    df_ml = ml_res.df.copy()

    # Restrict to current time-range selection if available
    if t_range != (0.0, 0.0):
        df_ml = df_ml[(df_ml["t"] >= t_range[0]) & (df_ml["t"] <= t_range[1])]

    ch_all = [c for c in df_ml.columns if c != "t"]
    if not ch_all:
        st.warning("No channels found for ML.")
        st.stop()

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        target_ch = st.selectbox("Target channel to predict", options=ch_all, index=0, key="ml_target")
    with c2:
        horizon = st.number_input("Horizon (steps)", min_value=1, max_value=200, value=1, step=1, key="ml_horizon")
    with c3:
        n_lags = st.number_input("Lags", min_value=1, max_value=300, value=10, step=1, key="ml_lags")
    with c4:
        train_frac = st.slider("Train fraction", min_value=0.5, max_value=0.95, value=0.8, step=0.05, key="ml_train_frac")

    m1, m2 = st.columns([1, 2])
    with m1:
        model_type = st.selectbox(
            "Model",
            options=[("linear", "Linear regression"), ("rf", "Random forest")],
            index=0,
            format_func=lambda kv: kv[1],
            key="ml_model_type",
        )[0]
    with m2:
        feature_ch = st.multiselect(
            "Feature channels (inputs)",
            options=ch_all,
            default=ch_all,
            key="ml_feature_channels",
        )

    # Optional physical normalization before ML regression
    norm_mode = st.selectbox(
        "Pre-normalize channels",
        options=[("none", "None (raw)"), ("ratio", "R/R0"), ("frac", "ΔR/R0")],
        index=0,
        format_func=lambda kv: kv[1],
        key="ml_phys_norm_mode",
    )[0]
    baseline_len = st.number_input("Baseline length for R0 (s)", min_value=0.1, max_value=30.0, value=2.0, step=0.1, key="ml_base_len")

    if st.button("Train & predict", type="primary", use_container_width=True):
        try:
            base_range = (float(df_ml["t"].min()), float(df_ml["t"].min() + float(baseline_len)))
            df_use, _r0 = normalize_df(df_ml, feature_ch + [target_ch], mode=norm_mode, baseline_range_s=base_range)

            X, y, t_y = make_lagged_supervised(
                df_use,
                feature_channels=feature_ch,
                target_channel=target_ch,
                n_lags=int(n_lags),
                horizon=int(horizon),
            )

            res = train_and_predict(X, y, t_y, model_type=model_type, train_frac=float(train_frac))
        except Exception as e:
            st.error(str(e))
            st.stop()

        met = res.metrics
        k1, k2, k3 = st.columns(3)
        k1.metric("MAE", f"{met['mae']:.4g}")
        k2.metric("RMSE", f"{met['rmse']:.4g}")
        k3.metric("R²", "nan" if not np.isfinite(met["r2"]) else f"{met['r2']:.3f}")

        st.plotly_chart(
            actual_vs_pred_chart(res.t_true, res.y_true, res.y_pred, title=f"{ml_dataset_choice}: {target_ch} (test split)"),
            use_container_width=True,
            config=PLOTLY_CONFIG,
        )

        pred_df = pd.DataFrame({"t": res.t_true, "actual": res.y_true, "predicted": res.y_pred})
        st.download_button(
            "Download predictions (CSV)",
            data=pred_df.to_csv(index=False).encode("utf-8"),
            file_name="ml_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )

with main_tabs[7]:
    st.subheader("Discussion: object-wise trends (Orange vs Cylinder)")

    if source != "From folder" or not folder_files:
        st.info("Discussion tab uses files from the `Dataset/` folder. Switch Source to “From folder”.")
        st.stop()

    import re
    import plotly.express as px  # type: ignore[import-not-found]

    # Identify orange/cylinder r1/r2/r3 files by name
    def _parse_object_rep(name: str):
        n = name.lower()
        obj = "Orange" if "orange" in n else ("Cylinder" if "cylinder" in n else None)
        if obj is None:
            return None
        m = re.search(r"r\s*([1-3])", n)
        rep = f"r{m.group(1)}" if m else ""
        return obj, rep

    candidates_by_obj: dict[str, dict[str, list[Path]]] = {}
    for p in folder_files:
        pr = _parse_object_rep(p.name)
        if pr is None:
            continue
        obj, rep = pr
        if not rep:
            continue
        candidates_by_obj.setdefault(obj, {}).setdefault(rep, []).append(p)

    if not candidates_by_obj:
        st.info("No matching files found. Expected filenames containing “orange”/“cylinder” and “r1/r2/r3”.")
        st.stop()

    c1, c2 = st.columns([2, 1])
    with c1:
        norm_mode = st.selectbox(
            "Normalization (recommended for cross-object comparison)",
            options=[("none", "None (raw)"), ("ratio", "R/R0"), ("frac", "ΔR/R0")],
            index=2,
            format_func=lambda kv: kv[1],
            key="disc_norm_mode",
        )[0]
    with c2:
        base_len = st.number_input(
            "Baseline length (s)",
            min_value=0.1,
            max_value=30.0,
            value=2.0,
            step=0.1,
            key="disc_base_len",
        )

    finger_defs = {
        "Finger 1": ["CH1", "CH2", "CH3"],
        "Finger 2": ["CH4", "CH5", "CH6"],
        "Finger 3": ["CH7", "CH8", "CH9"],
    }

    st.subheader("Overall summary (single figure)")

    # Global slip timing controls
    st.subheader("Slip timing (abnormality-based) — overall")
    d1, d2, d3, d4 = st.columns([1, 1, 1, 2])
    with d1:
        thr_k = st.number_input(
            "Threshold multiplier (k)",
            min_value=1.0,
            max_value=20.0,
            value=6.0,
            step=0.5,
            key="disc_thr_k_overall",
        )
    with d2:
        min_slip_s = st.number_input(
            "Min slip duration (s)",
            min_value=0.0,
            max_value=10.0,
            value=0.6,
            step=0.1,
            key="disc_min_slip_overall",
        )
    with d3:
        stable_s = st.number_input(
            "Stable window (s)",
            min_value=0.2,
            max_value=20.0,
            value=2.0,
            step=0.2,
            key="disc_stable_overall",
        )
    with d4:
        st.caption(
            "Heuristic: detect slip onset when finger-mean |d/dt| exceeds baseline level × k. "
            "Stabilized when |d/dt| stays below the same threshold for Stable window."
        )

    # Flatten candidates and load once
    all_items: list[tuple[str, str, Path]] = []
    for obj, reps_map in candidates_by_obj.items():
        for rep, paths in reps_map.items():
            for p in paths:
                all_items.append((obj, rep, p))

    loaded = load_from_paths([p for _, _, p in all_items])
    if not loaded:
        st.info("No matching files found.")
        st.stop()

    long_rows: list[dict] = []
    timing_rows: list[dict] = []

    # Map loaded name -> (obj, rep) via filename
    lookup = {p.name: (obj, rep) for obj, rep, p in all_items}

    for name, res in loaded:
        obj, rep = lookup.get(name, ("", ""))
        label = f"{obj} {rep}".strip()
        df = res.df.copy()
        if t_range != (0.0, 0.0):
            df = df[(df["t"] >= t_range[0]) & (df["t"] <= t_range[1])]
        if df.empty:
            continue

        ch9 = sorted(
            [c for c in df.columns if c.startswith("CH")],
            key=lambda s: int(s[2:]) if s[2:].isdigit() else 999,
        )
        base_range = (float(df["t"].min()), float(df["t"].min() + float(base_len)))
        df_n, _ = normalize_df(df, ch9, mode=norm_mode, baseline_range_s=base_range)

        t = df_n["t"].to_numpy(dtype=float)
        dt = float(np.nanmedian(np.diff(t))) if t.size > 3 else float("nan")
        if not (np.isfinite(dt) and dt > 0):
            continue

        for finger, chs in finger_defs.items():
            chs = [c for c in chs if c in df_n.columns]
            if not chs:
                continue
            y = df_n[chs].mean(axis=1, skipna=True).to_numpy(dtype=float)
            for ti, yi in zip(t, y):
                long_rows.append({"finger": finger, "t": float(ti), "value": float(yi), "series": label, "trial": name})

            dy = np.gradient(y, dt)
            t0 = float(t[0])
            base_mask = (t >= base_range[0]) & (t <= base_range[1])
            if not base_mask.any():
                base_mask = np.arange(len(t)) < max(3, min(25, len(t)))
            base_abs = np.abs(dy[base_mask])
            med = float(np.nanmedian(base_abs)) if base_abs.size else 0.0
            mad = float(np.nanmedian(np.abs(base_abs - med))) if base_abs.size else 0.0
            sigma = 1.4826 * mad
            thr = med + float(thr_k) * (sigma if sigma > 0 else (np.nanstd(base_abs) if base_abs.size else 0.0))
            if not np.isfinite(thr) or thr <= 0:
                thr = float(np.nanmax(base_abs)) if base_abs.size else 0.0

            above = np.abs(dy) > thr if thr > 0 else np.zeros_like(dy, dtype=bool)
            min_len = max(1, int(round(float(min_slip_s) / dt)))
            abnormal_total_s = float(np.sum(above) * dt)

            slip_idx = None
            if above.any():
                run = 0
                for i, a in enumerate(above):
                    run = run + 1 if a else 0
                    if run >= min_len:
                        slip_idx = i - run + 1
                        break

            if slip_idx is None:
                timing_rows.append(
                    {
                        "trial": name,
                        "series": label,
                        "finger": finger,
                        "time_to_slip": np.nan,
                        "time_to_stable_after_slip": np.nan,
                        "abnormal_total_s": abnormal_total_s,
                        "abnormal_post_slip_s": np.nan,
                        "abnormal_fraction": abnormal_total_s / float(t[-1] - t[0]) if len(t) > 1 and np.isfinite(t[-1] - t[0]) and (t[-1] - t[0]) > 0 else np.nan,
                    }
                )
            else:
                stable_len = max(1, int(round(float(stable_s) / dt)))
                below = ~above
                stable_idx = None
                run = 0
                for j in range(slip_idx, len(below)):
                    run = run + 1 if below[j] else 0
                    if run >= stable_len:
                        stable_idx = j - run + 1
                        break

                t_slip = float(t[slip_idx])
                t_stable = float(t[stable_idx]) if stable_idx is not None else np.nan
                # Abnormality after slip: time above threshold from slip onset until stabilization (or end).
                end_idx = stable_idx if stable_idx is not None else len(t) - 1
                abnormal_post_slip_s = float(np.sum(above[slip_idx : end_idx + 1]) * dt)
                timing_rows.append(
                    {
                        "trial": name,
                        "series": label,
                        "finger": finger,
                        "time_to_slip": t_slip - t0,
                        "time_to_stable_after_slip": (t_stable - t_slip) if np.isfinite(t_stable) else np.nan,
                        "abnormal_total_s": abnormal_total_s,
                        "abnormal_post_slip_s": abnormal_post_slip_s,
                        "abnormal_fraction": abnormal_total_s / float(t[-1] - t[0]) if len(t) > 1 and np.isfinite(t[-1] - t[0]) and (t[-1] - t[0]) > 0 else np.nan,
                    }
                )

    if not long_rows:
        st.info("No data to plot (check time range).")
        st.stop()

    trend_df = pd.DataFrame(long_rows)
    fig = px.line(
        trend_df,
        x="t",
        y="value",
        color="series",
        facet_row="finger",
        title="Finger mean trends — Orange/Cylinder (r1–r3) in one figure",
    )
    fig.update_layout(height=820, margin=dict(l=60, r=20, t=60, b=40), legend_title_text="Object rep")
    st.plotly_chart(fig, use_container_width=True, config=PLOTLY_CONFIG)

    if timing_rows:
        timing_df = pd.DataFrame(timing_rows)
        st.subheader("Slip timing summary (fingers as rows)")

        timing_cols = [
            "time_to_slip",
            "time_to_stable_after_slip",
            "abnormal_total_s",
            "abnormal_post_slip_s",
            "abnormal_fraction",
        ]

        # Per file × finger table (median if duplicates)
        by_finger = (
            timing_df.groupby(["series", "trial", "finger"], sort=False)[timing_cols]
            .median(numeric_only=True)
            .reset_index()
        )

        # Add per-file median row (across fingers)
        med = (
            timing_df.groupby(["series", "trial"], sort=False)[timing_cols]
            .median(numeric_only=True)
            .reset_index()
        )
        med["finger"] = "Median (across fingers)"

        # Spread to see inclination/lead-lag across fingers
        spread = (
            timing_df.groupby(["series", "trial"], sort=False)["time_to_slip"]
            .agg(lambda s: float(np.nanmax(s) - np.nanmin(s)) if np.isfinite(s).any() else np.nan)
            .reset_index(name="slip_time_spread_s")
        )

        table = pd.concat([by_finger, med], ignore_index=True).merge(spread, on=["series", "trial"], how="left")
        # Keep the most important columns visible first.
        show_cols = [
            "series",
            "trial",
            "finger",
            "time_to_slip",
            "time_to_stable_after_slip",
            "abnormal_total_s",
            "abnormal_post_slip_s",
            "abnormal_fraction",
            "slip_time_spread_s",
        ]
        table = table[[c for c in show_cols if c in table.columns]]
        st.dataframe(
            table.sort_values(["series", "trial", "finger"]),
            use_container_width=True,
            hide_index=True,
        )

        # Keep the bar plot based on per-file median (across fingers)
        agg = med.merge(spread, on=["series", "trial"], how="left")

        bar = agg.melt(id_vars=["series", "trial"], var_name="metric", value_name="seconds")
        bar["metric"] = bar["metric"].map(
            {
                "time_to_slip": "Time to slip (s)",
                "time_to_stable_after_slip": "Time to stabilize after slip (s)",
            }
        )
        # Merge facets into a single shared x-axis by using a combined label.
        bar["x_label"] = bar["series"].astype(str) + " — " + bar["trial"].astype(str)
        fig_t = px.bar(
            bar,
            x="x_label",
            y="seconds",
            color="metric",
            barmode="group",
            title="Slip timing per file (single x-axis)",
        )
        fig_t.update_layout(height=520, margin=dict(l=40, r=20, t=60, b=140), legend_title_text="")
        fig_t.update_xaxes(title_text=None, tickangle=75)
        st.plotly_chart(fig_t, use_container_width=True, config=PLOTLY_CONFIG)

with main_tabs[8]:
    st.subheader("Mathematical modeling")
    img_path = Path(__file__).resolve().parent / "assets" / "mathematical_modeling_formulas.png"
    if img_path.exists():
        st.image(str(img_path), use_container_width=True)
        st.download_button(
            "Download formulas (PNG)",
            data=img_path.read_bytes(),
            file_name=img_path.name,
            mime="image/png",
        )
    else:
        st.info(f"Formula image not found: {img_path}")

    st.divider()
    st.subheader("Slip timing definitions (used in Discussion tab)")
    st.markdown("**Abnormality definition**")
    st.markdown(
        "We compute the finger signal as the mean of its 3 channels (e.g., Finger 1 = mean(CH1, CH2, CH3)), then compute:"
    )
    st.latex(r"\text{abnormal}(t)\iff \left|\frac{d(\mathrm{finger\_mean})}{dt}\right| > \tau")
    st.markdown(r"where \(\tau\) is the threshold estimated from a baseline window and scaled by the **Threshold multiplier** \(k\).")

    st.markdown("**Time to slip**")
    st.latex(r"t_{\text{slip}}=\min \left\{t: \text{abnormal}(t)\ \text{is true for at least }T_{\min}\right\}")
    st.latex(r"\text{time\_to\_slip}=t_{\text{slip}}-t_0")

    st.markdown("**Time to stabilize after slip**")
    st.latex(
        r"t_{\text{stable}}=\min \left\{t\ge t_{\text{slip}}: \neg\text{abnormal}(t)\ \text{is true for at least }T_{\text{stable}}\right\}"
    )
    st.latex(r"\text{time\_to\_stable\_after\_slip}=t_{\text{stable}}-t_{\text{slip}}")

    st.markdown("**Abnormality duration**")
    st.markdown(r"Let \(\Delta t\) be the median sample interval and let \(\mathbf{1}[\cdot]\) be the indicator function.")
    st.latex(r"\text{abnormal\_total\_s} \approx \Delta t \sum_i \mathbf{1}[\text{abnormal}(t_i)]")
    st.latex(
        r"\text{abnormal\_post\_slip\_s} \approx \Delta t \sum_{t_i\in[t_{\text{slip}},\,t_{\text{stable}}]} \mathbf{1}[\text{abnormal}(t_i)]"
    )
    st.latex(r"\text{abnormal\_fraction}=\frac{\text{abnormal\_total\_s}}{t_{\text{end}}-t_0}")

    st.markdown("**Slip-time spread**")
    st.markdown("For a given file, across the three fingers:")
    st.latex(r"\text{slip\_time\_spread\_s}=\max_f(\text{time\_to\_slip}_f)-\min_f(\text{time\_to\_slip}_f)")
    st.markdown(r"- Small spread \(\approx 0\): fingers slip at similar time.")
    st.markdown(r"- Large spread: one finger leads/lag (inclination).")

