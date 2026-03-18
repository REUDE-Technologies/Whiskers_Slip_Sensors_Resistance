from __future__ import annotations

from pathlib import Path

import streamlit as st

from timeseries_parser import ParseResult, parse_any, parse_export_text


def dataset_label(name: str, idx: int) -> str:
    return name.strip() if name else f"dataset_{idx+1}"


def list_dataset_folder_files(dataset_dir: Path) -> list[Path]:
    exts = {".csv", ".tsv", ".txt"}
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        return []
    return sorted(
        [p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in exts],
        key=lambda p: p.name.lower(),
    )[:200]


def load_from_uploads(files: list[st.runtime.uploaded_file_manager.UploadedFile]) -> list[tuple[str, ParseResult]]:
    out: list[tuple[str, ParseResult]] = []
    for i, f in enumerate(files):
        label = dataset_label(f.name, i)
        res = parse_any(f.name, f.getvalue())
        out.append((label, res))
    return out


def load_from_paste(pasted: list[str]) -> list[tuple[str, ParseResult]]:
    out: list[tuple[str, ParseResult]] = []
    for i, txt in enumerate(pasted[:6]):
        if not txt.strip():
            continue
        label = f"pasted_{i+1}"
        res = parse_export_text(txt)
        out.append((label, res))
    return out


def load_from_paths(paths: list[Path]) -> list[tuple[str, ParseResult]]:
    out: list[tuple[str, ParseResult]] = []
    for i, p in enumerate(paths):
        label = dataset_label(p.name, i)
        data = p.read_bytes()
        res = parse_any(p.name, data)
        out.append((label, res))
    return out

