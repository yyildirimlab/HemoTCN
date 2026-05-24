# -*- coding: utf-8 -*-
"""
app/components/session_loader.py
==================================
Reusable Streamlit widget for loading a session from disk.
Returns a session dict or None if no valid session is loaded.
"""

from __future__ import annotations
import sys
from pathlib import Path
import streamlit as st

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO))


def session_loader_widget(key_prefix: str = "sess") -> dict | None:
    """
    Renders a folder-path text input + load button.
    Returns the loaded session dict, or None.
    Caches the result in st.session_state under key_prefix.
    """
    from hemotcn.io.mat import scan_mat_folder, load_mat_session
    from hemotcn.io     import load_session

    cache_key = f"{key_prefix}_session"
    path_key  = f"{key_prefix}_path"

    folder = st.text_input(
        "Session folder or file path",
        key=path_key,
        placeholder="/path/to/session_folder  or  /path/to/session.npz",
        help="For .mat sessions: point to the folder containing all region .mat files.\n"
             "For .npz / .nwb / .csv: point directly to the file.",
    )

    col1, col2 = st.columns([1, 4])
    load_clicked = col1.button("Load Session", key=f"{key_prefix}_load_btn")

    if load_clicked and folder:
        p = Path(folder.strip())
        with st.spinner("Loading session..."):
            try:
                if p.is_dir():
                    mat_files = scan_mat_folder(p, recursive=False)
                    if not mat_files:
                        # Try one level deeper (session subfolders)
                        mat_files = scan_mat_folder(p, recursive=True)
                    if not mat_files:
                        st.error(f"No .mat files found in {p}. "
                                 f"Try pointing to a .npz, .nwb, or .csv file instead.")
                        return None
                    sess = load_mat_session(mat_files, fs_hz=20.0)
                else:
                    sess = load_session(p)

                st.session_state[cache_key] = sess
                n_roi = len(sess["region_names"])
                T     = sess["blue"].shape[0]
                st.success(
                    f"Loaded {n_roi} regions, {T} frames "
                    f"({T / sess.get('fs_hz', 20.0):.1f} s)"
                )
            except Exception as e:
                st.error(f"Failed to load session: {e}")
                return None

    return st.session_state.get(cache_key)


def region_selector(session: dict, key: str = "region_sel") -> tuple[int, str, str]:
    """
    Dropdown to pick a (region, side) column from a loaded session.
    Returns (col_index, region_name, side).
    """
    if session is None:
        return 0, "", ""

    labels = [
        f"{r}  [{s}]"
        for r, s in zip(session["region_names"], session["sides"])
    ]
    choice = st.selectbox("Region / side to preview", labels, key=key)
    idx    = labels.index(choice)
    return idx, session["region_names"][idx], session["sides"][idx]
