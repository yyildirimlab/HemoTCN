# -*- coding: utf-8 -*-
"""
components/file_picker.py
==========================
Native OS file/folder picker using tkinter.

Three modes exposed to the UI:
  - single   : user picks exactly one file (any supported type)
  - multi    : user picks multiple files with Shift/Ctrl (any mix of types)
  - folder   : user picks a folder; all sessions inside are used (batch)

All three modes show .npz, .nwb, and .mat in the same dialog —
no type separation needed.

Falls back to a plain text input when tkinter has no display (headless server).
"""

from __future__ import annotations
import streamlit as st
from pathlib import Path


# ── Supported session file types ─────────────────────────────────────────────
SESSION_FILETYPES = [
    ("Session files",  "*.npz *.nwb *.mat"),
    ("NPZ files",      "*.npz"),
    ("NWB files",      "*.nwb"),
    ("MAT files",      "*.mat"),
    ("All files",      "*.*"),
]

WEIGHTS_FILETYPES = [
    ("PyTorch weights", "*.pt *.pth"),
    ("All files",       "*.*"),
]


# ── tkinter availability (cached) ─────────────────────────────────────────────
_TK_OK: bool | None = None

def _has_tkinter() -> bool:
    global _TK_OK
    if _TK_OK is None:
        try:
            import tkinter as tk
            r = tk.Tk(); r.withdraw(); r.destroy()
            _TK_OK = True
        except Exception:
            _TK_OK = False
    return _TK_OK


# ── Low-level dialog caller ───────────────────────────────────────────────────
def _open_dialog(state_key: str, mode: str, filetypes: list, title: str):
    """Open a tkinter dialog and store result in session_state[state_key]."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.wm_attributes("-topmost", True)   # float above Streamlit window on Windows

    try:
        if mode == "folder":
            result = filedialog.askdirectory(title=title)
            st.session_state[state_key] = str(Path(result)) if result else None

        elif mode == "multi":
            results = filedialog.askopenfilenames(title=title, filetypes=filetypes)
            st.session_state[state_key] = [str(Path(p)) for p in results] if results else None

        else:  # single
            result = filedialog.askopenfilename(title=title, filetypes=filetypes)
            st.session_state[state_key] = str(Path(result)) if result else None

    finally:
        root.destroy()


# ── Core widget ───────────────────────────────────────────────────────────────
def file_picker(
    label:     str,
    mode:      str  = "single",        # "single" | "multi" | "folder"
    filetypes: list | None = None,
    key:       str  = "fp",
    help_text: str  = "",
    btn_label: str  = "",
) -> str | list[str] | None:
    """
    Render a Browse button that opens a native OS dialog.

    Returns
    -------
    str        — for mode="single" or mode="folder"
    list[str]  — for mode="multi"
    None       — nothing selected yet
    """
    if filetypes is None:
        filetypes = SESSION_FILETYPES

    state_key = f"_fp_{key}_val"

    # ── Tkinter path ──────────────────────────────────────────────────────────
    if _has_tkinter():

        current = st.session_state.get(state_key)

        # Show what's currently selected
        if current:
            if isinstance(current, list):
                st.markdown(
                    f'<div style="font-size:0.82rem; color:#94A3B8; '
                    f'margin-bottom:0.3rem;">'
                    f'<b>{len(current)}</b> file(s) selected</div>',
                    unsafe_allow_html=True,
                )
                with st.expander("View selected paths", expanded=False):
                    st.code("\n".join(current))
            else:
                name = Path(current).name
                st.markdown(
                    f'<div style="font-size:0.82rem; color:#94A3B8; '
                    f'margin-bottom:0.3rem; word-break:break-all;">'
                    f'<b>{name}</b><br>'
                    f'<span style="font-size:0.75rem;">{current}</span></div>',
                    unsafe_allow_html=True,
                )

        # Default button labels
        if not btn_label:
            btn_label = {
                "single": "Browse for file…",
                "multi":  "Browse for files…",
                "folder": "Browse for folder…",
            }.get(mode, "Browse…")

        # Dialog titles
        dialog_title = {
            "single": "Select session file",
            "multi":  "Select session files  (Shift/Ctrl for multiple)",
            "folder": "Select session folder",
        }.get(mode, "Select")

        col_btn, col_clear = st.columns([4, 1])
        with col_btn:
            if st.button(btn_label, key=f"_{key}_browse"):
                _open_dialog(state_key, mode, filetypes, dialog_title)
                st.rerun()
        if current:
            with col_clear:
                if st.button("✕ Clear", key=f"_{key}_clear"):
                    st.session_state[state_key] = None
                    st.rerun()

        if help_text:
            st.caption(help_text)

        return st.session_state.get(state_key)

    # ── Fallback: plain text input ────────────────────────────────────────────
    else:
        st.caption("⚠ tkinter unavailable — enter path(s) manually.")
        if mode == "multi":
            raw = st.text_area(
                label, placeholder="One file path per line",
                key=f"_{key}_text", help=help_text, height=120,
            )
            if raw.strip():
                paths = [p.strip() for p in raw.splitlines() if p.strip()]
                st.session_state[state_key] = paths
                return paths
        else:
            raw = st.text_input(
                label,
                placeholder="/path/to/session.npz  or  C:\\path\\to\\folder",
                key=f"_{key}_text", help=help_text,
            )
            if raw.strip():
                st.session_state[state_key] = raw.strip()
                return raw.strip()
        return None


# ── Named convenience pickers ─────────────────────────────────────────────────

def pick_session_file(key: str = "sess_single") -> str | None:
    """Single session file — .npz, .nwb, or .mat all shown."""
    return file_picker(
        "Session file",
        mode="single",
        filetypes=SESSION_FILETYPES,
        key=key,
        help_text="Pick one .npz, .nwb, or .mat session file.",
    )


def pick_session_files(key: str = "sess_multi") -> list[str] | None:
    """Multiple session files — Shift/Ctrl to select several at once."""
    return file_picker(
        "Session files",
        mode="multi",
        filetypes=SESSION_FILETYPES,
        key=key,
        help_text="Hold Shift or Ctrl to select multiple files.",
    )


def pick_session_folder(key: str = "sess_folder") -> str | None:
    """Folder — all sessions inside will be processed."""
    return file_picker(
        "Session folder",
        mode="folder",
        key=key,
        help_text="All .npz, .nwb, and .mat sessions found recursively will be used.",
    )


def pick_weights_file(key: str = "weights") -> str | None:
    """Single .pt/.pth weights file."""
    return file_picker(
        "Model weights (.pt)",
        mode="single",
        filetypes=WEIGHTS_FILETYPES,
        key=key,
        help_text="Select a HemoTCN .pt checkpoint file.",
    )


def pick_output_folder(key: str = "out_folder") -> str | None:
    """Output folder for saving results."""
    return file_picker(
        "Output folder",
        mode="folder",
        key=key,
        help_text="Corrected files will be saved here.",
    )
