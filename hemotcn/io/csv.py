# -*- coding: utf-8 -*-
"""
hemotcn/io/csv.py
==================
Load hemodynamic data from CSV / TSV files.

Expected format: one column per brain region, one row per time point.
Column headers are used as region names.

Conventions
-----------
- If the file has a 'time' or 't' column it is used to compute fs_hz
  and then dropped.
- Side is inferred from column headers if they contain '_left', '_right',
  or '_bilateral' suffixes (e.g. 'MOp_left').  Otherwise defaults to
  'bilateral'.
- Blue / violet / corrected are separate files.  If only one file is
  provided it is treated as the blue channel.
- Or, a single file may use a two-level column header where the first
  level is the channel type: blue, violet, corrected.

Users with non-standard layouts should load with pandas directly and
call hemotcn.pipeline.correct() with pre-assembled arrays.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_csv_session(
    blue_file:      str | Path,
    violet_file:    str | Path | None = None,
    corrected_file: str | Path | None = None,
    fs_hz:          float = 20.0,
    sep:            str   = ",",
) -> Dict:
    """
    Load a session from CSV/TSV files.

    Parameters
    ----------
    blue_file : path
        CSV with blue-channel dF/F.  Rows = time, columns = regions.
    violet_file : path, optional
        CSV with violet-channel dF/F.  Same layout.
    corrected_file : path, optional
        CSV with hemodynamically corrected dF/F.  Same layout.
    fs_hz : float
        Sampling rate in Hz.  Override by supplying a 'time' column.
    sep : str
        Column separator (default ','; use '\\t' for TSV).

    Returns
    -------
    dict with keys:
      blue, violet, corrected : float32 [T, n_roi]
      region_names : list[str]
      sides        : list[str]
      fs_hz        : float
      source_file  : str
    """
    import pandas as pd

    blue_path = Path(blue_file)
    df_blue, regions, sides, fs_hz = _load_signal_csv(blue_path, fs_hz, sep)
    T, n_roi = df_blue.shape

    if violet_file is not None:
        df_v, _, _, _ = _load_signal_csv(Path(violet_file), fs_hz, sep)
        violet = df_v.values[:T].astype(np.float32)
    else:
        violet = np.full((T, n_roi), np.nan, dtype=np.float32)

    if corrected_file is not None:
        df_c, _, _, _ = _load_signal_csv(Path(corrected_file), fs_hz, sep)
        corrected = df_c.values[:T].astype(np.float32)
    else:
        corrected = np.full((T, n_roi), np.nan, dtype=np.float32)

    return {
        "blue":         df_blue.values.astype(np.float32),
        "violet":       violet,
        "corrected":    corrected,
        "region_names": regions,
        "sides":        sides,
        "fs_hz":        fs_hz,
        "indicator":    None,
        "lab":          None,
        "source":       "csv",
        "source_file":  str(blue_path.resolve()),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_signal_csv(
    path: Path,
    default_fs: float,
    sep: str,
):
    """Load one CSV signal file.  Returns (df[T, n_roi], regions, sides, fs_hz)."""
    import pandas as pd

    df = pd.read_csv(path, sep=sep)

    # Drop time column and infer fs_hz if present
    fs_hz = default_fs
    time_cols = [c for c in df.columns if c.lower() in ("time", "t", "time_s", "times")]
    if time_cols:
        t = df[time_cols[0]].values
        if len(t) >= 2:
            dt = np.median(np.diff(t.astype(float)))
            if dt > 0:
                fs_hz = float(1.0 / dt)
        df = df.drop(columns=time_cols)

    # Parse region names and sides from column headers
    regions = []
    sides   = []
    for col in df.columns:
        col_lower = col.lower()
        if "_left" in col_lower:
            side   = "left"
            region = col[:col_lower.index("_left")]
        elif "_right" in col_lower:
            side   = "right"
            region = col[:col_lower.index("_right")]
        elif "_bilateral" in col_lower:
            side   = "bilateral"
            region = col[:col_lower.index("_bilateral")]
        else:
            side   = "bilateral"
            region = col
        regions.append(region.strip())
        sides.append(side)

    return df, regions, sides, fs_hz
