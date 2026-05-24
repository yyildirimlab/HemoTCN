"""
hemotcn.io
===========
Multi-format data loaders for widefield calcium imaging sessions.

Supported formats
-----------------
.mat  -- MATLAB files (scipy.io or h5py for v7.3)
.npz  -- NumPy archives (unified schema or raw arrays)
.nwb  -- Neurodata Without Borders (pynwb; BraiDyn layout)
.csv  -- Plain tabular files (one column per region)

All loaders return a session dict with at minimum:
  blue         : float32 [T, n_roi]
  region_names : list[str]
  sides        : list[str]
  fs_hz        : float

Use load_session() for automatic format detection, or import the
individual loaders directly.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional

from .mat import load_mat_file, load_mat_session, scan_mat_folder
from .npz import load_npz_session, scan_npz_folder
from .csv import load_csv_session


def load_session(
    path:   str | Path,
    fs_hz:  float | None = None,
    **kwargs,
) -> Dict:
    """
    Auto-detect format and load a session from a single file.

    For .mat files, loads the single file as a one-ROI session.
    To load a multi-ROI session from many .mat files, use
    load_mat_session(list_of_paths) directly.

    Parameters
    ----------
    path : str or Path
    fs_hz : float, optional
        Override sampling rate.

    Returns
    -------
    Session dict (see module docstring for keys).
    """
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".mat":
        rec = load_mat_file(path)
        blue = rec["blue"]
        if blue is None:
            raise ValueError(f"No blue trace found in {path.name}")
        T = len(blue)
        n = 1
        return {
            "blue":         blue[:, None].astype("float32"),
            "violet":       (rec["violet"][:, None].astype("float32")
                             if rec["violet"] is not None
                             else _nan(T, n)),
            "corrected":    (rec["corrected"][:, None].astype("float32")
                             if rec["corrected"] is not None
                             else _nan(T, n)),
            "region_names": [rec["region"] or "unknown"],
            "sides":        [rec["side"]   or "unknown"],
            "fs_hz":        fs_hz or 20.0,
            "indicator":    None,
            "lab":          None,
            "source":       "mat",
            "source_file":  rec["source_file"],
        }

    elif suffix == ".npz":
        return load_npz_session(path, fs_hz=fs_hz)

    elif suffix == ".nwb":
        from .nwb import load_nwb_session
        return load_nwb_session(path, fs_hz=fs_hz)

    elif suffix in (".csv", ".tsv"):
        sep = "\t" if suffix == ".tsv" else ","
        return load_csv_session(path, fs_hz=fs_hz or 20.0, sep=sep)

    else:
        raise ValueError(
            f"Unrecognised file format: '{suffix}'.  "
            f"Supported: .mat, .npz, .nwb, .csv, .tsv"
        )


def scan_folder(
    folder:    str | Path,
    formats:   Optional[List[str]] = None,
    recursive: bool = True,
) -> Dict[str, List[Path]]:
    """
    Scan a folder for all supported data files.

    Parameters
    ----------
    folder : str or Path
    formats : list of str, optional
        Subset of ['.mat', '.npz', '.nwb', '.csv', '.tsv'].
        Default: all supported formats.
    recursive : bool

    Returns
    -------
    dict mapping extension -> list of Path objects found.
    """
    folder  = Path(folder)
    formats = formats or [".mat", ".npz", ".nwb", ".csv", ".tsv"]
    result  = {}

    pattern = "**/*" if recursive else "*"
    for p in sorted(folder.glob(pattern)):
        ext = p.suffix.lower()
        if ext in formats:
            result.setdefault(ext, []).append(p)

    total = sum(len(v) for v in result.values())
    if total == 0:
        warnings.warn(
            f"No supported data files found under {folder}.",
            UserWarning, stacklevel=2,
        )
    return result


def _nan(T: int, n: int) -> "np.ndarray":
    import numpy as np
    return np.full((T, n), float("nan"), dtype="float32")
