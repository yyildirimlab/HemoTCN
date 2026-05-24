# -*- coding: utf-8 -*-
"""
hemotcn/io/mat.py
==================
Load hemodynamic correction data from MATLAB .mat files.

Supports both scipy.io (MATLAB <= 7.2) and h5py (MATLAB v7.3 / HDF5).

The loader uses score-based variable name detection to identify which
variables are blue, violet, and corrected traces -- it does NOT require
a specific naming convention.  The scoring rules are tuned to common
widefield naming patterns:

  Blue      : "blue", optionally "raw" or "dfof"
  Violet    : "violet", optionally "raw" or "dfof"
  Corrected : "hemodynamic", "subtr", "hemo", "correct", "resid"

Region name and hemisphere side are parsed from the filename itself
using the pattern:

  {region}{optional_digit}_{side}_{...}.mat

  Examples:
    MOp1_left_blueDfoF_...mat        -> region=MOp, side=left
    RSPagl1_right_blue_dFoF.mat      -> region=RSPagl, side=right
    SSp_ll1_bilateral_rawBlue...mat  -> region=SSp_ll, side=bilateral
    VISp_right_signal.mat            -> region=VISp, side=right

If region/side cannot be parsed from the filename, they are returned as
None and the caller must fill them in (e.g. from a sidecar YAML).
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import scipy.io as sio
    _SCIPY_AVAILABLE = True
except ImportError:
    _SCIPY_AVAILABLE = False

try:
    import h5py
    _H5PY_AVAILABLE = True
except ImportError:
    _H5PY_AVAILABLE = False

# Known region names that appear with a trailing "1" in local file naming.
# The digit is stripped to get the canonical Allen CCF name.
_LOCAL_SUFFIX_REGIONS = {
    "MOp1", "MOs1",
    "RSPagl1", "RSPd1", "RSPv1",
    "SSp_ll1", "SSp_tr1", "SSp_ul1",
    "VISa1", "VISam1", "VISpm1",
}

_SIDE_TOKENS = {"left", "right", "bilateral"}

_MATLAB_META_KEYS = {"__header__", "__version__", "__globals__"}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_mat_file(
    path: str | Path,
) -> Dict:
    """
    Load a single .mat file and return a dict with keys:
      blue       : np.ndarray [T]  float32  (or None if not found)
      violet     : np.ndarray [T]  float32  (or None if not found)
      corrected  : np.ndarray [T]  float32  (or None if not found)
      region     : str or None
      side       : str or None     ("left" | "right" | "bilateral")
      blue_var   : str  variable name chosen for blue
      violet_var : str  variable name chosen for violet
      corr_var   : str  variable name chosen for corrected
      source_file: str  absolute path
    """
    path = Path(path)
    candidates = _load_candidates(path)
    region, side = _parse_region_side(path.name)

    blue_var, blue   = _pick_variable(candidates, "blue")
    vio_var,  violet = _pick_variable(candidates, "violet")
    cor_var,  corr   = _pick_variable(candidates, "corrected")

    return {
        "blue":        blue,
        "violet":      violet,
        "corrected":   corr,
        "region":      region,
        "side":        side,
        "blue_var":    blue_var,
        "violet_var":  vio_var,
        "corr_var":    cor_var,
        "source_file": str(path.resolve()),
    }


def load_mat_session(
    mat_files: List[str | Path],
    fs_hz: float = 20.0,
) -> Dict:
    """
    Load a collection of .mat files representing one session
    (one file per region/side) and assemble them into a session dict.

    Parameters
    ----------
    mat_files : list of paths
        All .mat files for this session.  Each should contain signals
        for one (region, side) pair.
    fs_hz : float
        Assumed sampling rate in Hz (used if not embedded in the file).

    Returns
    -------
    dict with keys:
      blue       : float32  [T, n_roi]
      violet     : float32  [T, n_roi]   (may be all-NaN if not present)
      corrected  : float32  [T, n_roi]   (may be all-NaN if not present)
      region_names : list[str]  length n_roi  (canonical)
      sides        : list[str]  length n_roi
      fs_hz        : float
      source_files : list[str]  length n_roi
      missing_blue : list[str]  files where blue was not detected
    """
    if not _SCIPY_AVAILABLE and not _H5PY_AVAILABLE:
        raise ImportError("Install scipy and/or h5py to load .mat files.")

    cols_region  = []
    cols_side    = []
    cols_blue    = []
    cols_violet  = []
    cols_corr    = []
    cols_files   = []
    missing_blue = []

    for p in mat_files:
        rec = load_mat_file(p)

        if rec["blue"] is None:
            warnings.warn(
                f"No blue trace detected in {Path(p).name} -- file skipped.",
                UserWarning, stacklevel=2,
            )
            missing_blue.append(str(p))
            continue

        region = rec["region"] or "unknown"
        side   = rec["side"]   or "unknown"

        cols_region.append(region)
        cols_side.append(side)
        cols_blue.append(rec["blue"])
        cols_violet.append(rec["violet"])
        cols_corr.append(rec["corrected"])
        cols_files.append(rec["source_file"])

    if not cols_blue:
        raise ValueError("No usable blue traces found in the provided .mat files.")

    # Trim all traces to the shortest common length
    T = min(len(t) for t in cols_blue)
    blue      = np.column_stack([t[:T] for t in cols_blue]).astype(np.float32)
    violet    = _stack_or_nan(cols_violet, T)
    corrected = _stack_or_nan(cols_corr,  T)

    return {
        "blue":         blue,
        "violet":       violet,
        "corrected":    corrected,
        "region_names": cols_region,
        "sides":        cols_side,
        "fs_hz":        fs_hz,
        "source_files": cols_files,
        "missing_blue": missing_blue,
    }


def scan_mat_folder(
    folder: str | Path,
    recursive: bool = True,
) -> List[Path]:
    """
    Return all .mat files under folder (recursively by default).
    Excludes files whose stem contains 'atlas' (atlas registration files).
    """
    folder = Path(folder)
    pattern = "**/*.mat" if recursive else "*.mat"
    return [
        p for p in sorted(folder.glob(pattern))
        if "atlas" not in p.stem.lower()
    ]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_candidates(path: Path) -> Dict[str, np.ndarray]:
    """Load all numeric arrays from a .mat file as flat float32 vectors."""
    if not _SCIPY_AVAILABLE and not _H5PY_AVAILABLE:
        raise ImportError("scipy or h5py required to read .mat files.")

    if _SCIPY_AVAILABLE:
        try:
            mat = sio.loadmat(str(path))
            return {
                k: _flatten(v)
                for k, v in mat.items()
                if k not in _MATLAB_META_KEYS and isinstance(v, np.ndarray)
            }
        except (NotImplementedError, ValueError):
            pass  # fall through to h5py for v7.3

    if _H5PY_AVAILABLE:
        out = {}
        with h5py.File(str(path), "r") as f:
            for k in f.keys():
                obj = f[k]
                if isinstance(obj, h5py.Dataset):
                    try:
                        out[k] = _flatten(obj[()])
                    except Exception:
                        pass
        return out

    raise RuntimeError(f"Cannot load {path}: neither scipy nor h5py available.")


def _flatten(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    arr = np.squeeze(arr)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr.astype(np.float32)


def _score_variable_name(name: str, target: str) -> int:
    n = name.lower()
    if target == "blue":
        score = 0
        if "blue"   in n: score += 10
        if "raw"    in n: score += 1
        if "dfof"   in n: score += 1
        return score
    if target == "violet":
        score = 0
        if "violet" in n: score += 10
        if "raw"    in n: score += 1
        if "dfof"   in n: score += 1
        return score
    if target == "corrected":
        score = 0
        if "hemodynamic" in n: score += 8
        if "subtr"       in n: score += 6
        if "hemo"        in n: score += 3
        if "correct"     in n: score += 3
        if "resid"       in n: score += 2
        if "raw"         in n: score += 1
        if "dfof"        in n: score += 1
        return score
    return 0


def _pick_variable(
    candidates: Dict[str, np.ndarray],
    target: str,
) -> Tuple[Optional[str], Optional[np.ndarray]]:
    """Return (best_var_name, array) or (None, None) if nothing scores > 0."""
    scored = sorted(
        ((name, _score_variable_name(name, target)) for name in candidates),
        key=lambda x: (-x[1], x[0]),
    )
    if not scored or scored[0][1] <= 0:
        return None, None
    name = scored[0][0]
    return name, candidates[name]


def _parse_region_side(filename: str) -> Tuple[Optional[str], Optional[str]]:
    """
    Parse (region, side) from a MAT filename.

    Handles patterns like:
      MOp1_left_blueDfoF_...mat
      SSp_ll1_bilateral_...mat
      VISp_right_signal.mat
      RSPagl_left_trace.mat
    """
    stem = Path(filename).stem

    # Try to find a side token
    parts = stem.split("_")
    side = None
    side_idx = None
    for i, p in enumerate(parts):
        if p.lower() in _SIDE_TOKENS:
            side = p.lower()
            side_idx = i
            break

    if side_idx is None:
        return None, None

    # Region is everything before the side token, joined back with "_"
    region_raw = "_".join(parts[:side_idx])

    # Canonicalize: strip trailing digit (e.g. MOp1 -> MOp)
    region = _canonicalize_region(region_raw)

    return region, side


def _canonicalize_region(name: str) -> str:
    """Strip trailing layer-suffix digit from local region names."""
    if name in _LOCAL_SUFFIX_REGIONS:
        return name[:-1]
    # Also handle any region ending in a digit not in the explicit set
    # (e.g. if a new region appears with the same convention)
    if name and name[-1].isdigit():
        return name[:-1]
    return name


def _stack_or_nan(
    traces: List[Optional[np.ndarray]],
    T: int,
) -> np.ndarray:
    """Stack traces to [T, n] float32; columns with None become NaN."""
    n = len(traces)
    out = np.full((T, n), np.nan, dtype=np.float32)
    for i, t in enumerate(traces):
        if t is not None:
            out[:T, i] = t[:T]
    return out
