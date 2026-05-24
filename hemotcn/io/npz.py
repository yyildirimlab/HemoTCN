# -*- coding: utf-8 -*-
"""
hemotcn/io/npz.py
==================
Load hemodynamic data from .npz files.

Handles two formats:

1. Unified schema (output of HemoTCN's own data pipeline):
   Arrays: blue [T, n_roi], violet [T, n_roi], corrected [T, n_roi]
   Metadata: region_names, sides, fs_hz, indicator, lab, source, ...

2. Raw array format (ad-hoc user NPZs):
   The loader tries to find the blue array by name scoring (same logic
   as mat.py) and accepts any shape that can be interpreted as
   [T] or [T, n_roi].  Metadata must be supplied via sidecar YAML or
   passed as keyword arguments.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


# Keys that identify a unified-schema NPZ
_UNIFIED_REQUIRED = {"blue", "region_names", "sides"}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_npz_session(
    path: str | Path,
    fs_hz: float | None = None,
) -> Dict:
    """
    Load a .npz file as a session dict.

    Automatically detects unified vs raw format.

    Parameters
    ----------
    path : str or Path
    fs_hz : float, optional
        Override sampling rate.  Only used for raw-format NPZs where
        fs_hz is not embedded in the file.

    Returns
    -------
    dict with keys:
      blue         : float32  [T, n_roi]
      violet       : float32  [T, n_roi]   (all-NaN if absent)
      corrected    : float32  [T, n_roi]   (all-NaN if absent)
      region_names : list[str]  length n_roi
      sides        : list[str]  length n_roi
      fs_hz        : float
      indicator    : str or None
      lab          : str or None
      source       : str
      source_file  : str
    """
    path = Path(path)
    data = np.load(path, allow_pickle=True)

    if _is_unified(data):
        return _load_unified(data, path, fs_hz_override=fs_hz)
    else:
        return _load_raw(data, path, fs_hz_override=fs_hz)


def scan_npz_folder(
    folder: str | Path,
    recursive: bool = True,
) -> List[Path]:
    """Return all .npz files under folder."""
    folder = Path(folder)
    pattern = "**/*.npz" if recursive else "*.npz"
    return sorted(folder.glob(pattern))


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_unified(data: np.lib.npyio.NpzFile) -> bool:
    return _UNIFIED_REQUIRED.issubset(set(data.files))


def _get_str(data, key: str, default: str = "") -> str:
    if key not in data.files:
        return default
    v = data[key]
    if np.ndim(v) == 0:
        v = v.item()
    return default if v is None else str(v)


def _get_float(data, key: str, default: float = 20.0) -> float:
    if key not in data.files:
        return default
    try:
        v = data[key]
        if np.ndim(v) == 0:
            v = v.item()
        return float(v)
    except Exception:
        return default


def _load_unified(
    data: np.lib.npyio.NpzFile,
    path: Path,
    fs_hz_override: float | None,
) -> Dict:
    blue      = np.asarray(data["blue"],      dtype=np.float32)
    violet    = np.asarray(data["violet"],    dtype=np.float32) \
                if "violet"    in data.files else np.full_like(blue, np.nan)
    corrected = np.asarray(data["corrected"], dtype=np.float32) \
                if "corrected" in data.files else np.full_like(blue, np.nan)

    # Ensure [T, n_roi]
    if blue.ndim == 1:
        blue      = blue[:, None]
        violet    = violet[:, None]
        corrected = corrected[:, None]

    # Trim to common length
    T = min(blue.shape[0], violet.shape[0], corrected.shape[0])
    blue      = blue[:T]
    violet    = violet[:T]
    corrected = corrected[:T]

    region_names = [str(x) for x in data["region_names"].tolist()]
    sides        = [str(x) for x in data["sides"].tolist()]

    fs_hz = fs_hz_override or _get_float(data, "fs_hz", default=20.0)

    return {
        "blue":         blue,
        "violet":       violet,
        "corrected":    corrected,
        "region_names": region_names,
        "sides":        sides,
        "fs_hz":        fs_hz,
        "indicator":    _get_str(data, "indicator") or None,
        "lab":          _get_str(data, "lab")       or None,
        "source":       _get_str(data, "source", "npz"),
        "source_file":  str(path.resolve()),
        "format":       "unified",
    }


def _load_raw(
    data: np.lib.npyio.NpzFile,
    path: Path,
    fs_hz_override: float | None,
) -> Dict:
    """
    Best-effort load of an unstructured NPZ.  Tries to find blue by
    name scoring; everything else is None / placeholder.
    """
    from .mat import _score_variable_name  # reuse the same scoring logic

    keys = list(data.files)
    scored_blue = sorted(
        ((k, _score_variable_name(k, "blue")) for k in keys),
        key=lambda x: (-x[1], x[0]),
    )
    scored_corr = sorted(
        ((k, _score_variable_name(k, "corrected")) for k in keys),
        key=lambda x: (-x[1], x[0]),
    )
    scored_viol = sorted(
        ((k, _score_variable_name(k, "violet")) for k in keys),
        key=lambda x: (-x[1], x[0]),
    )

    def _pick(scored, threshold=1):
        if scored and scored[0][1] >= threshold:
            arr = np.asarray(data[scored[0][0]], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            return arr
        return None

    blue      = _pick(scored_blue)
    violet    = _pick(scored_viol)
    corrected = _pick(scored_corr)

    if blue is None:
        # Last resort: use the largest numeric array
        candidates = []
        for k in keys:
            try:
                arr = np.asarray(data[k], dtype=np.float32)
                if arr.ndim in (1, 2):
                    candidates.append((k, arr.size, arr))
            except Exception:
                pass
        if candidates:
            candidates.sort(key=lambda x: -x[1])
            arr = candidates[0][2]
            if arr.ndim == 1:
                arr = arr[:, None]
            blue = arr
            warnings.warn(
                f"Could not identify blue trace by name in {path.name}. "
                f"Using largest array '{candidates[0][0]}' as blue. "
                f"Please verify or provide a sidecar YAML.",
                UserWarning, stacklevel=3,
            )

    if blue is None:
        raise ValueError(f"No usable numeric array found in {path}")

    T, n_roi = blue.shape
    if violet    is None: violet    = np.full((T, n_roi), np.nan, dtype=np.float32)
    if corrected is None: corrected = np.full((T, n_roi), np.nan, dtype=np.float32)

    # Trim to common T
    T = min(blue.shape[0], violet.shape[0], corrected.shape[0])

    region_names = [f"region_{i}" for i in range(n_roi)]
    sides        = ["unknown"] * n_roi
    fs_hz        = fs_hz_override or 20.0

    warnings.warn(
        f"{path.name}: loaded as raw-format NPZ.  Region names set to "
        f"placeholders.  Provide a sidecar YAML (same name, .yaml extension) "
        f"with keys: region_names, sides, fs_hz, indicator, lab.",
        UserWarning, stacklevel=2,
    )

    return {
        "blue":         blue[:T],
        "violet":       violet[:T],
        "corrected":    corrected[:T],
        "region_names": region_names,
        "sides":        sides,
        "fs_hz":        fs_hz,
        "indicator":    None,
        "lab":          None,
        "source":       "npz_raw",
        "source_file":  str(path.resolve()),
        "format":       "raw",
    }
