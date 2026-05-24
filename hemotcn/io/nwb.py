# -*- coding: utf-8 -*-
"""
hemotcn/io/nwb.py
==================
Load hemodynamic data from NWB (Neurodata Without Borders) files.

Targets the BraiDyn / Kondo 2025 DANDI dataset layout:
  processing['ophys']['DfOverF']
    dFF_B  -- blue channel dF/F
    dFF_V  -- violet channel dF/F
    dFF    -- hemodynamically corrected dF/F

ROI names follow the pattern 'MOp_l', 'VISp_r' (region_side).

Other NWB layouts may require a custom loader; this module is a
starting point and documents the interface expected by pipeline.py.

Requires: pynwb  (pip install pynwb)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    from pynwb import NWBHDF5IO
    _PYNWB_AVAILABLE = True
except ImportError:
    _PYNWB_AVAILABLE = False

# Series names used in the BraiDyn dataset
_SERIES_BLUE      = "dFF_B"
_SERIES_VIOLET    = "dFF_V"
_SERIES_CORRECTED = "dFF"

_PROCESSING_MODULE = "ophys"
_DATA_INTERFACE    = "DfOverF"

_FALLBACK_FS_HZ    = 29.952468


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_nwb_session(
    path:     str | Path,
    fs_hz:    float | None = None,
) -> Dict:
    """
    Load a session from a .nwb file.

    Parameters
    ----------
    path : str or Path
    fs_hz : float, optional
        Override the sampling rate detected from the file.

    Returns
    -------
    dict with keys:
      blue, violet, corrected : float32 [T, n_roi]
      region_names : list[str]
      sides        : list[str]
      fs_hz        : float
      indicator    : str or None
      lab          : str or None
      source       : "nwb"
      source_file  : str
    """
    if not _PYNWB_AVAILABLE:
        raise ImportError(
            "pynwb is required to load NWB files.  "
            "Install it with: pip install pynwb"
        )

    path = Path(path)

    with NWBHDF5IO(str(path), "r", load_namespaces=True) as io:
        nwb = io.read()

        try:
            iface = nwb.processing[_PROCESSING_MODULE][_DATA_INTERFACE]
        except KeyError:
            raise ValueError(
                f"Could not find processing['{_PROCESSING_MODULE}']"
                f"['{_DATA_INTERFACE}'] in {path.name}.  "
                f"This loader targets the BraiDyn/Kondo 2025 NWB layout.  "
                f"For other datasets, load with pynwb directly."
            )

        series_names = list(iface.roi_response_series.keys())

        # Detect blue series
        blue_name = _find_series(series_names, "blue", candidates=[_SERIES_BLUE])
        vio_name  = _find_series(series_names, "violet", candidates=[_SERIES_VIOLET])
        cor_name  = _find_series(series_names, "corrected", candidates=[_SERIES_CORRECTED])

        if blue_name is None:
            raise ValueError(
                f"Cannot identify blue series in {path.name}.  "
                f"Available series: {series_names}"
            )

        blue_series = iface.roi_response_series[blue_name]
        fs_detected = _get_series_fs(blue_series)
        fs_used     = fs_hz or fs_detected

        blue      = _load_series_data(blue_series)
        roi_names = _get_roi_names(blue_series)

        violet    = _load_series_data(iface.roi_response_series[vio_name]) \
                    if vio_name else np.full_like(blue, np.nan)
        corrected = _load_series_data(iface.roi_response_series[cor_name]) \
                    if cor_name else np.full_like(blue, np.nan)

    # Parse region names and sides from ROI names (e.g. "MOp_l" -> MOp, left)
    region_names, sides = _parse_roi_names(roi_names)

    # Synthesize bilateral as mean(left, right) -- matching training pipeline
    blue, violet, corrected, region_names, sides = _add_bilateral(
        blue, violet, corrected, region_names, sides
    )

    # Trim to common length
    T = min(blue.shape[0], violet.shape[0], corrected.shape[0])

    return {
        "blue":         blue[:T].astype(np.float32),
        "violet":       violet[:T].astype(np.float32),
        "corrected":    corrected[:T].astype(np.float32),
        "region_names": region_names,
        "sides":        sides,
        "fs_hz":        fs_used,
        "indicator":    None,  # not embedded in NWB; user must specify
        "lab":          None,
        "source":       "nwb",
        "source_file":  str(path.resolve()),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _find_series(
    available: List[str],
    target: str,
    candidates: List[str],
) -> Optional[str]:
    """Return the first candidate found in available, else None."""
    for c in candidates:
        if c in available:
            return c
    return None


def _get_series_fs(series) -> float:
    rate = getattr(series, "rate", None)
    if rate is not None:
        try:
            return float(rate)
        except Exception:
            pass
    ts = getattr(series, "timestamps", None)
    if ts is not None:
        try:
            ts_arr = np.asarray(ts[:])
            if len(ts_arr) >= 2:
                dt = float(np.median(np.diff(ts_arr)))
                if dt > 0:
                    return 1.0 / dt
        except Exception:
            pass
    return _FALLBACK_FS_HZ


def _load_series_data(series) -> np.ndarray:
    """Return [T, n_roi] float32."""
    data = np.asarray(series.data[:], dtype=np.float32)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D series data, got shape {data.shape}")
    # NWB convention is [time, roi]; some files are transposed
    if data.shape[0] < data.shape[1]:
        data = data.T
    return data


def _get_roi_names(series) -> List[str]:
    try:
        tbl = series.rois.table
        if "roi_name" in tbl.colnames:
            return [str(x) for x in tbl["roi_name"].data[:]]
    except Exception:
        pass
    return []


def _parse_roi_names(
    roi_names: List[str],
) -> tuple[List[str], List[str]]:
    """
    Parse BraiDyn-style ROI names: 'MOp_l' -> ('MOp', 'left').
    """
    regions = []
    sides   = []
    for name in roi_names:
        if name.endswith("_l"):
            regions.append(name[:-2])
            sides.append("left")
        elif name.endswith("_r"):
            regions.append(name[:-2])
            sides.append("right")
        else:
            regions.append(name)
            sides.append("unknown")
    return regions, sides


def _add_bilateral(
    blue:         np.ndarray,
    violet:       np.ndarray,
    corrected:    np.ndarray,
    region_names: List[str],
    sides:        List[str],
) -> tuple:
    """
    Synthesize bilateral columns as mean(left, right) where both exist,
    matching the training data pipeline.
    """
    T = blue.shape[0]

    # Index columns by region
    from collections import defaultdict
    by_region: dict = defaultdict(dict)
    for i, (r, s) in enumerate(zip(region_names, sides)):
        by_region[r][s] = i

    new_regions = list(region_names)
    new_sides   = list(sides)
    extra_blue      = []
    extra_violet    = []
    extra_corrected = []

    for region, side_map in by_region.items():
        if "left" in side_map and "right" in side_map and "bilateral" not in side_map:
            li, ri = side_map["left"], side_map["right"]
            extra_blue.append((blue[:, li] + blue[:, ri]) / 2)
            extra_violet.append((violet[:, li] + violet[:, ri]) / 2)
            extra_corrected.append((corrected[:, li] + corrected[:, ri]) / 2)
            new_regions.append(region)
            new_sides.append("bilateral")

    if extra_blue:
        blue      = np.column_stack([blue]      + [e[:, None] for e in extra_blue])
        violet    = np.column_stack([violet]    + [e[:, None] for e in extra_violet])
        corrected = np.column_stack([corrected] + [e[:, None] for e in extra_corrected])

    return blue, violet, corrected, new_regions, new_sides
