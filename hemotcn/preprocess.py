# -*- coding: utf-8 -*-
"""
hemotcn/preprocess.py
======================
Signal preprocessing utilities used by both inference and training.

Functions
---------
resample_to_target   -- polyphase resampling to the model's fs (20 Hz)
compute_dfof         -- F -> dF/F using a rolling or baseline mean
canonicalize_region  -- strip local naming artefacts
validate_session     -- check shapes, region names, warn about unknowns
normalize_to_training -- Option B blue-only amplitude normalization

Option B (normalize_to_training)
---------------------------------
When the user has NO violet/corrected data (blue-only), the model can
still run but its corrections assume the input amplitude and variance
match the training distribution.  normalize_to_training() applies a
simple percentile-based rescaling so the blue signal's amplitude
envelope matches the training data statistics.  This is the recommended
first step for external labs whose acquisition parameters (laser power,
indicator expression, etc.) differ from the training set.
"""

from __future__ import annotations

import warnings
from fractions import Fraction
from typing import Dict, List, Optional, Tuple

import numpy as np

# Training set statistics (blue dF/F, all indicators, computed over
# the combined_windows_dataset.npz).
# These are used by normalize_to_training() (Option B).
_TRAIN_BLUE_P5   = -0.0082    # 5th  percentile of windowed blue samples
_TRAIN_BLUE_P95  =  0.0204    # 95th percentile
_TRAIN_BLUE_MEAN =  0.0023    # mean

# Allen CCF canonical region names supported by the pretrained models
SUPPORTED_REGIONS = frozenset([
    "AUDp", "AUDs", "MOp", "MOs", "OB",
    "RSPagl", "RSPd", "RSPv",
    "SSp_bfd", "SSp_ll", "SSp_m", "SSp_n", "SSp_tr",
    "SSp_ul", "SSp_un", "SSs",
    "VISa", "VISal", "VISam", "VISl", "VISp", "VISpm", "VISrl",
])

# Digit-suffixed local names -> canonical
_LOCAL_SUFFIX_MAP = {
    "MOp1": "MOp", "MOs1": "MOs",
    "RSPagl1": "RSPagl", "RSPd1": "RSPd", "RSPv1": "RSPv",
    "SSp_ll1": "SSp_ll", "SSp_tr1": "SSp_tr", "SSp_ul1": "SSp_ul",
    "VISa1": "VISa", "VISam1": "VISam", "VISpm1": "VISpm",
}


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------

def resample_to_target(
    arr:    np.ndarray,
    src_fs: float,
    tgt_fs: float = 20.0,
) -> np.ndarray:
    """
    Resample [T, n_roi] (or [T]) from src_fs to tgt_fs using polyphase
    filtering.  No-op if rates match within 1e-3 Hz.

    Returns float32 array of same rank.
    """
    from scipy.signal import resample_poly

    if abs(src_fs - tgt_fs) < 1e-3:
        return arr.astype(np.float32, copy=False)

    ratio = Fraction(tgt_fs / src_fs).limit_denominator(1000)
    out   = resample_poly(arr, up=ratio.numerator, down=ratio.denominator, axis=0)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# dF/F computation
# ---------------------------------------------------------------------------

def compute_dfof(
    F:           np.ndarray,
    method:      str   = "percentile",
    percentile:  float = 10.0,
    window_sec:  float = 60.0,
    fs_hz:       float = 20.0,
    eps:         float = 1e-6,
) -> np.ndarray:
    """
    Convert raw fluorescence F [T, n_roi] to dF/F = (F - F0) / F0.

    Parameters
    ----------
    method : str
        'percentile'  -- F0 = global percentile of each column (fast, stable).
        'rolling'     -- F0 = rolling percentile (handles slow drift).
    percentile : float
        Percentile to use as baseline F0 (default 10).
    window_sec : float
        Window length in seconds for rolling method.
    fs_hz : float
        Sampling rate (used only for rolling method).
    eps : float
        Small constant added to F0 to avoid division by zero.

    Returns
    -------
    dFoF : float32 [T, n_roi]
    """
    F = np.asarray(F, dtype=np.float64)
    if F.ndim == 1:
        F = F[:, None]
        squeeze = True
    else:
        squeeze = False

    if method == "percentile":
        F0 = np.percentile(F, percentile, axis=0, keepdims=True)
    elif method == "rolling":
        window = max(1, int(window_sec * fs_hz))
        F0 = _rolling_percentile(F, window, percentile)
    else:
        raise ValueError(f"Unknown dF/F method '{method}'. "
                         f"Choose 'percentile' or 'rolling'.")

    dFoF = (F - F0) / (F0 + eps)
    dFoF = dFoF.astype(np.float32)

    return dFoF[:, 0] if squeeze else dFoF


def _rolling_percentile(F: np.ndarray, window: int, pct: float) -> np.ndarray:
    """Rolling percentile baseline, padded at edges."""
    T, n = F.shape
    F0 = np.empty_like(F)
    half = window // 2
    for t in range(T):
        lo = max(0, t - half)
        hi = min(T, t + half + 1)
        F0[t] = np.percentile(F[lo:hi], pct, axis=0)
    return F0


# ---------------------------------------------------------------------------
# Region canonicalization
# ---------------------------------------------------------------------------

def canonicalize_region(name: str) -> str:
    """
    Convert a region name to its Allen CCF canonical form.

    Handles:
    - Digit-suffixed local names: 'MOp1' -> 'MOp'
    - Leading/trailing whitespace
    - Any trailing single digit not in the explicit map (defensive fallback)
    """
    name = name.strip()
    if name in _LOCAL_SUFFIX_MAP:
        return _LOCAL_SUFFIX_MAP[name]
    # Defensive: strip any trailing digit
    if name and name[-1].isdigit():
        return name[:-1]
    return name


def canonicalize_region_list(names: List[str]) -> List[str]:
    return [canonicalize_region(n) for n in names]


# ---------------------------------------------------------------------------
# Session validation
# ---------------------------------------------------------------------------

def validate_session(
    session:    Dict,
    enc:        Dict,
    indicator:  str,
    verbose:    bool = True,
) -> Tuple[List[int], List[str]]:
    """
    Validate a session dict against the model's encoding maps.

    Parameters
    ----------
    session : dict  (output of any io loader)
    enc     : dict  (encoding maps from registry.load_model)
    indicator : str  e.g. 'GCaMP6f', 'GCaMP6s', 'jGCaMP8m'

    Returns
    -------
    valid_cols   : list[int]  column indices that can be processed
    skip_reasons : list[str]  human-readable reason for each skipped column
    """
    region_to_idx = enc["region_to_idx"]
    side_to_idx   = enc["side_to_idx"]
    ind_to_idx    = enc["indicator_to_idx"]

    if indicator not in ind_to_idx:
        raise ValueError(
            f"Indicator '{indicator}' not in model vocabulary.  "
            f"Supported: {list(ind_to_idx.keys())}"
        )

    regions = session["region_names"]
    sides   = session["sides"]

    valid_cols   = []
    skip_reasons = []

    for i, (r, s) in enumerate(zip(regions, sides)):
        r_canon = canonicalize_region(r)
        if r_canon not in region_to_idx:
            reason = (f"col {i} ({r} -> {r_canon}, {s}): "
                      f"region not in model vocabulary -- skipped")
            skip_reasons.append(reason)
            if verbose:
                warnings.warn(reason, UserWarning, stacklevel=3)
            continue
        if s not in side_to_idx:
            reason = (f"col {i} ({r_canon}, {s}): "
                      f"side '{s}' not in model vocabulary -- skipped")
            skip_reasons.append(reason)
            if verbose:
                warnings.warn(reason, UserWarning, stacklevel=3)
            continue
        valid_cols.append(i)

    if not valid_cols:
        all_regions = [canonicalize_region(r) for r in regions]
        raise ValueError(
            f"No columns could be processed.  "
            f"Session regions: {all_regions}  "
            f"Model regions: {sorted(region_to_idx.keys())}"
        )

    if verbose and skip_reasons:
        print(f"[HemoTCN] {len(valid_cols)}/{len(regions)} columns will be "
              f"processed; {len(skip_reasons)} skipped.")

    return valid_cols, skip_reasons


# ---------------------------------------------------------------------------
# Option B: amplitude normalization for blue-only adaptation
# ---------------------------------------------------------------------------

def normalize_to_training(
    blue:         np.ndarray,
    train_p5:     float = _TRAIN_BLUE_P5,
    train_p95:    float = _TRAIN_BLUE_P95,
    per_column:   bool  = True,
) -> Tuple[np.ndarray, dict]:
    """
    Rescale blue dF/F to match the amplitude envelope of the training
    distribution (Option B blue-only adaptation).

    A linear mapping is computed per column (or globally) that maps
    the column's [p5, p95] range to the training set's [p5, p95] range.

    Parameters
    ----------
    blue : float32 [T, n_roi]
    train_p5, train_p95 : floats
        Training set percentile targets (defaults are precomputed
        from the HemoTCN-Base training dataset).
    per_column : bool
        If True (default), compute scale/shift per region column.
        If False, use the global percentile of the whole array.

    Returns
    -------
    blue_norm   : float32 [T, n_roi]  rescaled
    norm_params : dict  {col_idx: {'scale': float, 'shift': float}}
                  Can be applied to new data with apply_normalization().
    """
    blue = np.asarray(blue, dtype=np.float64)
    if blue.ndim == 1:
        blue = blue[:, None]

    T, n = blue.shape
    norm_params = {}
    out = np.empty_like(blue)

    train_range = train_p95 - train_p5
    if train_range < 1e-10:
        raise ValueError("Training percentile range is near zero -- check constants.")

    for i in range(n):
        if per_column:
            col = blue[:, i]
        else:
            col = blue.ravel()

        p5  = float(np.percentile(col, 5))
        p95 = float(np.percentile(col, 95))
        col_range = p95 - p5

        if col_range < 1e-10:
            # Constant column -- skip normalization
            scale = 1.0
            shift = train_p5 - p5
        else:
            scale = train_range / col_range
            shift = train_p5 - scale * p5

        out[:, i]      = scale * blue[:, i] + shift
        norm_params[i] = {"scale": scale, "shift": shift}

    return out.astype(np.float32), norm_params


def apply_normalization(
    blue:        np.ndarray,
    norm_params: dict,
) -> np.ndarray:
    """Apply pre-computed normalization parameters to new data."""
    blue = np.asarray(blue, dtype=np.float64)
    if blue.ndim == 1:
        blue = blue[:, None]
    out = blue.copy()
    for i, params in norm_params.items():
        out[:, i] = params["scale"] * blue[:, i] + params["shift"]
    return out.astype(np.float32)
