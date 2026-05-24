# -*- coding: utf-8 -*-
"""
hemotcn/metrics.py
===================
Validation metrics matching the manuscript analyses.

Functions
---------
band_power          -- integrate PSD over a frequency band
fast_slow_index     -- (theta + alpha) / delta
compute_psd         -- Welch PSD for a [T, n_roi] array
compute_fc          -- Pearson r functional connectivity matrix (Fisher-z)
correction_r2       -- R² of (pred - blue) vs (true - blue)
session_metrics     -- all metrics for one session in one call
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    _trapezoid = np.trapezoid   # NumPy >= 2.0
except AttributeError:
    _trapezoid = np.trapz       # NumPy < 2.0


# ---------------------------------------------------------------------------
# Band definitions (from manuscript Methods)
# ---------------------------------------------------------------------------
BANDS = {
    "delta": (0.01, 4.0),
    "theta": (4.0,  8.0),
    "alpha": (8.0,  9.99),
}
FREQ_MIN = 0.01
FREQ_MAX = 9.99


# ---------------------------------------------------------------------------
# PSD
# ---------------------------------------------------------------------------

def compute_psd(
    X:       np.ndarray,
    fs:      float,
    nperseg: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Welch PSD for a [T, n_roi] array.

    Returns
    -------
    freqs        : [n_f]         frequency bins (filtered to [FREQ_MIN, FREQ_MAX])
    psd_mean     : [n_f]         mean PSD across all ROIs
    psd_per_roi  : [n_f, n_roi]  per-ROI PSD
    """
    from scipy.signal import welch

    if X.ndim == 1:
        X = X[:, None]

    nperseg_use = min(nperseg, X.shape[0])
    f, p = welch(X, fs=fs, nperseg=nperseg_use, axis=0, scaling="density")

    mask = (f >= FREQ_MIN) & (f <= FREQ_MAX)
    f = f[mask]
    p = p[mask]                            # [n_f, n_roi]

    return f, np.nanmean(p, axis=1), p


def band_power(
    freqs: np.ndarray,
    psd:   np.ndarray,
    lo:    float,
    hi:    float,
) -> float:
    """
    Integrate PSD over [lo, hi] Hz using the trapezoidal rule.

    psd can be 1D (one signal) or 2D [n_f, n_roi] -- returns scalar mean.
    """
    m = (freqs >= lo) & (freqs <= hi)
    if m.sum() < 2:
        return float("nan")
    if psd.ndim == 1:
        return float(_trapezoid(psd[m], freqs[m]))
    return float(np.nanmean([_trapezoid(psd[m, i], freqs[m])
                              for i in range(psd.shape[1])]))


def fast_slow_index(freqs: np.ndarray, psd: np.ndarray) -> float:
    """
    Fast-slow index = (P_theta + P_alpha) / P_delta.

    Higher FSI = more high-frequency (neural) power relative to
    slow hemodynamic contamination.
    """
    p_delta = band_power(freqs, psd, *BANDS["delta"])
    p_theta = band_power(freqs, psd, *BANDS["theta"])
    p_alpha = band_power(freqs, psd, *BANDS["alpha"])
    if not np.isfinite(p_delta) or p_delta <= 0:
        return float("nan")
    return float((p_theta + p_alpha) / p_delta)


# ---------------------------------------------------------------------------
# Functional connectivity
# ---------------------------------------------------------------------------

def compute_fc(
    X:        np.ndarray,
    fisher_z: bool = True,
) -> np.ndarray:
    """
    Compute a [n_roi, n_roi] functional connectivity matrix.

    X: [T, n_roi].  Columns that are all-NaN or constant are excluded
    (their rows/cols in the output are NaN).

    Parameters
    ----------
    fisher_z : bool
        If True (default), apply Fisher z-transform: FC = arctanh(r).
        Diagonal is set to 0 (not NaN) after transform.
    """
    if X.ndim == 1:
        X = X[:, None]

    # Exclude degenerate columns
    valid = np.array([
        not (np.all(np.isnan(X[:, i])) or np.nanstd(X[:, i]) < 1e-10)
        for i in range(X.shape[1])
    ])
    n = X.shape[1]
    fc = np.full((n, n), np.nan)

    if valid.sum() < 2:
        return fc

    Xv = X[:, valid]
    fc_valid = np.corrcoef(Xv, rowvar=False)

    if fisher_z:
        np.fill_diagonal(fc_valid, np.nan)
        fc_valid = np.arctanh(np.clip(fc_valid, -0.999999, 0.999999))
        np.fill_diagonal(fc_valid, 0.0)

    idx = np.where(valid)[0]
    for i, ii in enumerate(idx):
        for j, jj in enumerate(idx):
            fc[ii, jj] = fc_valid[i, j]

    return fc.astype(np.float32)


def fc_similarity(fc_a: np.ndarray, fc_b: np.ndarray) -> float:
    """
    Pearson correlation between the upper triangles of two FC matrices.
    Higher = more similar functional connectivity structure.
    """
    iu   = np.triu_indices_from(fc_a, k=1)
    a, b = fc_a[iu], fc_b[iu]
    ok   = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean()
    den  = np.sqrt(np.sum(a**2) * np.sum(b**2))
    return float(np.sum(a * b) / den) if den > 1e-10 else float("nan")


# ---------------------------------------------------------------------------
# Correction quality
# ---------------------------------------------------------------------------

def correction_r2(
    blue:      np.ndarray,
    pred:      np.ndarray,
    corrected: np.ndarray,
) -> np.ndarray:
    """
    Per-ROI R² of (pred - blue) vs (true corrected - blue).

    R² > 0: model correction tracks the true correction better than zero.
    R² < 0: model is worse than predicting no correction (output = blue).

    Inputs: [T, n_roi]  Returns: [n_roi]
    """
    delta_pred = pred - blue
    delta_true = corrected - blue

    r2 = np.full(blue.shape[1], np.nan)
    for i in range(blue.shape[1]):
        dt = delta_true[:, i]
        dp = delta_pred[:, i]
        ok = np.isfinite(dt) & np.isfinite(dp)
        if ok.sum() < 10:
            continue
        ss_res = np.sum((dt[ok] - dp[ok])**2)
        ss_tot = np.sum((dt[ok] - dt[ok].mean())**2)
        r2[i] = 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else float("nan")
    return r2


# ---------------------------------------------------------------------------
# All-in-one session metrics
# ---------------------------------------------------------------------------

def session_metrics(
    blue:      np.ndarray,
    pred:      np.ndarray,
    corrected: Optional[np.ndarray] = None,
    fs:        float = 20.0,
    nperseg:   int   = 1024,
    bilateral_only: bool = True,
    sides:     Optional[List[str]] = None,
) -> Dict:
    """
    Compute all validation metrics for one session.

    Parameters
    ----------
    blue, pred : float32 [T, n_roi]
    corrected  : float32 [T, n_roi], optional
        If None, skip ground-truth comparisons.
    bilateral_only : bool
        If True (default) and sides is provided, restrict PSD/FC
        analysis to bilateral columns (matches manuscript convention).

    Returns
    -------
    dict with keys:
      psd_blue, psd_pred, psd_corrected  : [n_f]  mean PSD
      freqs                               : [n_f]
      fsi_blue, fsi_pred, fsi_corrected  : float
      band_power_blue/pred/corrected      : dict {band: float}
      fc_blue, fc_pred, fc_corrected      : [n_roi, n_roi]
      fc_sim_pred_vs_true                 : float   (NaN if no corrected)
      fc_sim_blue_vs_true                 : float   (NaN if no corrected)
      correction_r2                       : [n_roi] (NaN if no corrected)
      mean_corr_r2                        : float
    """
    # Optionally restrict to bilateral columns
    if bilateral_only and sides is not None:
        cols = [i for i, s in enumerate(sides) if s == "bilateral"]
        if cols:
            blue      = blue[:, cols]
            pred      = pred[:, cols]
            if corrected is not None:
                corrected = corrected[:, cols]

    freqs, psd_blue, _ = compute_psd(blue, fs, nperseg)
    freqs, psd_pred, _ = compute_psd(pred, fs, nperseg)

    def _bands(psd):
        return {b: band_power(freqs, psd, lo, hi)
                for b, (lo, hi) in BANDS.items()}

    out = {
        "freqs":     freqs,
        "psd_blue":  psd_blue,
        "psd_pred":  psd_pred,
        "fsi_blue":  fast_slow_index(freqs, psd_blue),
        "fsi_pred":  fast_slow_index(freqs, psd_pred),
        "band_power_blue": _bands(psd_blue),
        "band_power_pred": _bands(psd_pred),
        "fc_blue":   compute_fc(blue),
        "fc_pred":   compute_fc(pred),
    }

    if corrected is not None:
        freqs, psd_corr, _ = compute_psd(corrected, fs, nperseg)
        fc_true  = compute_fc(corrected)
        r2       = correction_r2(blue, pred, corrected)
        out.update({
            "psd_corrected":       psd_corr,
            "fsi_corrected":       fast_slow_index(freqs, psd_corr),
            "band_power_corrected": _bands(psd_corr),
            "fc_corrected":        fc_true,
            "fc_sim_pred_vs_true": fc_similarity(compute_fc(pred), fc_true),
            "fc_sim_blue_vs_true": fc_similarity(compute_fc(blue), fc_true),
            "correction_r2":       r2,
            "mean_corr_r2":        float(np.nanmean(r2)),
        })
    else:
        out.update({
            "psd_corrected":       None,
            "fsi_corrected":       float("nan"),
            "band_power_corrected": {b: float("nan") for b in BANDS},
            "fc_corrected":        None,
            "fc_sim_pred_vs_true": float("nan"),
            "fc_sim_blue_vs_true": float("nan"),
            "correction_r2":       np.full(blue.shape[1], float("nan")),
            "mean_corr_r2":        float("nan"),
        })

    return out
