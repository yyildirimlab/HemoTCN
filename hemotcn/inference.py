# -*- coding: utf-8 -*-
"""
hemotcn/inference.py
=====================
Core inference engine: run a CrossLabTCN model over a full-length
time series using overlap-averaged sliding windows.

The key function is reconstruct_session(), which takes a session dict
(output of any io loader) and returns a predicted corrected array
[T, n_roi].

Algorithm
---------
For each valid (region, side) column:
  1. Slice overlapping windows of length window_size with stride.
  2. Run all windows through the model in batches.
  3. Accumulate predictions into a sum array and a count array.
  4. Divide sum / count at each time point (overlap-average).
  5. Time points not covered by any window are left as NaN.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .model import CrossLabTCN
from .preprocess import (
    canonicalize_region,
    resample_to_target,
    validate_session,
    normalize_to_training,
)
from .registry import get_lab_embedding


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def reconstruct_session(
    session:     Dict,
    model:       CrossLabTCN,
    enc:         Dict,
    indicator:   str,
    lab_name:    Optional[str] = None,
    batch_size:  int   = 512,
    device:      str   = "cpu",
    normalize:   bool  = False,
    verbose:     bool  = True,
) -> np.ndarray:
    """
    Run hemodynamic correction over a full session.

    Parameters
    ----------
    session : dict
        Output of any hemotcn.io loader.  Must have keys:
        blue [T, n_roi], region_names, sides, fs_hz.
    model : CrossLabTCN
        Loaded and eval()-mode model (from registry.load_model).
    enc : dict
        Encoding maps (from registry.load_model).
    indicator : str
        Calcium indicator for ALL columns in this session.
        E.g. 'GCaMP6f', 'GCaMP6s', 'jGCaMP8m'.
    lab_name : str or None
        Lab identifier.  If None or not in the training set, the
        averaged lab embedding is used automatically.
    batch_size : int
        Number of windows per forward pass (default 512).
    device : str
        PyTorch device string.
    normalize : bool
        If True, apply Option B amplitude normalization before inference.
        Recommended for blue-only data from external labs.
    verbose : bool
        Print progress.

    Returns
    -------
    pred_corrected : float32 [T_resampled, n_roi]
        Predicted corrected dF/F.  NaN for columns that were skipped
        (unsupported region/side) or time points with no window coverage.
    """
    data_cfg    = enc["config"]
    target_fs   = data_cfg["target_fs_hz"]
    window_size = data_cfg["window_size"]
    stride      = data_cfg["stride"]

    # --- Resample to model's target rate ---
    src_fs = session.get("fs_hz", target_fs)
    blue   = session["blue"]                       # [T_native, n_roi]
    blue   = resample_to_target(blue, src_fs, target_fs)
    T, n_roi = blue.shape

    # --- Optional amplitude normalization (Option B) ---
    if normalize:
        blue, norm_params = normalize_to_training(blue)
        if verbose:
            print("[HemoTCN] Applied amplitude normalization (Option B).")

    # --- Validate columns ---
    valid_cols, skip_reasons = validate_session(session, enc, indicator, verbose=verbose)

    # --- Resolve lab embedding ---
    lab_idx, lab_emb_override, lab_known = get_lab_embedding(
        model, enc, lab_name, device=device
    )

    # --- Build output arrays ---
    pred_sum    = np.zeros((T, n_roi), dtype=np.float64)
    pred_counts = np.zeros((T, n_roi), dtype=np.float64)

    region_names = session["region_names"]
    sides        = session["sides"]
    region_to_idx = enc["region_to_idx"]
    side_to_idx   = enc["side_to_idx"]
    ind_to_idx    = enc["indicator_to_idx"]
    indicator_int = ind_to_idx[indicator]

    model.eval()
    with torch.no_grad():
        for col in valid_cols:
            r_canon = canonicalize_region(region_names[col])
            s       = sides[col]
            ri_int  = region_to_idx[r_canon]
            si_int  = side_to_idx[s]

            trace = blue[:, col]
            if T < window_size:
                warnings.warn(
                    f"Column {col} ({r_canon}, {s}): trace length {T} < "
                    f"window_size {window_size} -- skipped.",
                    UserWarning, stacklevel=2,
                )
                continue

            starts = list(range(0, T - window_size + 1, stride))
            windows = np.stack(
                [trace[st: st + window_size] for st in starts],
                axis=0,
            ).astype(np.float32)   # [n_starts, W]

            n_starts = len(starts)
            for b0 in range(0, n_starts, batch_size):
                b1  = min(b0 + batch_size, n_starts)
                B   = b1 - b0

                xb  = torch.from_numpy(windows[b0:b1]).to(device)
                ri  = torch.full((B,), ri_int,       dtype=torch.long, device=device)
                si  = torch.full((B,), si_int,       dtype=torch.long, device=device)
                ii  = torch.full((B,), indicator_int, dtype=torch.long, device=device)

                # Lab: either index lookup or averaged embedding override
                if lab_emb_override is not None:
                    li  = None
                    lov = lab_emb_override.to(device)
                elif lab_idx is not None:
                    li  = lab_idx.expand(B).to(device)
                    lov = None
                else:
                    li  = None
                    lov = None

                pred = model(xb, ri, si,
                             indicator_idx=ii,
                             lab_idx=li,
                             lab_emb_override=lov)
                pred_np = pred.cpu().numpy().astype(np.float64)

                for i, st in enumerate(starts[b0:b1]):
                    pred_sum[st: st + window_size, col]    += pred_np[i]
                    pred_counts[st: st + window_size, col] += 1.0

    # --- Average overlapping predictions ---
    pred_out = np.full((T, n_roi), np.nan, dtype=np.float32)
    covered  = pred_counts > 0
    pred_out[covered] = (pred_sum[covered] / pred_counts[covered]).astype(np.float32)

    if verbose:
        n_valid = int(covered.any(axis=0).sum())
        print(f"[HemoTCN] Processed {n_valid}/{n_roi} columns  "
              f"({T} frames @ {target_fs} Hz).")

    return pred_out


# ---------------------------------------------------------------------------
# Convenience: batch over multiple sessions
# ---------------------------------------------------------------------------

def reconstruct_folder(
    sessions:   List[Dict],
    model:      CrossLabTCN,
    enc:        Dict,
    indicator:  str,
    lab_name:   Optional[str] = None,
    batch_size: int  = 512,
    device:     str  = "cpu",
    normalize:  bool = False,
    verbose:    bool = True,
) -> List[np.ndarray]:
    """
    Run reconstruct_session over a list of session dicts.

    Returns
    -------
    list of pred_corrected arrays, one per session.
    """
    results = []
    for i, sess in enumerate(sessions):
        if verbose:
            src = sess.get("source_file", f"session {i}")
            print(f"\n[HemoTCN] Session {i+1}/{len(sessions)}: {src}")
        pred = reconstruct_session(
            sess, model, enc, indicator,
            lab_name=lab_name,
            batch_size=batch_size,
            device=device,
            normalize=normalize,
            verbose=verbose,
        )
        results.append(pred)
    return results
