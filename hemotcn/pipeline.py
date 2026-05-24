# -*- coding: utf-8 -*-
"""
hemotcn/pipeline.py
====================
Top-level API.  This is the primary entry point for most users.

    from hemotcn import correct

    pred = correct(
        data        = "path/to/session_folder",   # or a file, or a list of .mat
        indicator   = "GCaMP6s",
        model_name  = "HemoTCN-Base",
        device      = "cuda",
    )

correct() handles:
  - Auto-detecting file format
  - Loading and assembling multi-file sessions (.mat folders)
  - Resampling to the model's target rate
  - Running inference with overlap-averaged sliding windows
  - Returning a [T, n_roi] float32 array

For full control, use the individual modules:
  hemotcn.io          -- load data
  hemotcn.registry    -- load models
  hemotcn.inference   -- run inference
  hemotcn.preprocess  -- resample, dF/F, normalize
  hemotcn.adapt       -- blue-only adaptation
  hemotcn.metrics     -- FSI, band power, FC validation
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from .registry import load_model, list_models
from .io import load_session, scan_folder, load_mat_session, scan_mat_folder
from .inference import reconstruct_session, reconstruct_folder
from .preprocess import normalize_to_training


# ---------------------------------------------------------------------------
# Primary public API
# ---------------------------------------------------------------------------

def correct(
    data:         Union[str, Path, List[Union[str, Path]]],
    indicator:    str,
    model_name:   str   = "HemoTCN-Base",
    lab_name:     Optional[str] = None,
    fs_hz:        float = 20.0,
    device:       str   = "cpu",
    normalize:    bool  = False,
    batch_size:   int   = 512,
    weights_path: Optional[Union[str, Path]] = None,
    verbose:      bool  = True,
) -> Union[np.ndarray, List[np.ndarray]]:
    """
    Run hemodynamic correction on one session or a folder of sessions.

    Parameters
    ----------
    data : str, Path, or list of paths
        One of:
        - Path to a folder containing .mat files for one session
        - Path to a single file (.mat, .npz, .nwb, .csv, .tsv)
        - List of .mat file paths (one session, multiple ROIs)
        - Path to a folder; all supported files are processed as
          separate sessions if they don't share a common session
          structure (see notes below).
    indicator : str
        Calcium indicator for all columns in this session.
        One of: 'GCaMP6f', 'GCaMP6s', 'jGCaMP8m'
    model_name : str
        Name from the model registry.  Default: 'HemoTCN-Base'.
        Use hemotcn.list_models() to see options.
    lab_name : str or None
        Your lab's identifier.  If not in the training set, the
        averaged embedding is used automatically with a warning.
    fs_hz : float
        Sampling rate of your data in Hz.  Default 20.0.
        Only used for formats that don't embed this (e.g. raw CSV).
    device : str
        'cpu', 'cuda', or 'cuda:N'.
    normalize : bool
        Apply Option B amplitude normalization before inference.
        Recommended if your signal amplitude or variance differs
        substantially from the training set.
    batch_size : int
        Windows per forward pass.  Reduce if you run out of GPU memory.
    weights_path : str or Path, optional
        Use a custom .pt file instead of the registry default.
    verbose : bool

    Returns
    -------
    pred_corrected : np.ndarray [T, n_roi]
        If a single session was provided.
    list of np.ndarray
        If multiple sessions were found in a folder.

    Notes
    -----
    Folder behavior:
      - If the folder contains many .mat files, they are assumed to be
        one session (one file per region/side) and assembled together.
      - To process multiple sessions in one call, pass a list of session
        folder paths or a list of individual session files.
    """
    model, enc, cfg = load_model(
        model_name,
        weights_path=weights_path,
        device=device,
        verbose=verbose,
    )

    # --- Resolve input into session dict(s) ---
    if isinstance(data, (str, Path)):
        data = Path(data)
        if data.is_dir():
            mat_files = scan_mat_folder(data, recursive=True)
            if mat_files:
                # Assume all .mat in this folder = one multi-ROI session
                session = load_mat_session(mat_files, fs_hz=fs_hz)
                sessions = [session]
            else:
                # Try other formats
                found = scan_folder(data, recursive=False)
                all_files = [f for files in found.values() for f in files]
                if not all_files:
                    raise FileNotFoundError(
                        f"No supported data files found in {data}"
                    )
                sessions = [load_session(f, fs_hz=fs_hz) for f in all_files]
        else:
            sessions = [load_session(data, fs_hz=fs_hz)]

    elif isinstance(data, list):
        first = Path(data[0])
        if first.suffix.lower() == ".mat":
            # List of .mat files = one session
            sessions = [load_mat_session([Path(p) for p in data], fs_hz=fs_hz)]
        else:
            sessions = [load_session(Path(p), fs_hz=fs_hz) for p in data]
    else:
        raise TypeError(f"data must be a path, string, or list. Got {type(data)}")

    # --- Run inference ---
    results = []
    for i, sess in enumerate(sessions):
        if verbose and len(sessions) > 1:
            src = sess.get("source_file", f"session {i+1}")
            print(f"\n[HemoTCN] Session {i+1}/{len(sessions)}: {Path(src).name}")

        pred = reconstruct_session(
            sess, model, enc, indicator,
            lab_name=lab_name,
            batch_size=batch_size,
            device=device,
            normalize=normalize,
            verbose=verbose,
        )
        results.append(pred)

    return results[0] if len(results) == 1 else results
