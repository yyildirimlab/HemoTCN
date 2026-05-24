# -*- coding: utf-8 -*-
"""
hemotcn/adapt/spectral.py
==========================
Option A: PSD-based spectral fine-tuning for blue-only data.

When you have NO violet/corrected ground truth (blue-only sessions),
this module lets you fine-tune a pretrained HemoTCN model so that its
output PSDs match the expected post-correction spectral shape.

The supervision signal comes from a statistical prior: after correct
hemodynamic subtraction, neural dF/F signals should have a specific
spectral profile (flatter in delta, relatively higher theta/alpha ratio
compared to uncorrected blue).  We encode this prior from the training
set and use it as a soft target during fine-tuning.

Loss
----
  L = MSE( log10(PSD_pred_bands), log10(PSD_target_bands) )

where PSD_target_bands are the mean log band powers from the training
set's corrected signals (precomputed constants below).

Usage
-----
    from hemotcn.registry import load_model
    from hemotcn.adapt.spectral import spectral_finetune

    model, enc, cfg = load_model("HemoTCN-Base")

    finetuned_model = spectral_finetune(
        model, enc,
        blue_sessions=my_sessions,   # list of session dicts, blue only
        indicator="GCaMP6s",
        n_epochs=10,
        device="cuda",
    )
"""

from __future__ import annotations

import copy
import warnings
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from ..model import CrossLabTCN
from ..preprocess import (
    canonicalize_region,
    resample_to_target,
    validate_session,
    normalize_to_training,
)
from ..registry import get_lab_embedding

# -------------------------------------------------------------------
# Training set spectral priors (log10 band power, corrected signals)
# These are the TARGET values the fine-tuned model should match.
# Computed from HemoTCN-Base training set (combined_windows_dataset).
# -------------------------------------------------------------------
_PRIOR = {
    # Band: (lo_hz, hi_hz, target_log10_power)
    "delta": (0.01, 4.0,  -4.82),   # dB-ish; model should reduce this
    "theta": (4.0,  8.0,  -5.31),
    "alpha": (8.0,  9.9,  -5.58),
}

_FS_HZ   = 20.0
_NPERSEG = 256


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def spectral_finetune(
    model:          CrossLabTCN,
    enc:            Dict,
    blue_sessions:  List[Dict],
    indicator:      str,
    lab_name:       Optional[str] = None,
    n_epochs:       int   = 10,
    lr:             float = 2e-4,
    weight_decay:   float = 1e-5,
    batch_size:     int   = 256,
    psd_weight:     float = 1.0,
    full_weight:    float = 0.1,
    normalize:      bool  = True,
    device:         str   = "cpu",
    verbose:        bool  = True,
) -> CrossLabTCN:
    """
    Fine-tune a pretrained model on blue-only data using spectral loss.

    Parameters
    ----------
    model : CrossLabTCN
        Pretrained model (from registry.load_model).  A deep copy is made
        so the original is not modified.
    enc : dict
        Encoding maps from registry.load_model.
    blue_sessions : list of session dicts
        Sessions that have only blue channel data.  At least 2-3 sessions
        (each ~5 min at 20 Hz) are recommended for stable PSD estimates.
    indicator : str
        Calcium indicator (all sessions must use the same indicator).
    lab_name : str or None
        Lab name for embedding lookup.
    n_epochs : int
        Number of fine-tuning epochs (default 10; short is intentional).
    lr : float
        Learning rate (default 2e-4; lower than from-scratch training).
    psd_weight : float
        Weight on the spectral loss term (default 1.0).
    full_weight : float
        Weight on a self-consistency regularizer L2(pred, blue) that
        prevents the model from drifting into unphysical outputs (default 0.1).
    normalize : bool
        Apply Option B amplitude normalization before building windows.
    device : str
        PyTorch device.
    verbose : bool

    Returns
    -------
    finetuned_model : CrossLabTCN  (copy, in eval mode)
    """
    # Work on a deep copy -- never mutate the caller's model
    model = copy.deepcopy(model).to(device)
    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    data_cfg    = enc["config"]
    window_size = data_cfg["window_size"]
    stride      = data_cfg["stride"]

    # --- Build window dataset from all sessions ---
    if verbose:
        print(f"[SpectralFinetune] Building window dataset from "
              f"{len(blue_sessions)} sessions...")

    windows_list = []
    region_idxs  = []
    side_idxs    = []
    ind_int      = enc["indicator_to_idx"][indicator]

    for sess in blue_sessions:
        blue = sess["blue"]
        blue = resample_to_target(blue, sess.get("fs_hz", 20.0), 20.0)
        if normalize:
            blue, _ = normalize_to_training(blue)

        valid_cols, _ = validate_session(sess, enc, indicator, verbose=False)

        for col in valid_cols:
            r_canon = canonicalize_region(sess["region_names"][col])
            s       = sess["sides"][col]
            ri_int  = enc["region_to_idx"][r_canon]
            si_int  = enc["side_to_idx"][s]
            T       = blue.shape[0]

            starts = list(range(0, T - window_size + 1, stride))
            for st in starts:
                windows_list.append(blue[st: st + window_size, col])
                region_idxs.append(ri_int)
                side_idxs.append(si_int)

    if not windows_list:
        raise ValueError("No valid windows found in the provided sessions.")

    X      = torch.tensor(np.array(windows_list), dtype=torch.float32)
    R_idx  = torch.tensor(region_idxs, dtype=torch.long)
    S_idx  = torch.tensor(side_idxs,   dtype=torch.long)
    N      = len(X)

    if verbose:
        print(f"[SpectralFinetune] {N:,} windows  |  "
              f"{n_epochs} epochs  |  lr={lr}")

    lab_idx_t, lab_emb_ov, _ = get_lab_embedding(model, enc, lab_name, device=device)

    # --- Band frequency masks (computed once for window_size / fs) ---
    freqs = torch.fft.rfftfreq(window_size, d=1.0 / _FS_HZ)
    band_masks = {}
    for band, (lo, hi, _) in _PRIOR.items():
        band_masks[band] = (freqs >= lo) & (freqs <= hi)

    # Target log10 band powers (scalar per band)
    targets = {
        band: torch.tensor(target, dtype=torch.float32, device=device)
        for band, (_, _, target) in _PRIOR.items()
    }

    # --- Training loop ---
    for epoch in range(1, n_epochs + 1):
        perm   = torch.randperm(N)
        ep_psd = 0.0
        ep_reg = 0.0
        n_batches = 0

        for b0 in range(0, N, batch_size):
            idx = perm[b0: b0 + batch_size]
            xb  = X[idx].to(device)
            ri  = R_idx[idx].to(device)
            si  = S_idx[idx].to(device)
            ii  = torch.full((len(idx),), ind_int, dtype=torch.long, device=device)

            li  = lab_idx_t.expand(len(idx)).to(device) \
                  if lab_idx_t is not None else None
            lov = lab_emb_ov.to(device) if lab_emb_ov is not None else None

            pred = model(xb, ri, si, indicator_idx=ii,
                         lab_idx=li, lab_emb_override=lov)

            # --- PSD spectral loss ---
            psd_loss = _band_power_loss(pred, band_masks, targets, device)

            # --- Self-consistency regularizer: don't drift too far from blue ---
            reg_loss = nn.functional.mse_loss(pred, xb)

            loss = psd_weight * psd_loss + full_weight * reg_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            ep_psd += psd_loss.item()
            ep_reg += reg_loss.item()
            n_batches += 1

        if verbose:
            print(f"  Epoch {epoch:02d}/{n_epochs}  "
                  f"psd={ep_psd/n_batches:.4f}  "
                  f"reg={ep_reg/n_batches:.6f}")

    model.eval()
    if verbose:
        print("[SpectralFinetune] Done.")
    return model


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _band_power_loss(
    pred:       torch.Tensor,
    band_masks: dict,
    targets:    dict,
    device:     str,
) -> torch.Tensor:
    """
    MSE between mean log10 band power of pred and the training-set targets.
    pred: [B, T]
    """
    eps = 1e-10

    # Real FFT -> power spectrum
    fft    = torch.fft.rfft(pred, dim=-1)
    power  = (fft.real ** 2 + fft.imag ** 2) / pred.shape[-1]

    loss = torch.tensor(0.0, device=device)
    for band, mask in band_masks.items():
        band_power = power[:, mask].mean(dim=-1)          # [B]
        log_power  = torch.log10(band_power + eps).mean() # scalar
        loss       = loss + (log_power - targets[band]) ** 2

    return loss / len(band_masks)
