# -*- coding: utf-8 -*-
"""
hemotcn/registry.py
====================
Model registry: load pretrained HemoTCN weights by name, build the
correct architecture, and wire up the averaged lab embedding for
external (unseen) labs.

Usage
-----
    from hemotcn.registry import load_model, list_models

    # List available models
    list_models()

    # Load a model (auto-downloads weights if not present locally)
    model, enc, cfg = load_model("HemoTCN-Base", device="cuda")

    # For an external lab, the returned model already has avg_lab_emb set.
    # Pass it to inference.reconstruct_session() with lab_known=False.

Returns
-------
model   : CrossLabTCN in eval() mode on the requested device
enc     : dict  encoding maps  (region_to_idx, side_to_idx, etc.)
cfg     : dict  full registry entry for this model
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Tuple

import torch
import yaml

from .model import CrossLabTCN, build_cross_lab_tcn

# Paths
_PKG_ROOT      = Path(__file__).resolve().parent
_WEIGHTS_DIR   = _PKG_ROOT.parent / "weights"
_REGISTRY_YAML = _WEIGHTS_DIR / "registry.yaml"


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def list_models() -> None:
    """Print a human-readable summary of all available models."""
    reg = _load_registry()
    print(f"{'Model':<22}  {'test_corr':>9}  {'test_mae':>9}  Description")
    print("-" * 90)
    for name, entry in reg["models"].items():
        tr = entry.get("training", {})
        corr = tr.get("test_corr", float("nan"))
        mae  = tr.get("test_mae",  float("nan"))
        desc = entry.get("description", "").strip().split("\n")[0][:55]
        print(f"{name:<22}  {corr:>9.4f}  {mae:>9.5f}  {desc}")


def load_model(
    model_name:     str  = "HemoTCN-Base",
    weights_path:   str | Path | None = None,
    device:         str = "cpu",
    verbose:        bool = True,
) -> Tuple[CrossLabTCN, dict, dict]:
    """
    Load a pretrained HemoTCN model.

    Parameters
    ----------
    model_name : str
        Name as listed in registry.yaml (e.g. "HemoTCN-Base").
    weights_path : str or Path, optional
        Override path to a .pt file.  If None, uses the path from the
        registry (looks in the weights/ directory next to this package).
    device : str
        PyTorch device string, e.g. "cpu", "cuda", "cuda:1".
    verbose : bool
        Print a short summary on load.

    Returns
    -------
    model : CrossLabTCN  (eval mode, on requested device)
    enc   : dict  with keys: region_to_idx, side_to_idx,
                  indicator_to_idx, lab_to_idx
    cfg   : dict  full registry entry
    """
    reg = _load_registry()
    if model_name not in reg["models"]:
        available = list(reg["models"].keys())
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {available}"
        )

    cfg = reg["models"][model_name]
    arch_cfg  = cfg["architecture"]
    enc_cfg   = cfg["encoding"]
    data_cfg  = cfg["data_config"]

    # Build encoding maps (name -> index, matching training order)
    enc = {
        "region_to_idx":    {r: i for i, r in enumerate(enc_cfg["regions"])},
        "side_to_idx":      {s: i for i, s in enumerate(enc_cfg["sides"])},
        "indicator_to_idx": {ind: i for i, ind in enumerate(enc_cfg["indicators"])},
        "lab_to_idx":       {l: i for i, l in enumerate(enc_cfg["labs"])},
        "config": {
            "target_fs_hz": data_cfg["target_fs_hz"],
            "window_size":  data_cfg["window_size"],
            "stride":       data_cfg["stride"],
        },
    }

    # Build model
    model = build_cross_lab_tcn(
        arch_cfg,
        n_regions=len(enc_cfg["regions"]),
        n_sides=len(enc_cfg["sides"]),
        n_indicators=len(enc_cfg["indicators"]),
        n_labs=len(enc_cfg["labs"]),
    )

    # Resolve weights path
    if weights_path is None:
        weights_path = _WEIGHTS_DIR / cfg["weights_file"]
    weights_path = Path(weights_path)

    if not weights_path.exists():
        url = cfg.get("download_url")
        if url:
            _download_weights(weights_path, url, verbose=verbose)
        else:
            raise FileNotFoundError(
                f"Weights not found at {weights_path}.\n"
                f"Download URL not set in registry.yaml for '{model_name}'.\n"
                f"Place the .pt file manually at: {weights_path}"
            )

    # Load checkpoint
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state_dict = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        state_dict = ckpt
    else:
        raise ValueError(
            f"Cannot parse checkpoint format.  "
            f"Keys found: {list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt)}"
        )

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    # Precompute averaged lab embedding for external labs
    # Stored as a plain tensor attribute (not a buffer, to avoid
    # showing up in state_dict).
    if arch_cfg.get("use_lab", True):
        with torch.no_grad():
            avg_emb = model.lab_emb.weight.mean(dim=0)  # [embed_dim]
        model.avg_lab_emb = avg_emb
    else:
        model.avg_lab_emb = None

    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[HemoTCN] Loaded '{model_name}' ({n_params:,} params) on {device}")
        print(f"          Regions: {len(enc_cfg['regions'])}  "
              f"Indicators: {enc_cfg['indicators']}  "
              f"Labs: {enc_cfg['labs']}")
        print(f"          Window: {data_cfg['window_size']} frames @ "
              f"{data_cfg['target_fs_hz']} Hz  "
              f"(stride {data_cfg['stride']})")

    return model, enc, cfg


def get_lab_embedding(
    model:    CrossLabTCN,
    enc:      dict,
    lab_name: str | None,
    device:   str = "cpu",
) -> Tuple[torch.Tensor | None, bool]:
    """
    Resolve a lab name to either a lookup index tensor or an override vector.

    Parameters
    ----------
    lab_name : str or None
        Lab identifier.  Pass None to force the averaged embedding.

    Returns
    -------
    lab_idx          : torch.Tensor([int]) or None
    lab_emb_override : torch.Tensor([embed_dim]) or None
    lab_known        : bool  (False = using averaged embedding)
    """
    lab_to_idx = enc.get("lab_to_idx", {})

    if lab_name is not None and lab_name in lab_to_idx:
        idx = torch.tensor([lab_to_idx[lab_name]], dtype=torch.long, device=device)
        return idx, None, True

    # Unknown or unspecified lab — use averaged embedding
    if model.avg_lab_emb is None:
        return None, None, False

    warnings.warn(
        f"Lab '{lab_name}' is not in the training set "
        f"({list(lab_to_idx.keys())}).  "
        f"Using averaged lab embedding.  Results may vary — "
        f"consider fine-tuning on your own data for best performance.",
        UserWarning,
        stacklevel=3,
    )
    override = model.avg_lab_emb.to(device)
    return None, override, False


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _load_registry() -> dict:
    if not _REGISTRY_YAML.exists():
        raise FileNotFoundError(
            f"Registry not found at {_REGISTRY_YAML}. "
            f"Is the package installed correctly?"
        )
    with open(_REGISTRY_YAML, "r") as f:
        return yaml.safe_load(f)


def _download_weights(dest: Path, url: str, verbose: bool = True) -> None:
    """Download weights file from url to dest, with a progress bar."""
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"[HemoTCN] Downloading weights from {url} ...")
    try:
        urllib.request.urlretrieve(url, dest)
        if verbose:
            size_mb = dest.stat().st_size / 1e6
            print(f"[HemoTCN] Saved {size_mb:.1f} MB to {dest}")
    except Exception as e:
        if dest.exists():
            dest.unlink()
        raise RuntimeError(f"Failed to download weights: {e}") from e
