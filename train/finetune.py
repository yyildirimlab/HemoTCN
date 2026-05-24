# -*- coding: utf-8 -*-
"""
train/finetune.py
==================
Fine-tune a pretrained HemoTCN model on your own dual-wavelength data.

Use this when:
  - You have a small number of sessions with blue + corrected traces.
  - You want the model to adapt to your rig, indicator, or regions
    while keeping the learned representations from the pretrained weights.

Your data is ADDED ON TOP of the pretrained training distribution --
the fine-tune loss trains on your sessions only, but the model starts
from pretrained weights (not random init).  This is far more efficient
than training from scratch and usually reaches better performance with
fewer sessions.

For purely blue-only adaptation (no corrected ground truth), see:
    hemotcn/adapt/spectral.py  (Option A)
    hemotcn/preprocess.py      (Option B, normalize_to_training)

Usage
-----
    python train/finetune.py \\
        --dataset_dir  /path/to/your/window_datasets \\
        --pretrained   /path/to/hemotcn/weights/HemoTCN-Base.pt \\
        --out_dir      /path/to/runs/my_finetune_v1 \\
        --n_epochs     15 \\
        --lr           2e-4

    # Or use a model name from the registry:
    python train/finetune.py \\
        --dataset_dir  /path/to/your/window_datasets \\
        --model_name   HemoTCN-Base \\
        --out_dir      /path/to/runs/my_finetune_v1

Notes
-----
- Your encoding_maps.json must include all regions/indicators/labs
  you want to use.  If your lab name is new (not in the pretrained
  model), a new lab embedding row is added and initialized to the
  average of the pretrained lab embeddings.
- Architecture parameters (embed_dim, hidden_channels, etc.) are
  read from the pretrained checkpoint and CANNOT be changed.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from hemotcn.model import CrossLabTCN, build_cross_lab_tcn
# Import train.py by file path to avoid 'train' package name collision on Windows
import importlib.util as _ilu
_train_spec = _ilu.spec_from_file_location(
    "hemotcn_train", Path(__file__).resolve().parent / "train.py"
)
_train_mod = _ilu.module_from_spec(_train_spec)
_train_spec.loader.exec_module(_train_mod)
WindowDataset        = _train_mod.WindowDataset
residual_huber_loss  = _train_mod.residual_huber_loss
run_epoch            = _train_mod.run_epoch
_batch_corr          = _train_mod._batch_corr


# ---------------------------------------------------------------------------
# Embedding expansion
# ---------------------------------------------------------------------------

def expand_embeddings(
    model:     CrossLabTCN,
    old_enc:   dict,
    new_enc:   dict,
) -> CrossLabTCN:
    """
    Expand embedding tables to accommodate new vocabulary entries
    (new regions, labs, indicators) that appear in the user's data
    but not in the pretrained model.

    New rows are initialized to the mean of existing rows so the model
    starts with a reasonable guess rather than random noise.
    """
    def _expand_emb(emb: nn.Embedding, old_size: int, new_size: int) -> nn.Embedding:
        if new_size <= old_size:
            return emb
        extra = new_size - old_size
        with torch.no_grad():
            mean_vec = emb.weight.mean(dim=0, keepdim=True)  # [1, embed_dim]
            new_rows = mean_vec.expand(extra, -1).clone()
            new_weight = torch.cat([emb.weight, new_rows], dim=0)
        new_emb = nn.Embedding(new_size, emb.embedding_dim)
        new_emb.weight = nn.Parameter(new_weight)
        return new_emb

    old_n_regions    = len(old_enc.get("region_to_idx", {}))
    old_n_sides      = len(old_enc.get("side_to_idx", {}))
    old_n_indicators = len(old_enc.get("indicator_to_idx", {}))
    old_n_labs       = len(old_enc.get("lab_to_idx", {}))

    new_n_regions    = len(new_enc["region_to_idx"])
    new_n_sides      = len(new_enc["side_to_idx"])
    new_n_indicators = len(new_enc["indicator_to_idx"])
    new_n_labs       = len(new_enc["lab_to_idx"])

    model.region_emb = _expand_emb(model.region_emb, old_n_regions, new_n_regions)
    model.side_emb   = _expand_emb(model.side_emb,   old_n_sides,   new_n_sides)
    if hasattr(model, "indicator_emb"):
        model.indicator_emb = _expand_emb(
            model.indicator_emb, old_n_indicators, new_n_indicators
        )
    if hasattr(model, "lab_emb"):
        model.lab_emb = _expand_emb(model.lab_emb, old_n_labs, new_n_labs)

    # Update meta_dim / input_proj only if embedding count changed
    # (this would require architectural changes -- warn and skip if so)
    old_n_axes = (2 + int(hasattr(model, "indicator_emb"))
                    + int(hasattr(model, "lab_emb")))
    # Number of axes doesn't change, only vocab sizes within each axis.
    # input_proj dimension = 1 + embed_dim * n_axes -- unchanged.

    return model


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir",  required=True,
                        help="Window dataset built from YOUR data by build_dataset.py.")
    parser.add_argument("--out_dir",      required=True)
    parser.add_argument("--pretrained",   default=None,
                        help="Path to a .pt checkpoint to start from.")
    parser.add_argument("--model_name",   default="HemoTCN-Base",
                        help="Registry model name (used if --pretrained not set).")
    parser.add_argument("--n_epochs",     type=int,   default=15)
    parser.add_argument("--lr",           type=float, default=2e-4,
                        help="Use a lower lr than from-scratch (default 2e-4).")
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--batch_size",   type=int,   default=256)
    parser.add_argument("--num_workers",  type=int,   default=0)
    parser.add_argument("--huber_delta",  type=float, default=1.0)
    parser.add_argument("--w_full",       type=float, default=0.1)
    parser.add_argument("--w_residual",   type=float, default=1.0)
    parser.add_argument("--seed",         type=int,   default=42)
    parser.add_argument(
        "--freeze_tcn", action="store_true",
        help="Freeze TCN blocks; only fine-tune embeddings and heads. "
             "Use when you have very few sessions (< 5).",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(args.dataset_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[finetune] Device: {device}")

    # --- Load user encoding maps ---
    # Accept both naming conventions: encoding_maps.json (HemoTCN)
    # and combined_encoding_maps.json (legacy HemoLearn pipeline)
    _enc_candidates = [
        dataset_dir / "encoding_maps.json",
        dataset_dir / "combined_encoding_maps.json",
        dataset_dir / "combined_encoding_maps",       # no extension
    ]
    _enc_path = next((p for p in _enc_candidates if p.exists()), None)
    if _enc_path is None:
        raise FileNotFoundError(
            f"Could not find encoding maps in {dataset_dir}.\n"
            f"Expected one of: encoding_maps.json, combined_encoding_maps.json"
        )
    with open(_enc_path) as f:
        new_enc = json.load(f)
    print(f"[finetune] Loaded encoding maps from: {_enc_path.name}")

    # --- Load pretrained model ---
    if args.pretrained:
        ckpt_path = Path(args.pretrained)
        ckpt      = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg       = ckpt.get("config", {})
        model_cfg = cfg.get("model", {})
        # Try to load old encoding from checkpoint config
        old_enc = cfg.get("encoding", {})
    else:
        from hemotcn.registry import load_model, _load_registry
        _, old_enc_maps, registry_cfg = load_model(
            args.model_name, device="cpu", verbose=False
        )
        # Reconstruct old_enc from registry
        reg    = _load_registry()
        enc_cfg = reg["models"][args.model_name]["encoding"]
        old_enc = {
            "region_to_idx":    {r: i for i, r in enumerate(enc_cfg["regions"])},
            "side_to_idx":      {s: i for i, s in enumerate(enc_cfg["sides"])},
            "indicator_to_idx": {ind: i for i, ind in enumerate(enc_cfg["indicators"])},
            "lab_to_idx":       {l: i for i, l in enumerate(enc_cfg["labs"])},
        }
        model_cfg = reg["models"][args.model_name]["architecture"]
        ckpt_path = (Path(_REPO_ROOT) / "weights" /
                     reg["models"][args.model_name]["weights_file"])
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Build model with OLD vocab sizes (matching the checkpoint)
    model = build_cross_lab_tcn(
        model_cfg,
        n_regions=len(old_enc.get("region_to_idx", {}) or
                      {r: i for i, r in enumerate(model_cfg.get("regions", []))}),
        n_sides=len(old_enc.get("side_to_idx", {})),
        n_indicators=len(old_enc.get("indicator_to_idx", {})),
        n_labs=len(old_enc.get("lab_to_idx", {})),
    )

    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    print(f"[finetune] Loaded pretrained weights from {ckpt_path}")

    # Expand embeddings for any new vocab entries in user's data
    model = expand_embeddings(model, old_enc, new_enc)
    model = model.to(device)

    # Optionally freeze TCN blocks
    if args.freeze_tcn:
        for name, param in model.named_parameters():
            if "tcn" in name or "input_proj" in name or "corrected_head" in name:
                param.requires_grad = False
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[finetune] TCN frozen.  Trainable params: {n_trainable:,} "
              f"(embeddings only).")
    else:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[finetune] Full model fine-tune.  Params: {n_params:,}")

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay,
    )

    dataset_npz = dataset_dir / "combined_windows_dataset.npz"
    train_loader = torch.utils.data.DataLoader(
        WindowDataset(dataset_npz, "train"),
        batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device=="cuda"),
    )
    val_loader = torch.utils.data.DataLoader(
        WindowDataset(dataset_npz, "val"),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )
    test_loader = torch.utils.data.DataLoader(
        WindowDataset(dataset_npz, "test"),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers,
    )

    history    = []
    best_val   = float("inf")
    best_epoch = 0

    print(f"\n[finetune] Fine-tuning for {args.n_epochs} epochs...\n")

    for epoch in range(1, args.n_epochs + 1):
        t0 = time.time()
        tr_loss, tr_mae, tr_corr = run_epoch(
            train_loader, model, optimizer, device,
            args.huber_delta, args.w_full, args.w_residual, training=True,
        )
        vl_loss, vl_mae, vl_corr = run_epoch(
            val_loader, model, optimizer, device,
            args.huber_delta, args.w_full, args.w_residual, training=False,
        )
        dt = time.time() - t0
        history.append({
            "epoch": epoch,
            "train_loss": tr_loss, "train_mae": tr_mae, "train_corr": tr_corr,
            "val_loss": vl_loss,   "val_mae": vl_mae,   "val_corr": vl_corr,
            "epoch_seconds": dt,
        })

        marker = ""
        if vl_loss < best_val:
            best_val   = vl_loss
            best_epoch = epoch
            torch.save(
                {"model_state_dict": model.state_dict(),
                 "epoch": epoch, "best_val_loss": best_val,
                 "encoding": new_enc},
                out_dir / "best_model.pt",
            )
            marker = "  ← best"

        print(f"  Epoch {epoch:02d}/{args.n_epochs}  "
              f"train {tr_loss:.2e} / val {vl_loss:.2e}  "
              f"corr {vl_corr:.4f}  {dt:.1f}s{marker}")

    torch.save(
        {"model_state_dict": model.state_dict(),
         "epoch": args.n_epochs, "encoding": new_enc},
        out_dir / "final_model.pt",
    )

    te_loss, te_mae, te_corr = run_epoch(
        test_loader, model, optimizer, device,
        args.huber_delta, args.w_full, args.w_residual, training=False,
    )

    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)
    with open(out_dir / "run_summary.json", "w") as f:
        json.dump({
            "pretrained_from": str(ckpt_path),
            "best_epoch":      best_epoch,
            "best_val_loss":   best_val,
            "test_loss":       te_loss,
            "test_mae":        te_mae,
            "test_corr":       te_corr,
        }, f, indent=2)

    print(f"\n[finetune] Done.  Best epoch {best_epoch}  "
          f"val {best_val:.3e}  test_corr {te_corr:.4f}")
    print(f"[finetune] Saved to {out_dir}")


if __name__ == "__main__":
    main()
