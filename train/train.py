# -*- coding: utf-8 -*-
"""
train/train.py
===============
Train a HemoTCN model from scratch on your own dual-wavelength data.

Requires a windowed dataset built by train/build_dataset.py.

Usage
-----
    python train/train.py \\
        --dataset_dir /path/to/window_datasets \\
        --out_dir     /path/to/runs/my_run_v1 \\
        --n_epochs    40 \\
        --lr          1e-3 \\
        --batch_size  256

Outputs (under out_dir/)
------------------------
    best_model.pt           best checkpoint by val loss
    final_model.pt          end-of-training checkpoint
    training_history.csv    per-epoch metrics
    run_summary.json        final summary with test metrics
    config.yaml             full config snapshot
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

from hemotcn.model import build_cross_lab_tcn


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class WindowDataset(torch.utils.data.Dataset):
    """
    Supports two .npz formats:

    Format A — HemoTCN native (pre-split arrays):
        Keys: train_blue, val_blue, test_blue, train_corrected, ...

    Format B — HemoLearn legacy (flat arrays + split column in manifest CSV):
        Keys: X_blue, Y_corrected, region_idx, side_idx, indicator_idx, lab_idx
        Split membership stored in combined_windows_manifest.csv (split column)
        OR in a sample_split array inside the .npz itself.
    """
    def __init__(self, npz_path: Path, split: str):
        data     = np.load(npz_path, allow_pickle=True)
        keys     = set(data.files)

        # ── Format A: HemoTCN native ──────────────────────────────────────────
        if f"{split}_blue" in keys:
            self.blue      = torch.from_numpy(data[f"{split}_blue"]).float()
            self.corrected = torch.from_numpy(data[f"{split}_corrected"]).float()
            self.region    = torch.from_numpy(data[f"{split}_region"]).long()
            self.side      = torch.from_numpy(data[f"{split}_side"]).long()
            self.indicator = torch.from_numpy(data[f"{split}_indicator"]).long()
            self.lab       = torch.from_numpy(data[f"{split}_lab"]).long()

        # ── Format B: HemoLearn legacy ────────────────────────────────────────
        elif "X_blue" in keys:
            # Determine which rows belong to this split.
            # Try sample_split array first, then look for manifest CSV.
            if "sample_split" in keys:
                split_labels = np.array([s.decode() if isinstance(s, bytes) else s
                                         for s in data["sample_split"]])
                mask = split_labels == split
            else:
                # Fall back to manifest CSV in the same directory
                manifest_path = Path(npz_path).parent / "combined_windows_manifest.csv"
                if not manifest_path.exists():
                    raise FileNotFoundError(
                        f"HemoLearn format detected but no split info found.\n"
                        f"Expected 'sample_split' array in NPZ or "
                        f"'combined_windows_manifest.csv' alongside it."
                    )
                import pandas as pd
                manifest = pd.read_csv(manifest_path)
                mask = manifest["split"].values == split

            idx = np.where(mask)[0]
            if len(idx) == 0:
                raise ValueError(
                    f"No samples found for split='{split}' in HemoLearn dataset. "
                    f"Check that your manifest contains train/val/test entries."
                )

            # Map HemoLearn key names → HemoTCN expected arrays
            self.blue      = torch.from_numpy(data["X_blue"][idx]).float()
            self.corrected = torch.from_numpy(data["Y_corrected"][idx]).float()
            self.region    = torch.from_numpy(data["region_idx"][idx]).long()
            self.side      = torch.from_numpy(data["side_idx"][idx]).long()
            self.indicator = torch.from_numpy(data["indicator_idx"][idx]).long()
            self.lab       = torch.from_numpy(data["lab_idx"][idx]).long()

            print(f"[WindowDataset] HemoLearn format — split='{split}': {len(idx):,} samples")

        else:
            raise KeyError(
                f"Unrecognised dataset format. Keys found: {sorted(keys)}\n"
                f"Expected HemoTCN keys (e.g. 'train_blue') or "
                f"HemoLearn keys (e.g. 'X_blue')."
            )

    def __len__(self):
        return len(self.blue)

    def __getitem__(self, idx):
        return (self.blue[idx], self.corrected[idx],
                self.region[idx], self.side[idx],
                self.indicator[idx], self.lab[idx])


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

def residual_huber_loss(pred, target, blue, delta=1.0, w_full=0.1, w_residual=1.0):
    """
    Combined loss: Huber on full signal + Huber on correction residual.
    Forcing the model to predict (corrected - blue) well avoids the
    identity-learning trap.
    """
    loss_full = nn.functional.huber_loss(pred, target, delta=delta)
    loss_res  = nn.functional.huber_loss(pred - blue, target - blue, delta=delta)
    return w_full * loss_full + w_residual * loss_res


# ---------------------------------------------------------------------------
# Train / eval steps
# ---------------------------------------------------------------------------

def run_epoch(loader, model, optimizer, device, delta, w_full, w_res, training):
    model.train(training)
    total_loss = total_mae = total_corr = n = 0

    with torch.set_grad_enabled(training):
        for blue, corrected, region, side, indicator, lab in loader:
            blue      = blue.to(device)
            corrected = corrected.to(device)
            region    = region.to(device)
            side      = side.to(device)
            indicator = indicator.to(device)
            lab       = lab.to(device)

            pred = model(blue, region, side,
                         indicator_idx=indicator, lab_idx=lab)

            loss = residual_huber_loss(
                pred, corrected, blue, delta=delta,
                w_full=w_full, w_residual=w_res,
            )

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            B = blue.shape[0]
            with torch.no_grad():
                mae  = (pred - corrected).abs().mean().item()
                corr = _batch_corr(pred.detach(), corrected.detach())

            total_loss += loss.item() * B
            total_mae  += mae * B
            total_corr += corr * B
            n          += B

    return total_loss / n, total_mae / n, total_corr / n


def _batch_corr(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean Pearson r across samples in [B, T]."""
    p = pred   - pred.mean(dim=1, keepdim=True)
    t = target - target.mean(dim=1, keepdim=True)
    num = (p * t).sum(dim=1)
    den = (p.pow(2).sum(dim=1) * t.pow(2).sum(dim=1)).sqrt().clamp(min=1e-8)
    return (num / den).mean().item()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--out_dir",     required=True)
    parser.add_argument("--n_epochs",    type=int,   default=40)
    parser.add_argument("--lr",          type=float, default=1e-3)
    parser.add_argument("--weight_decay",type=float, default=1e-5)
    parser.add_argument("--batch_size",  type=int,   default=256)
    parser.add_argument("--num_workers", type=int,   default=0)
    parser.add_argument("--huber_delta", type=float, default=1.0)
    parser.add_argument("--w_full",      type=float, default=0.1)
    parser.add_argument("--w_residual",  type=float, default=1.0)
    parser.add_argument("--embed_dim",   type=int,   default=16)
    parser.add_argument("--hidden",      type=int,   default=64)
    parser.add_argument("--n_blocks",    type=int,   default=5)
    parser.add_argument("--kernel_size", type=int,   default=3)
    parser.add_argument("--dropout",     type=float, default=0.1)
    parser.add_argument("--seed",        type=int,   default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = Path(args.dataset_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[train] Device: {device}")
    if device == "cuda":
        print(f"[train] GPU: {torch.cuda.get_device_name(0)}")

    # Load encoding maps — accept HemoTCN and legacy HemoLearn naming
    _enc_candidates = [
        dataset_dir / "encoding_maps.json",
        dataset_dir / "combined_encoding_maps.json",
        dataset_dir / "combined_encoding_maps",
    ]
    enc_path = next((p for p in _enc_candidates if p.exists()), None)
    if enc_path is None:
        raise FileNotFoundError(
            f"Could not find encoding maps in {dataset_dir}.\n"
            f"Expected one of: encoding_maps.json, combined_encoding_maps.json"
        )
    with open(enc_path) as f:
        enc = json.load(f)
    print(f"[train] Loaded encoding maps from: {enc_path.name}")

    # Build model
    model_cfg = {
        "embed_dim":        args.embed_dim,
        "hidden_channels":  args.hidden,
        "num_tcn_blocks":   args.n_blocks,
        "kernel_size":      args.kernel_size,
        "dropout":          args.dropout,
        "use_indicator":    True,
        "use_lab":          True,
        "predict_residual": True,
    }
    model = build_cross_lab_tcn(
        model_cfg,
        n_regions=len(enc["region_to_idx"]),
        n_sides=len(enc["side_to_idx"]),
        n_indicators=len(enc["indicator_to_idx"]),
        n_labs=len(enc["lab_to_idx"]),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] Model: {n_params:,} parameters")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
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

    # Save config
    cfg_snapshot = vars(args)
    cfg_snapshot["model"] = model_cfg
    with open(out_dir / "config.yaml", "w") as f:
        yaml.dump(cfg_snapshot, f)

    # Training loop
    history = []
    best_val_loss = float("inf")
    best_epoch = 0

    print(f"\n[train] Starting training for {args.n_epochs} epochs...\n")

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
            "val_loss":   vl_loss, "val_mae":   vl_mae, "val_corr":   vl_corr,
            "epoch_seconds": dt,
        })

        marker = ""
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            best_epoch    = epoch
            torch.save(
                {"model_state_dict": model.state_dict(),
                 "epoch": epoch, "best_val_loss": best_val_loss,
                 "config": cfg_snapshot},
                out_dir / "best_model.pt",
            )
            marker = "  ← best"

        print(f"  Epoch {epoch:02d}/{args.n_epochs}  "
              f"train {tr_loss:.2e} / val {vl_loss:.2e}  "
              f"corr {vl_corr:.4f}  {dt:.1f}s{marker}")

    # Save final checkpoint
    torch.save(
        {"model_state_dict": model.state_dict(),
         "epoch": args.n_epochs, "config": cfg_snapshot},
        out_dir / "final_model.pt",
    )

    # Test metrics
    te_loss, te_mae, te_corr = run_epoch(
        test_loader, model, optimizer, device,
        args.huber_delta, args.w_full, args.w_residual, training=False,
    )

    # Save history + summary
    pd.DataFrame(history).to_csv(out_dir / "training_history.csv", index=False)

    summary = {
        "n_params":       n_params,
        "best_epoch":     best_epoch,
        "best_val_loss":  best_val_loss,
        "test_loss":      te_loss,
        "test_mae":       te_mae,
        "test_corr":      te_corr,
        "n_train":        len(train_loader.dataset),
        "n_val":          len(val_loader.dataset),
        "n_test":         len(test_loader.dataset),
    }
    with open(out_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[train] Done.  Best epoch: {best_epoch}  "
          f"val_loss: {best_val_loss:.3e}  "
          f"test_corr: {te_corr:.4f}")
    print(f"[train] Outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
