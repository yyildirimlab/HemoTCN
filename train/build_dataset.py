# -*- coding: utf-8 -*-
"""
train/build_dataset.py
=======================
Build a windowed training dataset from unified NPZ sessions.

This is the adapted version of HemoLearnV2's build_windows.py.
It works on the unified NPZ files produced by train/ingest.py
(or by HemoLearnV2's own pipeline).

What it does
------------
1. Scans out_dir for all unified NPZs matching *_dFoF.npz.
2. For each session: resamples to target_fs, slides overlapping
   windows, and stores windows as (blue, corrected) pairs.
3. Builds encoding maps (region/side/indicator/lab -> int index).
4. Splits animals into train/val/test (80/10/10 by animal ID).
5. Saves a single combined_windows_dataset.npz + manifest CSV
   + encoding JSON.

Usage
-----
    python train/build_dataset.py \\
        --sessions_dir /path/to/unified_sessions \\
        --out_dir      /path/to/window_datasets \\
        --target_fs    20.0 \\
        --window_size  256 \\
        --stride       128

    # Balance by indicator (recommended when data is skewed):
    python train/build_dataset.py ... --balance_by indicator
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from hemotcn.preprocess import canonicalize_region


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_str(obj, key, default=""):
    v = obj[key]
    if np.ndim(v) == 0:
        v = v.item()
    return default if v is None else str(v)


def _get_float(obj, key, default=20.0):
    try:
        v = obj[key]
        if np.ndim(v) == 0:
            v = v.item()
        return float(v)
    except Exception:
        return default


def resample_to_target(arr, src_fs, tgt_fs):
    if abs(src_fs - tgt_fs) < 1e-3:
        return arr.astype(np.float32, copy=False)
    ratio = Fraction(tgt_fs / src_fs).limit_denominator(1000)
    out = resample_poly(arr, up=ratio.numerator, down=ratio.denominator, axis=0)
    return out.astype(np.float32)


def slide_windows(trace: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    """Slide windows over a 1D trace.  Returns [n_windows, window_size]."""
    T = len(trace)
    starts = list(range(0, T - window_size + 1, stride))
    if not starts:
        return np.empty((0, window_size), dtype=np.float32)
    return np.stack([trace[s: s + window_size] for s in starts]).astype(np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions_dir", required=True)
    parser.add_argument("--out_dir",      required=True)
    parser.add_argument("--target_fs",    type=float, default=20.0)
    parser.add_argument("--window_size",  type=int,   default=256)
    parser.add_argument("--stride",       type=int,   default=128)
    parser.add_argument("--train_frac",   type=float, default=0.80)
    parser.add_argument("--val_frac",     type=float, default=0.10)
    parser.add_argument(
        "--balance_by",
        choices=["none", "indicator", "lab"],
        default="indicator",
        help="Oversample minority groups so each class contributes equally.",
    )
    parser.add_argument(
        "--min_corrected_var", type=float, default=1e-8,
        help="Skip columns whose corrected trace variance is below this threshold "
             "(nearly constant = uninformative).",
    )
    args = parser.parse_args()

    sessions_dir = Path(args.sessions_dir)
    out_dir      = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    npzs = (sorted(sessions_dir.glob("local_*_dFoF.npz")) +
            sorted(sessions_dir.glob("dandi_*_dFoF.npz")))
    print(f"[build_dataset] Found {len(npzs)} unified NPZs in {sessions_dir}")

    if not npzs:
        sys.exit("No unified NPZ files found.  Run train/ingest.py first.")

    # --- Pass 1: collect vocabulary ---
    regions_seen    = set()
    sides_seen      = set()
    indicators_seen = set()
    labs_seen       = set()

    for npz_path in npzs:
        with np.load(npz_path, allow_pickle=True) as d:
            indicator = _get_str(d, "indicator")
            lab       = _get_str(d, "lab")
            regions   = [str(x) for x in d["region_names"].tolist()]
            sides     = [str(x) for x in d["sides"].tolist()]

        indicators_seen.add(indicator)
        labs_seen.add(lab)
        for r in regions:
            regions_seen.add(canonicalize_region(r))
        for s in sides:
            sides_seen.add(s)

    region_to_idx    = {r: i for i, r in enumerate(sorted(regions_seen))}
    side_to_idx      = {s: i for i, s in enumerate(sorted(sides_seen))}
    indicator_to_idx = {ind: i for i, ind in enumerate(sorted(indicators_seen))}
    lab_to_idx       = {l: i for i, l in enumerate(sorted(labs_seen))}

    print(f"[build_dataset] Vocabulary: "
          f"{len(region_to_idx)} regions, {len(side_to_idx)} sides, "
          f"{len(indicator_to_idx)} indicators, {len(lab_to_idx)} labs")

    # --- Animal split ---
    # Use session_id as proxy for animal_id (one row per session)
    all_subjects = []
    for npz_path in npzs:
        with np.load(npz_path, allow_pickle=True) as d:
            all_subjects.append(_get_str(d, "subject_id", default=npz_path.stem))
    unique_subjects = sorted(set(all_subjects))

    rng = np.random.default_rng(42)
    rng.shuffle(unique_subjects := list(unique_subjects))
    n = len(unique_subjects)
    n_train = max(1, int(n * args.train_frac))
    n_val   = max(1, int(n * args.val_frac))
    train_subjects = set(unique_subjects[:n_train])
    val_subjects   = set(unique_subjects[n_train: n_train + n_val])
    test_subjects  = set(unique_subjects[n_train + n_val:])

    split_map = {}
    for s in train_subjects: split_map[s] = "train"
    for s in val_subjects:   split_map[s] = "val"
    for s in test_subjects:  split_map[s] = "test"

    print(f"[build_dataset] Animal split: "
          f"{len(train_subjects)} train / {len(val_subjects)} val / "
          f"{len(test_subjects)} test")

    # --- Pass 2: build windows ---
    all_blue      = defaultdict(list)   # split -> list of [n_w, W]
    all_corrected = defaultdict(list)
    all_region    = defaultdict(list)
    all_side      = defaultdict(list)
    all_indicator = defaultdict(list)
    all_lab       = defaultdict(list)
    manifest_rows = []

    t0 = time.time()
    n_skipped_col = 0

    for npz_path in npzs:
        with np.load(npz_path, allow_pickle=True) as d:
            indicator  = _get_str(d, "indicator")
            lab        = _get_str(d, "lab")
            subject_id = _get_str(d, "subject_id", default=npz_path.stem)
            src_fs     = _get_float(d, "fs_hz", default=args.target_fs)

            blue      = np.asarray(d["blue"],      dtype=np.float32)
            corrected = np.asarray(d["corrected"], dtype=np.float32)
            regions   = [str(x) for x in d["region_names"].tolist()]
            sides     = [str(x) for x in d["sides"].tolist()]

        # Skip sessions with no corrected data (all-NaN)
        if np.all(np.isnan(corrected)):
            warnings.warn(
                f"Session {npz_path.name} has no corrected data -- skipped. "
                f"Sessions without ground truth cannot be used for supervised training.",
                UserWarning,
            )
            continue

        split = split_map.get(subject_id, "train")

        # Resample
        T = min(blue.shape[0], corrected.shape[0])
        blue      = resample_to_target(blue[:T],      src_fs, args.target_fs)
        corrected = resample_to_target(corrected[:T], src_fs, args.target_fs)

        if indicator not in indicator_to_idx or lab not in lab_to_idx:
            continue

        ind_int = indicator_to_idx[indicator]
        lab_int = lab_to_idx[lab]

        for col in range(blue.shape[1]):
            r_canon = canonicalize_region(regions[col])
            s       = sides[col]
            if r_canon not in region_to_idx or s not in side_to_idx:
                n_skipped_col += 1
                continue

            corr_col = corrected[:, col]
            if np.var(corr_col[np.isfinite(corr_col)]) < args.min_corrected_var:
                n_skipped_col += 1
                continue

            ri_int = region_to_idx[r_canon]
            si_int = side_to_idx[s]

            blue_wins = slide_windows(blue[:, col], args.window_size, args.stride)
            corr_wins = slide_windows(corr_col,     args.window_size, args.stride)

            if blue_wins.shape[0] == 0:
                continue

            all_blue[split].append(blue_wins)
            all_corrected[split].append(corr_wins)
            all_region[split].append(
                np.full(len(blue_wins), ri_int, dtype=np.int32)
            )
            all_side[split].append(
                np.full(len(blue_wins), si_int, dtype=np.int32)
            )
            all_indicator[split].append(
                np.full(len(blue_wins), ind_int, dtype=np.int32)
            )
            all_lab[split].append(
                np.full(len(blue_wins), lab_int, dtype=np.int32)
            )
            manifest_rows.append({
                "npz": npz_path.name,
                "session_id": subject_id,
                "split": split,
                "region": r_canon,
                "side": s,
                "indicator": indicator,
                "lab": lab,
                "n_windows": len(blue_wins),
            })

    if n_skipped_col:
        print(f"[build_dataset] Skipped {n_skipped_col} columns "
              f"(unsupported region/side or zero-variance corrected).")

    # --- Concatenate and balance ---
    def _concat(d):
        out = {}
        for split, arrays in d.items():
            if arrays:
                out[split] = np.concatenate(arrays, axis=0)
        return out

    blue_splits      = _concat(all_blue)
    corrected_splits = _concat(all_corrected)
    region_splits    = _concat(all_region)
    side_splits      = _concat(all_side)
    indicator_splits = _concat(all_indicator)
    lab_splits       = _concat(all_lab)

    if args.balance_by != "none":
        for split in list(blue_splits.keys()):
            (blue_splits[split], corrected_splits[split],
             region_splits[split], side_splits[split],
             indicator_splits[split], lab_splits[split]) = _balance(
                blue_splits[split], corrected_splits[split],
                region_splits[split], side_splits[split],
                indicator_splits[split], lab_splits[split],
                by=indicator_splits[split] if args.balance_by == "indicator"
                   else lab_splits[split],
                rng=np.random.default_rng(42),
            )

    # --- Save ---
    total = sum(len(v) for v in blue_splits.values())
    print(f"\n[build_dataset] Total windows: {total:,}")
    for split in ("train", "val", "test"):
        n = len(blue_splits.get(split, []))
        print(f"  {split:5s}: {n:,}")

    dataset_path = out_dir / "combined_windows_dataset.npz"
    np.savez_compressed(
        dataset_path,
        **{f"{split}_blue":      blue_splits.get(split, np.array([]))
           for split in ("train", "val", "test")},
        **{f"{split}_corrected": corrected_splits.get(split, np.array([]))
           for split in ("train", "val", "test")},
        **{f"{split}_region":    region_splits.get(split, np.array([]))
           for split in ("train", "val", "test")},
        **{f"{split}_side":      side_splits.get(split, np.array([]))
           for split in ("train", "val", "test")},
        **{f"{split}_indicator": indicator_splits.get(split, np.array([]))
           for split in ("train", "val", "test")},
        **{f"{split}_lab":       lab_splits.get(split, np.array([]))
           for split in ("train", "val", "test")},
    )

    enc_path = out_dir / "encoding_maps.json"
    with open(enc_path, "w") as f:
        json.dump({
            "region_to_idx":    region_to_idx,
            "side_to_idx":      side_to_idx,
            "indicator_to_idx": indicator_to_idx,
            "lab_to_idx":       lab_to_idx,
            "config": {
                "target_fs_hz": args.target_fs,
                "window_size":  args.window_size,
                "stride":       args.stride,
            },
        }, f, indent=2)

    manifest_path = out_dir / "windows_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    elapsed = time.time() - t0
    print(f"\n[build_dataset] Done in {elapsed:.1f}s")
    print(f"  Dataset : {dataset_path}")
    print(f"  Encoding: {enc_path}")
    print(f"  Manifest: {manifest_path}")


def _balance(blue, corrected, region, side, indicator, lab, by, rng):
    """Oversample minority classes so each has equal representation."""
    classes, counts = np.unique(by, return_counts=True)
    max_count = counts.max()
    idx_all = []
    for cls in classes:
        idx_cls = np.where(by == cls)[0]
        n_extra = max_count - len(idx_cls)
        if n_extra > 0:
            extra = rng.choice(idx_cls, size=n_extra, replace=True)
            idx_cls = np.concatenate([idx_cls, extra])
        idx_all.append(idx_cls)
    idx = rng.permutation(np.concatenate(idx_all))
    return (blue[idx], corrected[idx], region[idx],
            side[idx], indicator[idx], lab[idx])


if __name__ == "__main__":
    main()
