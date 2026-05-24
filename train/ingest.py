# -*- coding: utf-8 -*-
"""
train/ingest.py
================
Direct folder scanner for building a HemoTCN training dataset.

Unlike the original HemoLearnV2 pipeline, this does NOT require any
specific folder layout.  You just point it at a root directory and it
recursively finds all supported signal files, detects blue/violet/corrected
arrays by name scoring, and writes one unified NPZ per session.

Supported input formats
-----------------------
  .mat   MATLAB files (scipy.io / h5py for v7.3)
  .npz   NumPy archives (unified schema or raw arrays)
  .nwb   Neurodata Without Borders (pynwb)
  .csv   Plain tables (rows=time, columns=regions)

Session assembly heuristic
---------------------------
For .mat files: files in the same immediate parent folder are grouped
as one session (one file per region/side), matching the standard
widefield layout where each ROI's trace lives in its own .mat file.

For single-file formats (.npz, .nwb, .csv): each file = one session.

Sidecar YAML
------------
Place a file named <session_folder>.yaml (for .mat) or <file>.yaml
(for others) alongside the data to override auto-detected metadata:

    indicator: GCaMP6s        # required if cannot be auto-detected
    lab:       my_lab_name    # optional; unknown labs use averaged embedding
    fs_hz:     20.0           # override sampling rate
    line:      6s             # optional
    region_names:             # override auto-parsed region names (list)
      - MOp
      - VISp
    sides:                    # override sides (list, same length)
      - left
      - right

Usage
-----
    python train/ingest.py \\
        --data_root /path/to/your/data \\
        --out_dir   /path/to/unified_sessions \\
        --indicator GCaMP6s \\
        --lab       my_lab_name \\
        --fs_hz     20.0

    # Multiple roots with different indicators:
    python train/ingest.py \\
        --data_root /data/6f_sessions  --indicator GCaMP6f \\
        --data_root /data/6s_sessions  --indicator GCaMP6s \\
        --out_dir   /path/to/unified_sessions
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Make hemotcn importable when run from the repo root
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from hemotcn.io.mat  import load_mat_session, scan_mat_folder
from hemotcn.io.npz  import load_npz_session
from hemotcn.io.csv  import load_csv_session
from hemotcn.preprocess import canonicalize_region


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

LINE_TO_INDICATOR = {
    "6f": "GCaMP6f",
    "6s": "GCaMP6s",
    "8m": "jGCaMP8m",
}

INDICATOR_TO_LINE = {v: k for k, v in LINE_TO_INDICATOR.items()}


def _load_sidecar(path: Path) -> dict:
    """Load a .yaml sidecar next to path (or path.parent for folders)."""
    import yaml
    candidates = [
        path.parent / (path.name + ".yaml"),
        path.with_suffix(".yaml"),
        path.parent / "session.yaml",
    ]
    for c in candidates:
        if c.exists():
            with open(c) as f:
                return yaml.safe_load(f) or {}
    return {}


def _apply_sidecar(session: dict, sidecar: dict) -> dict:
    """Merge sidecar overrides into a session dict."""
    if not sidecar:
        return session
    for key in ("indicator", "lab", "fs_hz", "line"):
        if key in sidecar:
            session[key] = sidecar[key]
    if "region_names" in sidecar:
        session["region_names"] = sidecar["region_names"]
    if "sides" in sidecar:
        session["sides"] = sidecar["sides"]
    return session


def _session_id_from_path(path: Path, root: Path) -> str:
    """Generate a stable session ID from relative path."""
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path
    return str(rel).replace("/", "_").replace("\\", "_").replace(" ", "_")


def _write_unified_npz(
    out_dir:    Path,
    session_id: str,
    session:    dict,
    indicator:  str,
    lab:        str,
    line:       str,
) -> Path:
    """Write a unified-schema NPZ and return the output path."""
    safe_id = "".join(c if c.isalnum() or c in "_-" else "_" for c in session_id)
    out_path = out_dir / f"local_{safe_id}_dFoF.npz"

    blue      = session["blue"]
    violet    = session.get("violet",    np.full_like(blue, np.nan))
    corrected = session.get("corrected", np.full_like(blue, np.nan))
    T = min(blue.shape[0], violet.shape[0], corrected.shape[0])

    np.savez(
        out_path,
        source        = "local",
        lab           = lab,
        line          = line,
        indicator     = indicator,
        session_id    = session_id,
        subject_id    = session_id,
        representation= "dFoF",
        fs_hz         = float(session.get("fs_hz", 20.0)),
        atlas_version = "Allen_CCF_v3",
        T_used        = T,
        region_names  = np.array(session["region_names"]),
        sides         = np.array(session["sides"]),
        blue          = blue[:T].astype(np.float32),
        violet        = violet[:T].astype(np.float32),
        corrected     = corrected[:T].astype(np.float32),
    )
    return out_path


# ---------------------------------------------------------------------------
# Session discovery
# ---------------------------------------------------------------------------

def discover_sessions(
    root:      Path,
    indicator: str,
    lab:       str,
    fs_hz:     float = 20.0,
    verbose:   bool  = True,
) -> List[Dict]:
    """
    Recursively scan root for all supported session files.

    Returns a list of session dicts ready to be written as unified NPZs.
    Each dict has keys: blue, violet, corrected, region_names, sides,
    fs_hz, indicator, lab, source_file, session_id.
    """
    root = Path(root)
    sessions = []

    # --- .mat: group files by parent folder ---
    all_mat = scan_mat_folder(root, recursive=True)
    mat_by_folder: Dict[Path, List[Path]] = {}
    for p in all_mat:
        mat_by_folder.setdefault(p.parent, []).append(p)

    for folder, mat_files in mat_by_folder.items():
        sidecar  = _load_sidecar(folder)
        sess_ind = sidecar.get("indicator", indicator)
        sess_lab = sidecar.get("lab", lab)
        sess_fs  = float(sidecar.get("fs_hz", fs_hz))

        try:
            sess = load_mat_session(mat_files, fs_hz=sess_fs)
        except Exception as e:
            warnings.warn(f"Skipping {folder}: {e}", UserWarning)
            continue

        sess = _apply_sidecar(sess, sidecar)
        sess["indicator"]  = sess_ind
        sess["lab"]        = sess_lab
        sess["session_id"] = _session_id_from_path(folder, root)
        sessions.append(sess)

    # --- Single-file formats: .npz, .nwb, .csv ---
    for suffix, loader_fn in [
        (".npz", lambda p: load_npz_session(p)),
        (".nwb", lambda p: _load_nwb_safe(p)),
        (".csv", lambda p: load_csv_session(p, fs_hz=fs_hz)),
        (".tsv", lambda p: load_csv_session(p, fs_hz=fs_hz, sep="\t")),
    ]:
        for p in sorted(root.rglob(f"*{suffix}")):
            # Skip anything already inside a folder we handled as .mat
            if p.parent in mat_by_folder:
                continue
            sidecar  = _load_sidecar(p)
            sess_ind = sidecar.get("indicator", indicator)
            sess_lab = sidecar.get("lab", lab)

            try:
                sess = loader_fn(p)
            except Exception as e:
                warnings.warn(f"Skipping {p.name}: {e}", UserWarning)
                continue

            sess = _apply_sidecar(sess, sidecar)
            sess.setdefault("indicator",  sess_ind)
            sess.setdefault("lab",        sess_lab)
            sess["session_id"] = _session_id_from_path(p, root)
            sessions.append(sess)

    if verbose:
        print(f"[ingest] Found {len(sessions)} sessions under {root}")
    return sessions


def _load_nwb_safe(path: Path):
    try:
        from hemotcn.io.nwb import load_nwb_session
        return load_nwb_session(path)
    except ImportError:
        raise ImportError("Install pynwb to load .nwb files: pip install pynwb")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Scan a data folder and write unified NPZs for HemoTCN training."
    )
    parser.add_argument(
        "--data_root", action="append", required=True, metavar="PATH",
        help="Root folder to scan.  Repeat for multiple roots.",
    )
    parser.add_argument(
        "--out_dir", required=True,
        help="Output folder for unified NPZs.",
    )
    parser.add_argument(
        "--indicator", default="GCaMP6s",
        choices=["GCaMP6f", "GCaMP6s", "jGCaMP8m"],
        help="Default calcium indicator (can be overridden per-session by sidecar YAML).",
    )
    parser.add_argument(
        "--lab", default="my_lab",
        help="Lab identifier (used in embedding during training).",
    )
    parser.add_argument(
        "--fs_hz", type=float, default=20.0,
        help="Default sampling rate in Hz.",
    )
    parser.add_argument(
        "--recursive", action="store_true", default=True,
        help="Scan data_root recursively (default: True).",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    summary_rows = []
    n_written = 0

    for root in args.data_root:
        root = Path(root)
        print(f"\n[ingest] Scanning {root} ...")
        sessions = discover_sessions(
            root, args.indicator, args.lab, args.fs_hz
        )

        line = INDICATOR_TO_LINE.get(args.indicator, "6s")

        for sess in sessions:
            ind  = sess.get("indicator", args.indicator)
            lab  = sess.get("lab",       args.lab)
            sid  = sess["session_id"]
            ln   = INDICATOR_TO_LINE.get(ind, "6s")

            try:
                out_path = _write_unified_npz(out_dir, sid, sess, ind, lab, ln)
                n_written += 1
                summary_rows.append({
                    "session_id":  sid,
                    "indicator":   ind,
                    "lab":         lab,
                    "n_roi":       len(sess["region_names"]),
                    "T":           sess["blue"].shape[0],
                    "fs_hz":       sess.get("fs_hz", args.fs_hz),
                    "source_file": sess.get("source_file", ""),
                    "out_npz":     str(out_path),
                    "status":      "ok",
                })
            except Exception as e:
                warnings.warn(f"Failed to write {sid}: {e}", UserWarning)
                summary_rows.append({
                    "session_id": sid, "status": f"error: {e}",
                    "out_npz": "",
                })

    summary_csv = out_dir / "ingest_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    elapsed = time.time() - t0
    print(f"\n[ingest] Done.  {n_written} sessions written to {out_dir}  "
          f"({elapsed:.1f}s)")
    print(f"[ingest] Summary: {summary_csv}")


if __name__ == "__main__":
    main()
