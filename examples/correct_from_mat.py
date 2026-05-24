"""
examples/correct_from_mat.py
==============================
Run HemoTCN-Base on a folder of .mat files (one file per brain region).

This is the most common use case for local widefield data.

Usage:
    python examples/correct_from_mat.py \\
        --session_folder /path/to/session \\
        --indicator      GCaMP6s \\
        --out_npz        /path/to/output.npz
"""

import argparse
from pathlib import Path

import numpy as np
import hemotcn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session_folder", required=True,
                        help="Folder containing .mat files for one session.")
    parser.add_argument("--indicator", default="GCaMP6s",
                        choices=["GCaMP6f", "GCaMP6s", "jGCaMP8m"])
    parser.add_argument("--model_name", default="HemoTCN-Base",
                        help="HemoTCN-Base or HemoTCN-Spectral")
    parser.add_argument("--lab",    default=None,
                        help="Your lab name (optional; uses averaged embedding if unknown).")
    parser.add_argument("--fs_hz",  type=float, default=20.0)
    parser.add_argument("--device", default="cpu",
                        help="'cpu' or 'cuda'")
    parser.add_argument("--normalize", action="store_true",
                        help="Apply Option B amplitude normalization (recommended for "
                             "blue-only data from labs not in the training set).")
    parser.add_argument("--out_npz", default=None,
                        help="Save corrected output to this .npz file.")
    args = parser.parse_args()

    # --- Run correction ---
    pred = hemotcn.correct(
        data        = args.session_folder,
        indicator   = args.indicator,
        model_name  = args.model_name,
        lab_name    = args.lab,
        fs_hz       = args.fs_hz,
        device      = args.device,
        normalize   = args.normalize,
    )

    print(f"\nOutput shape: {pred.shape}  (T={pred.shape[0]}, n_roi={pred.shape[1]})")
    print(f"NaN columns (unsupported regions): "
          f"{int(np.all(np.isnan(pred), axis=0).sum())}")

    # --- Save ---
    if args.out_npz:
        out = Path(args.out_npz)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, pred_corrected=pred)
        print(f"Saved to {out}")

    # --- Quick PSD sanity check ---
    try:
        from hemotcn.metrics import compute_psd, fast_slow_index

        # Load the original blue from the session
        from hemotcn.io import scan_folder, load_mat_session
        from hemotcn.io.mat import scan_mat_folder
        mat_files = scan_mat_folder(args.session_folder)
        sess = load_mat_session(mat_files, fs_hz=args.fs_hz)
        blue = sess["blue"]

        T = min(blue.shape[0], pred.shape[0])
        fs = args.fs_hz
        freqs_b, psd_b, _ = compute_psd(blue[:T], fs)
        freqs_p, psd_p, _ = compute_psd(pred[:T], fs)

        fsi_blue = fast_slow_index(freqs_b, psd_b)
        fsi_pred = fast_slow_index(freqs_p, psd_p)

        print(f"\nFast-slow index (higher is better neural signal quality):")
        print(f"  Blue (input) : {fsi_blue:.3f}")
        print(f"  Pred (output): {fsi_pred:.3f}")
        if fsi_pred > fsi_blue:
            print("  ✓ Correction increased FSI (expected behavior).")
        else:
            print("  ⚠ FSI did not increase.  Check indicator / normalization.")
    except Exception as e:
        print(f"(PSD check skipped: {e})")


if __name__ == "__main__":
    main()
