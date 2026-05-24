"""
examples/blue_only_adapt.py
=============================
Apply HemoTCN to blue-only data (no violet / no corrected ground truth).

Two adaptation strategies:

  Option B (default, fast):
    Rescale signal amplitude to match the training distribution.
    Pass --normalize to correct().

  Option A (advanced, needs multiple sessions):
    Fine-tune the model using PSD-based spectral loss.
    Run spectral_finetune() first, then apply the adapted model.

Usage:
    # Option B (just normalize and run):
    python examples/blue_only_adapt.py \\
        --session_folder /path/to/session \\
        --indicator GCaMP6s \\
        --normalize

    # Option A (spectral fine-tune on multiple sessions first):
    python examples/blue_only_adapt.py \\
        --session_folder  /path/to/session_to_correct \\
        --adapt_folder    /path/to/folder_with_multiple_sessions \\
        --indicator       GCaMP6s \\
        --spectral        \\
        --n_epochs        10
"""

import argparse
from pathlib import Path

import numpy as np
import hemotcn
from hemotcn.registry import load_model
from hemotcn.io.mat import scan_mat_folder, load_mat_session


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session_folder", required=True)
    parser.add_argument("--indicator", default="GCaMP6s",
                        choices=["GCaMP6f", "GCaMP6s", "jGCaMP8m"])
    parser.add_argument("--model_name", default="HemoTCN-Base")
    parser.add_argument("--lab",    default=None)
    parser.add_argument("--fs_hz",  type=float, default=20.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out_npz", default=None)

    # Option B
    parser.add_argument("--normalize", action="store_true",
                        help="Option B: amplitude normalization before inference.")

    # Option A
    parser.add_argument("--spectral", action="store_true",
                        help="Option A: spectral fine-tuning (requires --adapt_folder).")
    parser.add_argument("--adapt_folder", default=None,
                        help="Folder with multiple blue-only sessions for spectral "
                             "fine-tuning.  Each subfolder or .mat collection = one session.")
    parser.add_argument("--n_epochs", type=int, default=10)

    args = parser.parse_args()

    # --- Load model ---
    model, enc, cfg = load_model(args.model_name, device=args.device)

    # --- Option A: spectral fine-tune ---
    if args.spectral:
        if not args.adapt_folder:
            raise ValueError("--adapt_folder is required for --spectral fine-tuning.")

        from hemotcn.adapt import spectral_finetune

        adapt_root = Path(args.adapt_folder)
        print(f"[Option A] Scanning {adapt_root} for sessions to fine-tune on...")

        # Collect sessions: each immediate subfolder = one .mat session
        blue_sessions = []
        subfolders = sorted([d for d in adapt_root.iterdir() if d.is_dir()])
        if subfolders:
            for sub in subfolders:
                mat_files = scan_mat_folder(sub, recursive=False)
                if mat_files:
                    try:
                        sess = load_mat_session(mat_files, fs_hz=args.fs_hz)
                        blue_sessions.append(sess)
                    except Exception as e:
                        print(f"  Skipping {sub.name}: {e}")
        else:
            # No subfolders -- treat the whole folder as one session
            mat_files = scan_mat_folder(adapt_root)
            if mat_files:
                blue_sessions.append(load_mat_session(mat_files, fs_hz=args.fs_hz))

        if not blue_sessions:
            raise ValueError(f"No .mat sessions found in {adapt_root}")

        print(f"[Option A] Fine-tuning on {len(blue_sessions)} sessions "
              f"for {args.n_epochs} epochs...")
        model = spectral_finetune(
            model, enc,
            blue_sessions=blue_sessions,
            indicator=args.indicator,
            lab_name=args.lab,
            n_epochs=args.n_epochs,
            device=args.device,
            normalize=True,   # always normalize before spectral fine-tune
        )

    # --- Run correction ---
    pred = hemotcn.correct(
        data       = args.session_folder,
        indicator  = args.indicator,
        model_name = args.model_name,
        lab_name   = args.lab,
        fs_hz      = args.fs_hz,
        device     = args.device,
        normalize  = args.normalize or args.spectral,
    ) if not args.spectral else _run_with_model(
        model, enc, args.session_folder, args.indicator,
        args.lab, args.fs_hz, args.device,
    )

    print(f"\nOutput shape: {pred.shape}")

    if args.out_npz:
        np.savez(args.out_npz, pred_corrected=pred)
        print(f"Saved to {args.out_npz}")


def _run_with_model(model, enc, session_folder, indicator, lab, fs_hz, device):
    """Run a (potentially fine-tuned) model directly."""
    from hemotcn.io.mat import scan_mat_folder, load_mat_session
    from hemotcn.inference import reconstruct_session

    mat_files = scan_mat_folder(session_folder)
    sess      = load_mat_session(mat_files, fs_hz=fs_hz)
    return reconstruct_session(
        sess, model, enc, indicator,
        lab_name=lab, device=device, normalize=True,
    )


if __name__ == "__main__":
    main()
