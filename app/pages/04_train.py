# -*- coding: utf-8 -*-
"""
Page 4 — Train a New Model
"""

import sys
import json
from pathlib import Path
import streamlit as st

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO))

from components.file_picker import pick_session_folder, pick_output_folder
from components.plots import loss_curve
from components.style import section_header, step_label, get_theme

t = get_theme()
section_header("Train a New Model", "Train a HemoTCN model from scratch on your own data.")
st.markdown(
    "Use this to train a model fully tailored to your lab, indicator, or region set. "
    "You'll need dual-wavelength sessions with both **blue** and **corrected** signals."
)

with st.expander("Training workflow overview", expanded=False):
    st.markdown("""
**Three steps before you can train:**

1. **Ingest** — scan your data folder and write unified session NPZs
2. **Build dataset** — slice sessions into overlapping windows
3. **Train** — run the training loop

This page drives all three. Run them in order.
""")

st.markdown("---")

tab1, tab2, tab3 = st.tabs(["Step 1 · Ingest", "Step 2 · Build Dataset", "Step 3 · Train"])

# ── Step 1: Ingest ────────────────────────────────────────────────────────────
with tab1:
    st.markdown("#### Scan your data and write unified session NPZs")
    st.caption("Point to the root folder containing your raw data. Supported: .mat (one file per region), .npz, .nwb, .csv.")

    step_label(1, "Raw data folder")
    data_root = pick_session_folder(key="ing_root")
    if data_root:
        st.caption(f"Selected: `{data_root}`")

    step_label(2, "Output folder for unified sessions")
    out_sessions = pick_output_folder(key="ing_out")
    if out_sessions:
        st.caption(f"Output: `{out_sessions}`")

    ing_indicator = st.selectbox("Default indicator", ["GCaMP6s", "GCaMP6f", "jGCaMP8m"], key="ing_indicator")
    ing_lab       = st.text_input("Lab name", placeholder="my_lab", key="ing_lab")
    ing_fs        = st.number_input("Sampling rate (Hz)", value=20.0, step=0.1, key="ing_fs")

    ing_ready = bool(data_root and out_sessions)
    if st.button("▶  Run Ingest", disabled=not ing_ready, key="ing_run", type="primary"):
        with st.spinner("Scanning data..."):
            try:
                import subprocess, sys as _sys
                cmd = [
                    _sys.executable, str(_REPO / "train" / "ingest.py"),
                    "--data_root", data_root,
                    "--out_dir",   out_sessions,
                    "--indicator", ing_indicator,
                    "--lab",       ing_lab or "my_lab",
                    "--fs_hz",     str(ing_fs),
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(_REPO))
                if result.returncode == 0:
                    st.success("Ingest complete.")
                    if result.stdout:
                        st.code(result.stdout[-2000:])
                    npzs = list(Path(out_sessions).glob("*_dFoF.npz"))
                    if npzs:
                        st.info(f"Found {len(npzs)} unified NPZs written.")
                else:
                    st.error("Ingest failed.")
                    st.code(result.stderr[-2000:])
            except Exception as e:
                st.error(str(e))

# ── Step 2: Build dataset ─────────────────────────────────────────────────────
with tab2:
    st.markdown("#### Slice sessions into sliding windows")

    step_label(1, "Unified sessions folder (from Step 1)")
    sessions_dir = pick_session_folder(key="bd_sessions")
    if sessions_dir:
        st.caption(f"Selected: `{sessions_dir}`")

    step_label(2, "Output dataset folder")
    out_dataset = pick_output_folder(key="bd_out")
    if out_dataset:
        st.caption(f"Output: `{out_dataset}`")

    bd_window  = st.slider("Window size (frames)", 128, 512, 256, key="bd_window")
    bd_stride  = st.slider("Stride (frames)",       32, 256, 128, key="bd_stride")
    bd_balance = st.selectbox("Balance classes by", ["indicator", "lab", "none"], key="bd_balance")

    bd_ready = bool(sessions_dir and out_dataset)
    if st.button("▶  Build Dataset", disabled=not bd_ready, key="bd_run", type="primary"):
        with st.spinner("Building windowed dataset..."):
            try:
                import subprocess, sys as _sys
                cmd = [
                    _sys.executable, str(_REPO / "train" / "build_dataset.py"),
                    "--sessions_dir", sessions_dir,
                    "--out_dir",      out_dataset,
                    "--window_size",  str(bd_window),
                    "--stride",       str(bd_stride),
                    "--balance_by",   bd_balance,
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(_REPO))
                if result.returncode == 0:
                    st.success("Dataset built.")
                    if result.stdout:
                        st.code(result.stdout[-2000:])
                    manifest = Path(out_dataset) / "windows_manifest.csv"
                    if manifest.exists():
                        import pandas as pd
                        df = pd.read_csv(manifest)
                        st.markdown(f"**{len(df):,} window batches across {df['session_id'].nunique()} sessions**")
                        st.dataframe(
                            df.groupby(["indicator", "split"])["n_windows"].sum().reset_index(),
                            use_container_width=True,
                        )
                else:
                    st.error("Dataset build failed.")
                    st.code(result.stderr[-2000:])
            except Exception as e:
                st.error(str(e))

# ── Step 3: Train ─────────────────────────────────────────────────────────────
with tab3:
    st.markdown("#### Train a HemoTCN model from scratch")
    st.caption("Device is auto-detected: GPU (CUDA) if available, otherwise CPU.")

    step_label(1, "Dataset folder (from Step 2)")
    tr_dataset = pick_session_folder(key="tr_dataset")
    if tr_dataset:
        npz = Path(tr_dataset) / "combined_windows_dataset.npz"
        if npz.exists():
            st.success(f"Dataset found: `{npz.name}`")
        else:
            st.warning("No `combined_windows_dataset.npz` found — run Step 2 first.")

    step_label(2, "Output folder")
    tr_out = pick_output_folder(key="tr_out")
    if tr_out:
        st.caption(f"Output: `{tr_out}`")

    tr_epochs = st.slider("Epochs", 10, 100, 40, key="tr_epochs")
    tr_lr     = st.select_slider(
        "Learning rate",
        options=[1e-4, 5e-4, 1e-3, 2e-3],
        value=1e-3,
        key="tr_lr",
        format_func=lambda x: f"{x:.0e}",
    )
    tr_batch  = st.select_slider("Batch size", [64, 128, 256, 512], 256, key="tr_batch")

    with st.expander("Advanced architecture settings"):
        tr_hidden  = st.slider("Hidden channels", 32, 128, 64, key="tr_hidden")
        tr_blocks  = st.slider("TCN blocks",        3,   8,  5, key="tr_blocks")
        tr_embed   = st.slider("Embedding dim",      8,  32, 16, key="tr_embed")
        tr_dropout = st.slider("Dropout",          0.0, 0.3, 0.1, step=0.05, key="tr_dropout")

    tr_ready = bool(tr_dataset and tr_out)
    if st.button("▶  Start Training", disabled=not tr_ready, key="tr_run", type="primary"):
        with st.spinner("Training… (this will take a while)"):
            try:
                import subprocess, sys as _sys
                # Note: train.py auto-detects device — do NOT pass --device
                cmd = [
                    _sys.executable, str(_REPO / "train" / "train.py"),
                    "--dataset_dir", tr_dataset,
                    "--out_dir",     tr_out,
                    "--n_epochs",    str(tr_epochs),
                    "--lr",          str(tr_lr),
                    "--batch_size",  str(tr_batch),
                    "--hidden",      str(tr_hidden),
                    "--n_blocks",    str(tr_blocks),
                    "--embed_dim",   str(tr_embed),
                    "--dropout",     str(tr_dropout),
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(_REPO))

                if result.returncode == 0:
                    st.success("Training complete.")

                    hist_csv = Path(tr_out) / "training_history.csv"
                    if hist_csv.exists():
                        import pandas as pd
                        history = pd.read_csv(hist_csv).to_dict("records")
                        st.plotly_chart(loss_curve(history, "Training Loss"), use_container_width=True)

                    summary_json = Path(tr_out) / "run_summary.json"
                    if summary_json.exists():
                        with open(summary_json) as f:
                            summary = json.load(f)
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Best epoch",    summary.get("best_epoch", "—"))
                        c2.metric("Best val loss", f"{summary.get('best_val_loss', 0):.2e}")
                        c3.metric("Test corr",     f"{summary.get('test_corr', 0):.4f}")
                else:
                    st.error("Training failed.")
                    st.code(result.stderr[-3000:])
            except Exception as e:
                st.error(str(e))
