# -*- coding: utf-8 -*-
"""
Page 3 — Fine-Tune on Your Data
"""

import sys
import json
from pathlib import Path
import streamlit as st

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO))

from components.file_picker import pick_session_folder, pick_weights_file, pick_output_folder
from components.plots import loss_curve
from components.style import section_header, step_label, get_theme

t = get_theme()
section_header("Fine-Tune on Your Data", "Adapt a pretrained HemoTCN model to your own lab's dual-wavelength sessions.")
st.markdown(
    "Use this when you have your own sessions with both **blue** and **corrected** signals "
    "and want a model tuned to your lab's data."
)
st.markdown("---")

left, right = st.columns([1, 2], gap="large")

with left:
    step_label(1, "Your windowed dataset")
    st.caption(
        "First run **train/ingest.py** → **train/build_dataset.py** on your data "
        "to produce a `combined_windows_dataset.npz`."
    )
    dataset_dir = pick_session_folder(key="ft_dataset_folder")
    if dataset_dir:
        npz = Path(dataset_dir) / "combined_windows_dataset.npz"
        enc_candidates = [
            Path(dataset_dir) / "encoding_maps.json",
            Path(dataset_dir) / "combined_encoding_maps.json",
            Path(dataset_dir) / "combined_encoding_maps",
        ]
        enc_found = next((p for p in enc_candidates if p.exists()), None)

        if npz.exists() and enc_found:
            st.success(f"Dataset ready: `{npz.name}` + `{enc_found.name}`")
        elif npz.exists() and not enc_found:
            st.warning(
                "Found `combined_windows_dataset.npz` but no encoding maps file. "
                "Expected `encoding_maps.json` or `combined_encoding_maps.json` in the same folder."
            )
        else:
            st.warning("No `combined_windows_dataset.npz` found. Run build_dataset.py first.")

    step_label(2, "Pretrained model to start from")
    model_choice = st.radio(
        "Starting point",
        ["HemoTCN-Base (recommended)", "HemoTCN-Spectral", "Custom .pt file"],
        key="ft_model_choice",
    )
    custom_pt = None
    if model_choice == "Custom .pt file":
        custom_pt = pick_weights_file(key="ft_custom_pt")

    step_label(3, "Training settings")
    n_epochs   = st.slider("Epochs", 5, 50, 15, key="ft_epochs")
    lr         = st.select_slider(
        "Learning rate",
        options=[1e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3],
        value=2e-4,
        key="ft_lr",
        format_func=lambda x: f"{x:.0e}",
    )
    batch_size = st.select_slider(
        "Batch size",
        options=[64, 128, 256, 512],
        value=256,
        key="ft_batch",
    )
    freeze_tcn = st.checkbox(
        "Freeze TCN — only fine-tune embeddings",
        value=False,
        key="ft_freeze",
        help="Use when you have very few sessions (< 5). Prevents overfitting.",
    )

    step_label(4, "Output folder")
    out_dir = pick_output_folder(key="ft_out_folder")
    if out_dir:
        st.caption(f"Saving to: `{out_dir}`")

    ready = (
        dataset_dir
        and out_dir
        and (model_choice != "Custom .pt file" or custom_pt)
    )

    run_btn = st.button(
        "▶  Start Fine-Tuning",
        type="primary",
        disabled=not ready,
        key="ft_run",
    )

with right:
    if not ready:
        st.info("👈  Fill in the settings on the left to get started.")
        st.stop()

    if run_btn:
        st.session_state["ft_history"] = []
        st.session_state["ft_running"] = True
        st.session_state["ft_status"]  = "running"
        st.session_state["ft_error"]   = None

    if not st.session_state.get("ft_running") and not st.session_state.get("ft_history"):
        st.info("Click **Start Fine-Tuning** when ready.")
        st.stop()

    if st.session_state.get("ft_running"):
        progress_bar = st.progress(0)
        status_text  = st.empty()
        chart_slot   = st.empty()

        model_name = (
            "HemoTCN-Base"    if "Base"     in model_choice else
            "HemoTCN-Spectral" if "Spectral" in model_choice else
            None
        )

        try:
            import subprocess, sys as _sys
            # Note: finetune.py auto-detects device (CUDA if available, else CPU)
            # Do NOT pass --device — the script doesn't accept it
            cmd = [
                _sys.executable,
                str(_REPO / "train" / "finetune.py"),
                "--dataset_dir", dataset_dir,
                "--out_dir",     out_dir,
                "--n_epochs",    str(n_epochs),
                "--lr",          str(lr),
                "--batch_size",  str(batch_size),
            ]
            if model_name:
                cmd += ["--model_name", model_name]
            elif custom_pt:
                cmd += ["--pretrained", custom_pt]
            if freeze_tcn:
                cmd.append("--freeze_tcn")

            status_text.info("Starting fine-tuning subprocess...")
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(_REPO))
            output = result.stdout + result.stderr

            history = []
            for line in output.splitlines():
                if "Epoch" in line and "/" in line:
                    try:
                        parts    = line.split()
                        ep_str   = next(p for p in parts if "/" in p)
                        epoch    = int(ep_str.split("/")[0].lstrip("Epoch").strip())
                        tl_tok   = next((p for p in parts if p.startswith("tl=")), None)
                        vl_tok   = next((p for p in parts if p.startswith("vl=")), None)
                        tr_loss  = float(tl_tok.split("=")[1]) if tl_tok else 0.0
                        vl_loss  = float(vl_tok.split("=")[1]) if vl_tok else 0.0
                        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": vl_loss})
                        progress_bar.progress(min(epoch / n_epochs, 1.0))
                        if history:
                            chart_slot.plotly_chart(
                                loss_curve(history, "Fine-Tuning Loss"),
                                use_container_width=True,
                            )
                    except Exception:
                        pass

            st.session_state["ft_history"] = history
            st.session_state["ft_running"] = False
            st.session_state["ft_status"]  = "done" if result.returncode == 0 else "error"
            if result.returncode != 0:
                st.session_state["ft_error"] = (result.stderr or output)[-3000:]

        except Exception as e:
            st.session_state["ft_running"] = False
            st.session_state["ft_status"]  = "error"
            st.session_state["ft_error"]   = str(e)

    # ── Results ───────────────────────────────────────────────────────────────
    status = st.session_state.get("ft_status", "")

    if status == "done":
        st.success("Fine-tuning complete.")
        progress_bar = st.progress(100)

        hist_csv = Path(out_dir) / "training_history.csv"
        if hist_csv.exists():
            import pandas as pd
            history = pd.read_csv(hist_csv).to_dict("records")
            st.plotly_chart(loss_curve(history, "Fine-Tuning Loss"), use_container_width=True)

        summary_json = Path(out_dir) / "run_summary.json"
        if summary_json.exists():
            with open(summary_json) as f:
                summary = json.load(f)
            c1, c2, c3 = st.columns(3)
            c1.metric("Best epoch",    summary.get("best_epoch", "—"))
            c2.metric("Best val loss", f"{summary.get('best_val_loss', 0):.2e}")
            c3.metric("Test corr",     f"{summary.get('test_corr', 0):.4f}")
            st.code(f"{out_dir}/best_model.pt\n{out_dir}/training_history.csv\n{out_dir}/run_summary.json")
            st.info("To use your model: select **Custom model** on the **Run Hemodynamic Correction** page.")

    elif status == "error":
        err = st.session_state.get("ft_error", "Unknown error")
        st.error(f"Fine-tuning failed:\n\n{err}")
        st.caption("Check that your dataset folder contains `combined_windows_dataset.npz` and `encoding_maps.json`.")
