# -*- coding: utf-8 -*-
"""
Page 2 — Evaluate Correction Quality
"""

import sys
from pathlib import Path
import numpy as np
import streamlit as st

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO))

from components.style import section_header, step_label, get_theme
from components.file_picker import pick_session_file, pick_session_folder, pick_session_files
from components.model_selector import model_selector_widget
from components.plots import (
    trace_figure, psd_figure, fsi_bar, fc_heatmap, band_power_bars
)

t = get_theme()
section_header("Evaluate Correction Quality", "Compare HemoTCN output against ground-truth corrected signals.")
st.markdown("---")

left, right = st.columns([1, 2], gap="large")

with left:
    step_label(1, "Load session with ground truth")
    st.caption(
        "Select one session (folder of .mat files, or a single .npz / .nwb file)."
    )

    load_mode = st.radio(
        "Load mode",
        ["Single file", "Session folder"],
        horizontal=True,
        key="eval_load_mode",
    )

    raw_path = None
    if load_mode == "Single file":
        raw_path = pick_session_file(key="eval_single")
    else:
        raw_path = pick_session_folder(key="eval_folder")

    load_btn = st.button("Load Session", key="eval_load_btn", type="secondary")

    if load_btn and raw_path:
        p = Path(raw_path)
        with st.spinner("Loading..."):
            try:
                if p.is_dir():
                    from hemotcn.io.mat import scan_mat_folder, load_mat_session
                    mat_files = scan_mat_folder(p, recursive=True)
                    if not mat_files:
                        st.error(f"No .mat files found in {p}.")
                    else:
                        sess = load_mat_session(mat_files)
                        st.session_state["eval_session_loaded"] = sess
                        st.success(f"Loaded {len(sess['region_names'])} regions, {sess['blue'].shape[0]} frames")
                else:
                    from hemotcn.io import load_session
                    sess = load_session(p)
                    st.session_state["eval_session_loaded"] = sess
                    st.success(f"Loaded {len(sess['region_names'])} regions, {sess['blue'].shape[0]} frames")
            except Exception as e:
                st.error(f"Failed to load: {e}")

    session = st.session_state.get("eval_session_loaded")

    st.markdown("---")
    step_label(2, "Choose model")
    model_cfg = model_selector_widget(key_prefix="eval_model", show_adapt=False)

    device = st.selectbox("Compute device", ["cpu", "cuda"], key="eval_device")

    run_btn = st.button(
        "▶  Run Evaluation",
        type="primary",
        disabled=(session is None or model_cfg is None),
        key="eval_run",
    )

with right:
    if session is None:
        st.info("👈  Load a session to get started.")
        st.stop()

    has_gt = (
        "corrected" in session
        and session["corrected"] is not None
        and not np.all(np.isnan(session["corrected"]))
    )
    if not has_gt:
        st.warning(
            "No ground-truth corrected data found in this session. "
            "R² and FC metrics require ground truth."
        )

    if run_btn and model_cfg:
        with st.spinner("Running evaluation..."):
            try:
                from hemotcn.registry import load_model
                from hemotcn.inference import reconstruct_session
                from hemotcn.metrics import session_metrics

                model, enc, cfg = load_model(
                    model_cfg["model_name"] or "HemoTCN-Base",
                    weights_path=model_cfg.get("weights_path"),
                    device=device,
                    verbose=False,
                )
                pred = reconstruct_session(
                    session, model, enc,
                    indicator=model_cfg["indicator"],
                    lab_name=model_cfg["lab_name"],
                    device=device,
                    verbose=False,
                )
                corrected = session.get("corrected") if has_gt else None
                metrics = session_metrics(
                    blue=session["blue"], pred=pred, corrected=corrected,
                    fs=session.get("fs_hz", 20.0), sides=session["sides"],
                )
                st.session_state["eval_pred"]    = pred
                st.session_state["eval_session"] = session
                st.session_state["eval_metrics"] = metrics
            except Exception as e:
                st.error(f"Evaluation failed: {e}")
                st.stop()

    pred    = st.session_state.get("eval_pred")
    session = st.session_state.get("eval_session", session)
    metrics = st.session_state.get("eval_metrics")

    if pred is None:
        st.info("Configure the model on the left, then click **Run Evaluation**.")
        st.stop()

    st.success(f"Done — {pred.shape[1]} regions evaluated.")

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("FSI — Blue",   f"{metrics['fsi_blue']:.3f}")
    kpi_cols[1].metric("FSI — HemoTCN", f"{metrics['fsi_pred']:.3f}",
                       delta=f"{metrics['fsi_pred'] - metrics['fsi_blue']:.3f}")
    if has_gt:
        kpi_cols[2].metric("Mean correction R²", f"{metrics['mean_corr_r2']:.3f}")
        kpi_cols[3].metric("FC similarity",       f"{metrics['fc_sim_pred_vs_true']:.3f}")

    st.markdown("---")

    from components.session_loader import region_selector
    col_idx, region_name, side = region_selector(session, key="eval_region_sel")
    fs = session.get("fs_hz", 20.0)
    T  = min(session["blue"].shape[0], pred.shape[0])
    t_ax = np.arange(T) / fs

    blue_trace = session["blue"][:T, col_idx]
    pred_trace = pred[:T, col_idx]
    gt_trace   = session["corrected"][:T, col_idx] if has_gt else None

    st.markdown(f"#### Traces — {region_name} [{side}]")
    signals = {"Blue (input)": blue_trace, "HemoTCN": pred_trace}
    if gt_trace is not None:
        signals["Ground truth"] = gt_trace
    st.plotly_chart(trace_figure(t_ax, signals), use_container_width=True)

    st.markdown("#### Spectral analysis")
    try:
        from hemotcn.metrics import compute_psd, fast_slow_index, band_power, BANDS

        def _psd(trace):
            f, p, _ = compute_psd(trace[:, None], fs, nperseg=min(1024, T))
            return f, p

        f_b, p_b = _psd(blue_trace)
        f_p, p_p = _psd(pred_trace)
        psds = {"Blue": (f_b, p_b), "HemoTCN": (f_p, p_p)}
        fsi  = {"Blue": fast_slow_index(f_b, p_b), "HemoTCN": fast_slow_index(f_p, p_p)}
        bp   = {
            "Blue":    {b: band_power(f_b, p_b, lo, hi) for b, (lo, hi) in BANDS.items()},
            "HemoTCN": {b: band_power(f_p, p_p, lo, hi) for b, (lo, hi) in BANDS.items()},
        }
        if gt_trace is not None:
            f_g, p_g = _psd(gt_trace)
            psds["Ground truth"] = (f_g, p_g)
            fsi["Ground truth"]  = fast_slow_index(f_g, p_g)
            bp["Ground truth"]   = {b: band_power(f_g, p_g, lo, hi) for b, (lo, hi) in BANDS.items()}

        c1, c2 = st.columns(2)
        with c1: st.plotly_chart(psd_figure(psds), use_container_width=True)
        with c2: st.plotly_chart(fsi_bar(fsi),     use_container_width=True)
        st.plotly_chart(band_power_bars(bp),        use_container_width=True)
    except Exception as e:
        st.warning(f"Spectral metrics failed: {e}")

    if has_gt:
        st.markdown("#### Functional connectivity")
        try:
            labels = [f"{r}_{s[:1]}" for r, s in zip(session["region_names"], session["sides"])]
            fc_c1, fc_c2, fc_c3 = st.columns(3)
            with fc_c1:
                st.plotly_chart(fc_heatmap(metrics["fc_blue"],      labels, "FC — Blue"),         use_container_width=True)
            with fc_c2:
                st.plotly_chart(fc_heatmap(metrics["fc_pred"],      labels, "FC — HemoTCN"),      use_container_width=True)
            with fc_c3:
                st.plotly_chart(fc_heatmap(metrics["fc_corrected"], labels, "FC — Ground Truth"), use_container_width=True)
        except Exception as e:
            st.warning(f"FC heatmaps failed: {e}")

    if has_gt and metrics.get("correction_r2") is not None:
        st.markdown("#### Per-region correction R²")
        try:
            import pandas as pd
            r2 = metrics["correction_r2"]
            df = pd.DataFrame({
                "Region": session["region_names"],
                "Side":   session["sides"],
                "R²":     [round(float(v), 4) if np.isfinite(v) else None for v in r2],
            }).dropna()
            st.dataframe(df, use_container_width=True, height=min(400, 38 + 35 * len(df)))
        except Exception as e:
            st.warning(f"R² table failed: {e}")
