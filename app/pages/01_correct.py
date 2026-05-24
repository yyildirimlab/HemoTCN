# -*- coding: utf-8 -*-
"""Page 1 — Run Hemodynamic Correction"""

import sys
from pathlib import Path
import numpy as np
import streamlit as st

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO))

from components.style       import section_header, step_label, get_theme
from components.file_picker import (
    pick_session_file, pick_session_files,
    pick_session_folder, pick_output_folder,
)
from components.session_loader import region_selector
from components.model_selector import model_selector_widget
from components.plots          import trace_figure, psd_figure, fsi_bar, band_power_bars

t = get_theme()

section_header(
    "Run Hemodynamic Correction",
    "Apply HemoTCN to one session or a batch of sessions.",
)
st.markdown("---")

left, right = st.columns([1, 2], gap="large")

# ─────────────────────────────────────────────────────────────────────────────
# LEFT: controls
# ─────────────────────────────────────────────────────────────────────────────
with left:

    step_label(1, "Input mode")
    input_mode = st.radio(
        "input_mode",
        [
            "Single file",
            "Select specific files",
            "Entire folder (batch)",
        ],
        label_visibility="collapsed",
        key="corr_input_mode",
    )
    st.markdown("")

    # ── Single file ───────────────────────────────────────────────────────────
    if input_mode == "Single file":
        step_label(2, "Pick session file")
        st.caption(
            "Browse to any .npz, .nwb, or .mat file — "
            "all types appear together in the dialog."
        )
        single_path = pick_session_file(key="corr_single")

    # ── Select specific files ─────────────────────────────────────────────────
    elif input_mode == "Select specific files":
        step_label(2, "Pick session files")
        st.caption(
            "Opens a file dialog showing all session types. "
            "Hold **Shift** to select a range, **Ctrl** to pick individual files."
        )
        multi_paths = pick_session_files(key="corr_multi")
        single_path = None

    # ── Entire folder ─────────────────────────────────────────────────────────
    else:
        step_label(2, "Pick folder")
        st.caption(
            "All .npz, .nwb, and .mat sessions found inside "
            "the folder (recursively) will be processed."
        )
        batch_folder = pick_session_folder(key="corr_folder")
        single_path  = None

        # Preview what's in the folder
        folder_val = st.session_state.get("_fp_corr_folder_val")
        if folder_val and Path(folder_val).is_dir():
            root = Path(folder_val)
            npz  = list(root.rglob("*.npz"))
            nwb  = list(root.rglob("*.nwb"))
            mat  = list(root.rglob("*.mat"))
            total = len(npz) + len(nwb) + len(mat)
            if total:
                st.info(
                    f"Found **{total}** session file(s):  \n"
                    f"NPZ: {len(npz)}  ·  NWB: {len(nwb)}  ·  MAT: {len(mat)}"
                )
            else:
                st.warning("No .npz / .nwb / .mat files found in that folder.")

    st.markdown("")
    step_label(3, "Model and settings")
    model_cfg = model_selector_widget(key_prefix="corr_model", show_adapt=True)

    st.markdown("")
    step_label(4, "Compute device")
    device = st.selectbox(
        "Device", ["cpu", "cuda"],
        key="corr_device", label_visibility="collapsed",
    )

    st.markdown("")
    step_label(5, "Output folder  (optional)")
    save_path = pick_output_folder(key="corr_output")

    # ── Readiness check ───────────────────────────────────────────────────────
    def _input_ready() -> bool:
        if input_mode == "Single file":
            v = st.session_state.get("_fp_corr_single_val")
            return bool(v and Path(v).exists())
        elif input_mode == "Select specific files":
            v = st.session_state.get("_fp_corr_multi_val")
            return bool(v and len(v) > 0)
        else:
            v = st.session_state.get("_fp_corr_folder_val")
            return bool(v and Path(v).is_dir())

    st.markdown("")
    run_btn = st.button(
        "Run Correction",
        type="primary",
        disabled=not (model_cfg is not None and _input_ready()),
        key="corr_run",
    )

# ─────────────────────────────────────────────────────────────────────────────
# RIGHT: results
# ─────────────────────────────────────────────────────────────────────────────
with right:

    if not _input_ready():
        st.info("Select input(s) on the left, then click **Run Correction**.")
        st.stop()

    # ── Collect paths to process ──────────────────────────────────────────────
    def _collect_paths() -> list[Path]:
        if input_mode == "Single file":
            return [Path(st.session_state["_fp_corr_single_val"])]

        elif input_mode == "Select specific files":
            return [Path(p) for p in st.session_state["_fp_corr_multi_val"]]

        else:
            root = Path(st.session_state["_fp_corr_folder_val"])
            return (
                list(root.rglob("*.npz")) +
                list(root.rglob("*.nwb")) +
                list(root.rglob("*.mat"))
            )

    # ── Load one path (or a list of .mat paths) → proper session dict ────────
    def _mat_to_session(rec: dict) -> dict:
        """
        Wrap a single load_mat_file() result into the session dict format
        that reconstruct_session() expects: blue/violet/corrected as [T,1]
        arrays, region_names as a list, etc.
        """
        import numpy as np
        blue = rec["blue"]
        if blue is None:
            raise ValueError("No blue trace found in MAT file.")
        T = len(blue)
        def col(arr):
            if arr is None:
                return np.full((T, 1), np.nan, dtype=np.float32)
            return np.asarray(arr, dtype=np.float32).reshape(T, 1)
        return {
            "blue":         col(rec["blue"]),
            "violet":       col(rec.get("violet")),
            "corrected":    col(rec.get("corrected")),
            "region_names": [rec["region"] or "unknown"],
            "sides":        [rec["side"]   or "unknown"],
            "fs_hz":        20.0,
            "source_files": [rec.get("source_file", "")],
        }

    def _load_path(p: Path) -> dict:
        suffix = p.suffix.lower()
        if suffix == ".npz":
            from hemotcn.io.npz import load_npz_session
            return load_npz_session(p)
        elif suffix == ".nwb":
            from hemotcn.io.nwb import load_nwb_session
            return load_nwb_session(p)
        elif suffix == ".mat":
            from hemotcn.io.mat import load_mat_file
            rec = load_mat_file(p)
            return _mat_to_session(rec)
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

    def _load_mat_group(paths: list[Path]) -> dict:
        """
        Load multiple .mat files (one per ROI) from the same session
        and assemble them into a single session dict via load_mat_session.
        """
        from hemotcn.io.mat import load_mat_session
        return load_mat_session(paths, fs_hz=20.0)

    # ── Run ───────────────────────────────────────────────────────────────────
    if run_btn and model_cfg:
        from hemotcn.registry  import load_model
        from hemotcn.inference import reconstruct_session

        with st.spinner("Loading model…"):
            try:
                model, enc, cfg = load_model(
                    model_cfg.get("model_name") or "HemoTCN-Base",
                    weights_path=model_cfg.get("weights_path"),
                    device=device,
                    verbose=False,
                )
            except Exception as e:
                st.error(f"Could not load model: {e}")
                st.stop()

        paths       = _collect_paths()
        results     = []
        load_errors = []

        # ── Smart session grouping ────────────────────────────────────────
        # .mat files: when multiple are selected/found they likely come from
        # the same session (one ROI per file) — group them together so that
        # reconstruct_session gets a proper [T, n_roi] array.
        # .npz / .nwb: each file IS its own session, load individually.
        mat_paths   = [p for p in paths if p.suffix.lower() == ".mat"]
        other_paths = [p for p in paths if p.suffix.lower() != ".mat"]

        sessions_to_run: list[tuple[str, dict]] = []

        # Group MAT files: treat all selected .mat files as one session
        if mat_paths:
            try:
                sess = _load_mat_group(mat_paths)
                name = Path(mat_paths[0]).parent.name or "session"
                sessions_to_run.append((name, sess))
            except Exception as e:
                load_errors.append(f"MAT group: {e}")

        # Load non-MAT files individually
        for p in other_paths:
            try:
                sess = _load_path(p)
                sessions_to_run.append((p.stem, sess))
            except Exception as e:
                load_errors.append(f"{p.name}: {e}")

        prog      = st.progress(0)
        status_ph = st.empty()
        n         = len(sessions_to_run) or 1

        for i, (name, sess) in enumerate(sessions_to_run):
            status_ph.info(f"Processing **{name}**  ({i+1}/{len(sessions_to_run)})…")
            try:
                adapt_mode = model_cfg.get("adapt_mode", "none")

                if adapt_mode == "optionA":
                    from hemotcn.adapt.spectral import spectral_finetune
                    _m = spectral_finetune(
                        model, enc,
                        blue_sessions=[sess],
                        indicator=model_cfg["indicator"],
                        lab_name=model_cfg.get("lab_name", "external"),
                        n_epochs=5, device=device, verbose=False,
                    )
                else:
                    _m = model

                pred = reconstruct_session(
                    sess, _m, enc,
                    indicator=model_cfg["indicator"],
                    lab_name=model_cfg.get("lab_name", "external"),
                    device=device,
                    normalize=(adapt_mode in ("optionA", "optionB")),
                    verbose=False,
                )

                if save_path:
                    out = Path(save_path)
                    out.mkdir(parents=True, exist_ok=True)
                    np.savez(
                        out / f"{name}_hemotcn.npz",
                        pred_corrected=pred,
                        region_names=np.array(sess.get("region_names", [])),
                        sides=np.array(sess.get("sides", [])),
                        fs_hz=sess.get("fs_hz", 20.0),
                    )

                results.append({"name": name, "pred": pred,
                                "session": sess, "error": None})

            except Exception as e:
                results.append({"name": name, "pred": None,
                                "session": None, "error": str(e)})

            prog.progress((i + 1) / n)

        status_ph.empty()

        if load_errors:
            st.warning("Could not load:\n" + "\n".join(load_errors))

        if not results:
            st.error("No sessions could be processed.")
            st.stop()

        st.session_state["corr_results"]   = results
        st.session_state["corr_model_cfg"] = model_cfg

    # ── Show results ──────────────────────────────────────────────────────────
    results = st.session_state.get("corr_results")
    if not results:
        st.stop()

    n_ok  = sum(1 for r in results if r["error"] is None)
    n_err = len(results) - n_ok

    c1, c2 = st.columns(2)
    c1.metric("Sessions corrected", n_ok)
    if n_err:
        c2.metric("Errors", n_err)
        with st.expander("View errors"):
            for r in results:
                if r["error"]:
                    st.error(f"**{r['name']}**: {r['error']}")

    # ── Batch summary table ────────────────────────────────────────────────────
    if len(results) > 1:
        st.markdown("#### Batch summary")
        try:
            import pandas as pd
            from hemotcn.metrics import compute_psd, fast_slow_index, band_power, BANDS

            rows = []
            for r in results:
                if r["error"] or r["pred"] is None:
                    rows.append({"Session": r["name"], "Regions": "—",
                                 "FSI before": "—", "FSI after": "—",
                                 "Status": "Error"})
                    continue
                sess = r["session"]
                pred = r["pred"]
                fs   = sess.get("fs_hz", 20.0)
                T    = min(sess["blue"].shape[0], pred.shape[0])
                fsi_b, fsi_p = [], []
                for i in range(pred.shape[1]):
                    try:
                        fb, pb, _ = compute_psd(sess["blue"][:T, i:i+1], fs,
                                                nperseg=min(512, T))
                        fp, pp, _ = compute_psd(pred[:T, i:i+1], fs,
                                                nperseg=min(512, T))
                        fsi_b.append(fast_slow_index(fb, pb))
                        fsi_p.append(fast_slow_index(fp, pp))
                    except Exception:
                        pass
                rows.append({
                    "Session":    r["name"],
                    "Regions":    pred.shape[1],
                    "FSI before": round(float(np.mean(fsi_b)), 3) if fsi_b else "—",
                    "FSI after":  round(float(np.mean(fsi_p)), 3) if fsi_p else "—",
                    "Status":     "Done",
                })
            st.dataframe(pd.DataFrame(rows), use_container_width=True,
                         height=min(400, 38 + 35 * len(rows)))
        except Exception as e:
            st.warning(f"Could not build summary table: {e}")

    # ── Single session detail ──────────────────────────────────────────────────
    ok_results = [r for r in results if r["error"] is None]
    if not ok_results:
        st.stop()

    st.markdown("#### Inspect result")
    if len(ok_results) > 1:
        sel = st.selectbox(
            "Session", [r["name"] for r in ok_results],
            key="corr_inspect_sel",
        )
        detail = next(r for r in ok_results if r["name"] == sel)
    else:
        detail = ok_results[0]

    pred    = detail["pred"]
    session = detail["session"]
    fs      = session.get("fs_hz", 20.0)
    T       = min(session["blue"].shape[0], pred.shape[0])
    t_ax    = np.arange(T) / fs

    col_idx, region_name, side = region_selector(session, key="corr_region")

    blue_trace = session["blue"][:T, col_idx]
    pred_trace = pred[:T, col_idx]
    gt_trace   = (
        session["corrected"][:T, col_idx]
        if "corrected" in session and not np.all(
            np.isnan(session["corrected"][:, col_idx])
        )
        else None
    )

    signals = {"Blue (input)": blue_trace, "HemoTCN corrected": pred_trace}
    if gt_trace is not None:
        signals["Ground truth"] = gt_trace

    st.plotly_chart(
        trace_figure(t_ax, signals, region=f"{region_name} [{side}]"),
        use_container_width=True,
    )

    try:
        from hemotcn.metrics import compute_psd, fast_slow_index, band_power, BANDS

        def _psd(trace):
            f, p, _ = compute_psd(trace[:, None], fs, nperseg=min(1024, T))
            return f, p

        f_b, p_b = _psd(blue_trace)
        f_p, p_p = _psd(pred_trace)
        psds = {"Blue": (f_b, p_b), "HemoTCN": (f_p, p_p)}
        fsi  = {
            "Blue":    fast_slow_index(f_b, p_b),
            "HemoTCN": fast_slow_index(f_p, p_p),
        }
        bp = {
            "Blue":    {b: band_power(f_b, p_b, lo, hi) for b, (lo, hi) in BANDS.items()},
            "HemoTCN": {b: band_power(f_p, p_p, lo, hi) for b, (lo, hi) in BANDS.items()},
        }
        if gt_trace is not None:
            f_g, p_g = _psd(gt_trace)
            psds["Ground truth"] = (f_g, p_g)
            fsi["Ground truth"]  = fast_slow_index(f_g, p_g)
            bp["Ground truth"]   = {b: band_power(f_g, p_g, lo, hi)
                                    for b, (lo, hi) in BANDS.items()}

        c1, c2 = st.columns(2)
        with c1: st.plotly_chart(psd_figure(psds), use_container_width=True)
        with c2: st.plotly_chart(fsi_bar(fsi),     use_container_width=True)
        st.plotly_chart(band_power_bars(bp),        use_container_width=True)

    except Exception as e:
        st.warning(f"Spectral metrics unavailable: {e}")
