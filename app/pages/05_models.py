# -*- coding: utf-8 -*-
"""
Page 5 — Model Library
"""

import sys
from pathlib import Path
import streamlit as st

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO))

from components.style import section_header, step_label, get_theme

t = get_theme()
section_header("Model Library", "Browse available HemoTCN models and check installed weights.")
st.markdown(
    "Browse available HemoTCN models, check which weights are installed, "
    "and view model details."
)
st.markdown("---")

# ── Load registry ─────────────────────────────────────────────────────────────
try:
    import yaml
    registry_path = _REPO / "weights" / "registry.yaml"
    with open(registry_path) as f:
        registry = yaml.safe_load(f)
    models = registry.get("models", {})
except Exception as e:
    st.error(f"Could not load model registry: {e}")
    st.stop()

weights_dir = _REPO / "weights"

for model_name, entry in models.items():
    weights_file = weights_dir / entry["weights_file"]
    installed    = weights_file.exists()
    icon         = "✅" if installed else "⚠️"

    with st.expander(f"{icon}  **{model_name}**", expanded=True):
        col_info, col_metrics = st.columns([2, 1])

        with col_info:
            st.markdown(f"**Description**")
            st.caption(entry.get("description", "").strip())

            arch = entry.get("architecture", {})
            st.markdown("**Architecture**")
            st.markdown(
                f"- Hidden channels: `{arch.get('hidden_channels', 64)}`  \n"
                f"- TCN blocks: `{arch.get('num_tcn_blocks', 5)}`  \n"
                f"- Embedding dim: `{arch.get('embed_dim', 16)}`  \n"
                f"- Kernel size: `{arch.get('kernel_size', 3)}`  \n"
                f"- Predict residual: `{arch.get('predict_residual', True)}`"
            )

            enc = entry.get("encoding", {})
            st.markdown("**Supported vocabulary**")
            st.markdown(
                f"- Regions ({len(enc.get('regions', []))}): "
                f"`{'`, `'.join(enc.get('regions', []))}`  \n"
                f"- Indicators: `{'`, `'.join(enc.get('indicators', []))}`  \n"
                f"- Sides: `{'`, `'.join(enc.get('sides', []))}`  \n"
                f"- Labs: `{'`, `'.join(enc.get('labs', []))}`"
            )

            data_cfg = entry.get("data_config", {})
            st.markdown("**Data config**")
            st.markdown(
                f"- Target fs: `{data_cfg.get('target_fs_hz', 20)} Hz`  \n"
                f"- Window size: `{data_cfg.get('window_size', 256)} frames`  \n"
                f"- Stride: `{data_cfg.get('stride', 128)} frames`"
            )

        with col_metrics:
            training = entry.get("training", {})
            st.markdown("**Performance**")
            st.metric("Test correlation", f"{training.get('test_corr', '—')}")
            st.metric("Test MAE",         f"{training.get('test_mae', '—')}")
            st.metric("Best epoch",       f"{training.get('best_epoch', '—')}")
            st.metric("Parameters",       f"{training.get('n_params', '—'):,}"
                                           if isinstance(training.get('n_params'), int)
                                           else "—")

            st.markdown("**Weights file**")
            if installed:
                size_mb = weights_file.stat().st_size / 1e6
                st.success(f"Installed  ({size_mb:.1f} MB)")
                st.code(str(weights_file.relative_to(_REPO)))
            else:
                st.warning("Not installed")
                url = entry.get("download_url")
                if url:
                    st.markdown(f"[Download weights]({url})")
                else:
                    st.caption(
                        f"Place your `{entry['weights_file']}` file at:  \n"
                        f"`weights/{entry['weights_file']}`"
                    )

st.markdown("---")
st.markdown("#### Add a custom model to the library")
st.caption(
    "To register your own trained model, add an entry to "
    "`weights/registry.yaml` following the same format as the models above, "
    "then place your `.pt` file in the `weights/` folder."
)

with st.expander("Show registry.yaml template"):
    st.code("""
MyModel:
  description: My custom HemoTCN model trained on XYZ data.
  weights_file: MyModel.pt
  download_url: null
  architecture:
    embed_dim:        16
    hidden_channels:  64
    num_tcn_blocks:   5
    kernel_size:      3
    dropout:          0.10
    use_indicator:    true
    use_lab:          true
    predict_residual: true
  encoding:
    regions: [MOp, VISp, RSPagl]   # your regions here
    sides:   [bilateral, left, right]
    indicators: [GCaMP6s]
    labs: [my_lab]
  data_config:
    target_fs_hz: 20.0
    window_size:  256
    stride:       128
  training:
    test_corr:  0.9700
    test_mae:   0.00500
    best_epoch: 40
""", language="yaml")
