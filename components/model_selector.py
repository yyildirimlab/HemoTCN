# -*- coding: utf-8 -*-
"""
app/components/model_selector.py
==================================
Reusable widget for selecting a model and indicator.
Returns (model, enc, cfg, indicator, lab_name) or None on failure.
"""

from __future__ import annotations
import sys
from pathlib import Path
import streamlit as st

_REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_REPO))

INDICATORS = ["GCaMP6s", "GCaMP6f", "jGCaMP8m"]

MODEL_DESCRIPTIONS = {
    "HemoTCN-Base (recommended)": {
        "key": "HemoTCN-Base",
        "desc": "General-purpose pretrained model from the paper. "
                "Best for most use cases.",
    },
    "HemoTCN-Spectral": {
        "key": "HemoTCN-Spectral",
        "desc": "Spectrally-aware variant. Better for downstream PSD, "
                "band power, or FSI analysis.",
    },
    "Custom model (.pt file)": {
        "key": None,
        "desc": "Load your own trained or fine-tuned model checkpoint.",
    },
}

ADAPT_OPTIONS = {
    "Use pretrained model as-is": "none",
    "Quick normalization — adapt amplitude to training distribution (Option B)": "optionB",
    "Spectral fine-tune on my blue-only sessions (Option A)": "optionA",
}


def model_selector_widget(
    key_prefix:     str  = "model",
    show_adapt:     bool = True,
    show_indicator: bool = True,
) -> dict | None:
    """
    Renders model selection UI.

    Returns dict with keys:
        model_name, weights_path, indicator, lab_name,
        adapt_mode  ('none' | 'optionB' | 'optionA')
    or None if custom path is not yet filled.
    """
    st.markdown("#### Model")

    choice = st.radio(
        "Which model do you want to use?",
        list(MODEL_DESCRIPTIONS.keys()),
        key=f"{key_prefix}_choice",
        help="HemoTCN-Base is the default model from the paper.",
    )
    meta = MODEL_DESCRIPTIONS[choice]
    st.caption(meta["desc"])

    weights_path = None
    model_name   = meta["key"]

    if meta["key"] is None:
        weights_path = st.text_input(
            "Path to your .pt checkpoint",
            key=f"{key_prefix}_custom_path",
            placeholder="/path/to/my_model/best_model.pt",
        )
        if not weights_path:
            st.warning("Enter a path to your checkpoint to continue.")
            return None

    if show_indicator:
        st.markdown("#### Calcium indicator")
        indicator = st.selectbox(
            "Indicator used in this experiment",
            INDICATORS,
            key=f"{key_prefix}_indicator",
        )
    else:
        indicator = None

    st.markdown("#### Lab identity")
    lab_name = st.text_input(
        "Lab name (optional)",
        key=f"{key_prefix}_lab",
        placeholder="my_lab_name",
        help="If your lab is not in the training set, the averaged embedding is used. "
             "Leave blank to use averaged embedding automatically.",
    ) or None

    adapt_mode = "none"
    if show_adapt:
        st.markdown("#### Adaptation strategy")
        adapt_choice = st.radio(
            "How should the model handle your data?",
            list(ADAPT_OPTIONS.keys()),
            key=f"{key_prefix}_adapt",
            help="Option B is fast and requires no extra data.\n"
                 "Option A fine-tunes the model on your own blue-only sessions.",
        )
        adapt_mode = ADAPT_OPTIONS[adapt_choice]

    return {
        "model_name":   model_name,
        "weights_path": weights_path,
        "indicator":    indicator,
        "lab_name":     lab_name,
        "adapt_mode":   adapt_mode,
    }
