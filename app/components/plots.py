# -*- coding: utf-8 -*-
"""
app/components/plots.py
========================
Shared Plotly figure builders used across all HemoTCN pages.
"""

from __future__ import annotations
from typing import List, Optional
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BLUE_COLOR    = "#4C9BE8"
VIOLET_COLOR  = "#A855F7"
PRED_COLOR    = "#10B981"
GROUND_COLOR  = "#F59E0B"
GRAY_COLOR    = "#94A3B8"

TEMPLATE = "plotly_dark"


# ---------------------------------------------------------------------------
# Trace viewer
# ---------------------------------------------------------------------------

def trace_figure(
    time:       np.ndarray,
    signals:    dict,           # label -> [T] array
    title:      str  = "",
    ylabel:     str  = "dF/F",
    region:     str  = "",
) -> go.Figure:
    """Overlay multiple signals on one time axis."""
    colors = [BLUE_COLOR, PRED_COLOR, GROUND_COLOR, VIOLET_COLOR, GRAY_COLOR]
    fig = go.Figure()
    for i, (label, trace) in enumerate(signals.items()):
        if trace is None or np.all(np.isnan(trace)):
            continue
        fig.add_trace(go.Scatter(
            x=time, y=trace,
            mode="lines",
            name=label,
            line=dict(color=colors[i % len(colors)], width=1.5),
        ))
    fig.update_layout(
        template=TEMPLATE,
        title=dict(text=f"{title}  {region}", font_size=14),
        xaxis_title="Time (s)",
        yaxis_title=ylabel,
        height=320,
        margin=dict(l=50, r=20, t=40, b=40),
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


# ---------------------------------------------------------------------------
# PSD comparison
# ---------------------------------------------------------------------------

def psd_figure(
    psds:   dict,           # label -> (freqs [n_f], psd [n_f])
    title:  str = "Power Spectral Density",
    log_y:  bool = True,
) -> go.Figure:
    colors = [BLUE_COLOR, PRED_COLOR, GROUND_COLOR, VIOLET_COLOR, GRAY_COLOR]
    fig = go.Figure()
    for i, (label, (freqs, psd)) in enumerate(psds.items()):
        if psd is None:
            continue
        fig.add_trace(go.Scatter(
            x=freqs, y=psd,
            mode="lines",
            name=label,
            line=dict(color=colors[i % len(colors)], width=2),
        ))

    # Band shading
    band_colors = {
        "δ (0–4 Hz)":   ("rgba(99,102,241,0.10)", 0.01, 4.0),
        "θ (4–8 Hz)":   ("rgba(16,185,129,0.10)", 4.0, 8.0),
        "α (8–10 Hz)":  ("rgba(245,158,11,0.10)", 8.0, 9.99),
    }
    for band_name, (color, lo, hi) in band_colors.items():
        fig.add_vrect(x0=lo, x1=hi, fillcolor=color,
                      line_width=0, annotation_text=band_name,
                      annotation_position="top left",
                      annotation_font_size=10)

    fig.update_layout(
        template=TEMPLATE,
        title=dict(text=title, font_size=14),
        xaxis_title="Frequency (Hz)",
        yaxis_title="Power (dF/F²/Hz)",
        yaxis_type="log" if log_y else "linear",
        height=340,
        margin=dict(l=50, r=20, t=40, b=40),
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


# ---------------------------------------------------------------------------
# FSI bar chart
# ---------------------------------------------------------------------------

def fsi_bar(
    values: dict,   # label -> float
    title:  str = "Fast-Slow Index",
) -> go.Figure:
    colors = [BLUE_COLOR, PRED_COLOR, GROUND_COLOR]
    labels = list(values.keys())
    vals   = [values[l] for l in labels]

    fig = go.Figure(go.Bar(
        x=labels, y=vals,
        marker_color=colors[:len(labels)],
        text=[f"{v:.3f}" for v in vals],
        textposition="outside",
    ))
    fig.update_layout(
        template=TEMPLATE,
        title=dict(text=title, font_size=14),
        yaxis_title="FSI  (higher = better neural signal)",
        height=300,
        margin=dict(l=50, r=20, t=40, b=40),
        showlegend=False,
    )
    return fig


# ---------------------------------------------------------------------------
# FC heatmap
# ---------------------------------------------------------------------------

def fc_heatmap(
    fc:      np.ndarray,
    labels:  List[str],
    title:   str = "Functional Connectivity",
) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=fc,
        x=labels, y=labels,
        colorscale="RdBu_r",
        zmid=0,
        colorbar=dict(title="Fisher z"),
    ))
    fig.update_layout(
        template=TEMPLATE,
        title=dict(text=title, font_size=14),
        height=420,
        margin=dict(l=80, r=20, t=40, b=80),
        xaxis=dict(tickfont_size=9, tickangle=45),
        yaxis=dict(tickfont_size=9),
    )
    return fig


# ---------------------------------------------------------------------------
# Training loss curves
# ---------------------------------------------------------------------------

def loss_curve(
    history: list,      # list of dicts with keys: epoch, train_loss, val_loss
    title:   str = "Training Loss",
) -> go.Figure:
    epochs     = [r["epoch"]      for r in history]
    train_loss = [r["train_loss"] for r in history]
    val_loss   = [r.get("val_loss", None) for r in history]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=epochs, y=train_loss,
        mode="lines+markers", name="Train",
        line=dict(color=BLUE_COLOR, width=2),
    ))
    if any(v is not None for v in val_loss):
        fig.add_trace(go.Scatter(
            x=epochs, y=val_loss,
            mode="lines+markers", name="Val",
            line=dict(color=PRED_COLOR, width=2),
        ))
    fig.update_layout(
        template=TEMPLATE,
        title=dict(text=title, font_size=14),
        xaxis_title="Epoch",
        yaxis_title="Loss",
        yaxis_type="log",
        height=300,
        margin=dict(l=50, r=20, t=40, b=40),
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


# ---------------------------------------------------------------------------
# Band power comparison (grouped bar)
# ---------------------------------------------------------------------------

def band_power_bars(
    band_powers: dict,   # label -> {band: float}
    title: str = "Band Power Comparison",
) -> go.Figure:
    bands  = ["delta", "theta", "alpha"]
    colors = [BLUE_COLOR, PRED_COLOR, GROUND_COLOR]
    fig = go.Figure()
    for i, (label, bp) in enumerate(band_powers.items()):
        fig.add_trace(go.Bar(
            name=label,
            x=["δ (0–4 Hz)", "θ (4–8 Hz)", "α (8–10 Hz)"],
            y=[bp.get(b, float("nan")) for b in bands],
            marker_color=colors[i % len(colors)],
        ))
    fig.update_layout(
        template=TEMPLATE,
        title=dict(text=title, font_size=14),
        yaxis_title="Band Power",
        yaxis_type="log",
        barmode="group",
        height=300,
        margin=dict(l=50, r=20, t=40, b=40),
        legend=dict(orientation="h", y=-0.2),
    )
    return fig
