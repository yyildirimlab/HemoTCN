# -*- coding: utf-8 -*-
"""
hemotcn/model.py
=================
Core model architecture for HemoTCN.

CrossLabTCN: a residual temporal convolutional network that predicts
hemodynamic-corrected dF/F from raw blue-channel dF/F, conditioned on
brain region, hemisphere side, calcium indicator, and lab identity.

Architecture
------------
  input_proj     : 1x1 Conv1d  (1 + meta_dim) -> hidden_channels
  tcn            : 5x ResidualTCNBlock  (dilations 1, 2, 4, 8, 16)
  corrected_head : 1x1 Conv1d  hidden_channels -> 1

With predict_residual=True (default for pretrained weights), the head
predicts (corrected - blue) and adds blue back internally.  The output
is always the predicted corrected signal -- callers do NOT need to add
blue themselves.

Conditioning
------------
Each sample is tagged with integer indices for region, side, indicator,
and lab.  These are looked up in small learned embedding tables and
broadcast as constant-time channels alongside the blue trace.

For samples from labs not seen during training, pass lab_emb_override
(a precomputed averaged embedding vector) instead of lab_idx.
"""

from __future__ import annotations
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Residual TCN block
# ---------------------------------------------------------------------------
class ResidualTCNBlock(nn.Module):
    """
    Two dilated Conv1d layers with BatchNorm, ReLU, Dropout, and a
    residual (skip) connection.  Acausal padding -- the model sees
    context in both directions within each window.
    """

    def __init__(self, channels: int, kernel_size: int = 3,
                 dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2

        self.conv1 = nn.Conv1d(channels, channels, kernel_size,
                               padding=pad, dilation=dilation)
        self.bn1   = nn.BatchNorm1d(channels)
        self.act1  = nn.ReLU(inplace=True)
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                               padding=pad, dilation=dilation)
        self.bn2   = nn.BatchNorm1d(channels)
        self.act2  = nn.ReLU(inplace=True)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.drop1(self.act1(self.bn1(self.conv1(x))))
        out = self.drop2(self.bn2(self.conv2(out)))
        return self.act2(out + residual)


# ---------------------------------------------------------------------------
# CrossLabTCN
# ---------------------------------------------------------------------------
class CrossLabTCN(nn.Module):
    """
    Hemodynamic correction TCN.

    Parameters
    ----------
    n_regions, n_sides, n_indicators, n_labs : int
        Vocabulary sizes for each conditioning axis.
    embed_dim : int
        Size of each embedding vector (default 16).
    hidden_channels : int
        Number of channels throughout the TCN (default 64).
    num_blocks : int
        Number of ResidualTCNBlocks (default 5; dilations = 2^0..2^4).
    kernel_size : int
        Conv kernel size (default 3).
    dropout : float
        Dropout rate inside each block (default 0.1).
    use_indicator, use_lab : bool
        Whether to include indicator / lab conditioning axes.
        Must match the checkpoint being loaded.
    predict_residual : bool
        If True (pretrained default), the head predicts (corrected - blue)
        and blue is added back inside forward().  Output = corrected signal.

    Forward
    -------
    forward(x_blue, region_idx, side_idx,
            indicator_idx=None, lab_idx=None, lab_emb_override=None)

      x_blue           : [B, T]       float32  raw blue dF/F
      region_idx        : [B]          long
      side_idx          : [B]          long
      indicator_idx     : [B]          long     (required if use_indicator=True)
      lab_idx           : [B]          long     (required if use_lab=True
                                                 and no override)
      lab_emb_override  : [embed_dim]  float32  tensor
                          When provided, ALL samples in the batch use this
                          vector instead of a lookup.  Use for external labs
                          not seen during training (pass the averaged embedding
                          computed by registry.py at load time).
    """

    def __init__(
        self,
        n_regions:        int,
        n_sides:          int,
        n_indicators:     int,
        n_labs:           int,
        embed_dim:        int   = 16,
        hidden_channels:  int   = 64,
        num_blocks:       int   = 5,
        kernel_size:      int   = 3,
        dropout:          float = 0.1,
        use_indicator:    bool  = True,
        use_lab:          bool  = True,
        predict_residual: bool  = False,
    ):
        super().__init__()
        self.use_indicator    = use_indicator
        self.use_lab          = use_lab
        self.predict_residual = predict_residual
        self.embed_dim        = embed_dim

        self.region_emb = nn.Embedding(n_regions, embed_dim)
        self.side_emb   = nn.Embedding(n_sides,   embed_dim)
        if use_indicator:
            self.indicator_emb = nn.Embedding(n_indicators, embed_dim)
        if use_lab:
            self.lab_emb = nn.Embedding(n_labs, embed_dim)

        meta_dim = embed_dim * (2 + int(use_indicator) + int(use_lab))
        self.input_proj = nn.Conv1d(1 + meta_dim, hidden_channels, kernel_size=1)

        self.tcn = nn.Sequential(*[
            ResidualTCNBlock(
                channels=hidden_channels,
                kernel_size=kernel_size,
                dilation=2 ** i,
                dropout=dropout,
            )
            for i in range(num_blocks)
        ])

        self.corrected_head = nn.Conv1d(hidden_channels, 1, kernel_size=1)

    def forward(
        self,
        x_blue:           torch.Tensor,
        region_idx:       torch.Tensor,
        side_idx:         torch.Tensor,
        indicator_idx:    torch.Tensor | None = None,
        lab_idx:          torch.Tensor | None = None,
        lab_emb_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x_blue.unsqueeze(1)          # [B, 1, T]
        B, _, T = x.shape

        emb_parts = [self.region_emb(region_idx), self.side_emb(side_idx)]

        if self.use_indicator:
            if indicator_idx is None:
                raise ValueError("indicator_idx is required when use_indicator=True")
            emb_parts.append(self.indicator_emb(indicator_idx))

        if self.use_lab:
            if lab_emb_override is not None:
                # External lab: broadcast the override vector across all samples
                lab_vec = lab_emb_override.unsqueeze(0).expand(B, -1)
            elif lab_idx is not None:
                lab_vec = self.lab_emb(lab_idx)
            else:
                raise ValueError(
                    "Either lab_idx or lab_emb_override must be provided "
                    "when use_lab=True."
                )
            emb_parts.append(lab_vec)

        meta = torch.cat(emb_parts, dim=1)               # [B, meta_dim]
        meta = meta.unsqueeze(-1).expand(B, meta.shape[1], T)

        h = torch.cat([x, meta], dim=1)                  # [B, 1+meta_dim, T]
        h = self.input_proj(h)
        h = self.tcn(h)
        out = self.corrected_head(h).squeeze(1)           # [B, T]

        if self.predict_residual:
            out = out + x_blue
        return out


# ---------------------------------------------------------------------------
# Builder helper (used by registry and training scripts)
# ---------------------------------------------------------------------------
def build_cross_lab_tcn(
    model_cfg: dict,
    n_regions:    int,
    n_sides:      int,
    n_indicators: int,
    n_labs:       int,
) -> CrossLabTCN:
    """Construct a CrossLabTCN from a YAML config dict + vocabulary sizes."""
    return CrossLabTCN(
        n_regions=n_regions,
        n_sides=n_sides,
        n_indicators=n_indicators,
        n_labs=n_labs,
        embed_dim=int(model_cfg.get("embed_dim", 16)),
        hidden_channels=int(model_cfg.get("hidden_channels", 64)),
        num_blocks=int(model_cfg.get("num_tcn_blocks", 5)),
        kernel_size=int(model_cfg.get("kernel_size", 3)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        use_indicator=bool(model_cfg.get("use_indicator", True)),
        use_lab=bool(model_cfg.get("use_lab", True)),
        predict_residual=bool(model_cfg.get("predict_residual", False)),
    )
