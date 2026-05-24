"""
hemotcn.adapt
=============
Blue-only model adaptation strategies.

Option B -- normalize_to_training (in hemotcn.preprocess)
    Fast, zero-training amplitude rescaling.  Use first.

Option A -- spectral_finetune (in hemotcn.adapt.spectral)
    PSD-based fine-tuning using spectral priors from the training set.
    Use when Option B is not sufficient and you have multiple sessions.
"""

from ..preprocess import normalize_to_training, apply_normalization
from .spectral import spectral_finetune

__all__ = [
    "normalize_to_training",
    "apply_normalization",
    "spectral_finetune",
]
