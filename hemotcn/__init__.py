"""
HemoTCN
========
Hemodynamic correction for widefield calcium imaging using a
pretrained Temporal Convolutional Network.

Quick start
-----------
    import hemotcn

    # See available models
    hemotcn.list_models()

    # Correct a session (folder of .mat files)
    pred = hemotcn.correct(
        data      = "/path/to/session_folder",
        indicator = "GCaMP6s",
        device    = "cuda",     # or "cpu"
    )
    # pred: float32 [T, n_roi]  predicted corrected dF/F

For blue-only data (no violet channel):
    pred = hemotcn.correct(
        data      = "/path/to/session_folder",
        indicator = "GCaMP6s",
        normalize = True,       # Option B amplitude normalization
    )

For advanced spectral fine-tuning on your own blue-only data:
    from hemotcn.adapt import spectral_finetune
    finetuned = spectral_finetune(model, enc, blue_sessions, indicator="GCaMP6s")

Supported input formats
-----------------------
  .mat   MATLAB files (scipy.io or h5py for v7.3)
  .npz   NumPy archives (unified schema or raw arrays)
  .nwb   Neurodata Without Borders (requires pynwb)
  .csv   Plain tables (rows=time, columns=regions)
  .tsv   Tab-separated variant of CSV
"""

from .pipeline import correct
from .registry import load_model, list_models

__version__ = "0.1.0"
__all__     = ["correct", "load_model", "list_models"]
