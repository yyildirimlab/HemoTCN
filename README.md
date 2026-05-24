# HemoTCN

**Hemodynamic correction for widefield calcium imaging using a pretrained Temporal Convolutional Network.**

HemoTCN removes hemodynamic contamination from blue-channel dF/F signals in cortical widefield imaging, without requiring simultaneous violet-channel recording at inference time.  It achieves this by learning the statistical relationship between raw blue and hemodynamically corrected signals across a large multi-lab training set.

---

## Quick start

```python
import hemotcn

# See available models
hemotcn.list_models()

# Correct a session (folder of .mat files, one per brain region)
pred = hemotcn.correct(
    data      = "/path/to/session_folder",
    indicator = "GCaMP6s",          # GCaMP6f | GCaMP6s | jGCaMP8m
    device    = "cuda",             # or "cpu"
)
# pred: float32 array [T, n_roi]   predicted corrected dF/F
```

---

## Installation

```bash
git clone https://github.com/your-lab/hemotcn
cd hemotcn
pip install -e .

# For NWB support:
pip install pynwb
```

**Requirements:** Python ≥ 3.9, PyTorch ≥ 2.0, NumPy, SciPy, pandas, PyYAML, h5py

---

## Pretrained models

| Model | Description | test_corr | test_MAE | Best for |
|---|---|---|---|---|
| `HemoTCN-Base` | General-purpose, all 3 indicators, 23 regions | 0.9713 | 0.00497 | Most use cases |
| `HemoTCN-Spectral` | Fine-tuned with spectral PSD loss | 0.9691 | 0.00534 | Downstream PSD / FSI / band power analysis |

**Supported indicators:** GCaMP6f, GCaMP6s, jGCaMP8m

**Supported regions (23 Allen CCF):**
AUDp, AUDs, MOp, MOs, OB, RSPagl, RSPd, RSPv, SSp_bfd, SSp_ll, SSp_m, SSp_n, SSp_tr, SSp_ul, SSp_un, SSs, VISa, VISal, VISam, VISl, VISp, VISpm, VISrl

Regions outside this set are skipped with a warning.  To support new regions, retrain using the training scripts below.

---

## Input formats

HemoTCN accepts data in any of these formats — no special folder layout required:

| Format | Notes |
|---|---|
| `.mat` | MATLAB v5 (scipy) or v7.3 HDF5 (h5py).  Variable names auto-detected by scoring. |
| `.npz` | Unified schema (HemoTCN output) or raw arrays. |
| `.nwb` | Neurodata Without Borders (requires pynwb; tested on BraiDyn/Kondo 2025 layout). |
| `.csv` / `.tsv` | Rows = time, columns = regions.  Side inferred from `_left`/`_right` suffixes. |

For **multi-file sessions** (one .mat per region), point `correct()` at the folder:

```python
pred = hemotcn.correct(data="/path/to/session_folder", indicator="GCaMP6s")
```

For a **single file** (unified NPZ, NWB, or CSV):

```python
pred = hemotcn.correct(data="/path/to/session.npz", indicator="GCaMP6s")
```

---

## Sidecar YAML

If metadata cannot be auto-detected, place a `.yaml` file alongside your data:

```yaml
# session_folder.yaml  (or  myfile.mat.yaml)
indicator:    GCaMP6s
lab:          my_lab_name
fs_hz:        20.0
region_names: [MOp, VISp, RSPagl]   # optional override
sides:        [left, right, bilateral]
```

---

## Blue-only adaptation

If your data has no violet channel or corrected ground truth, two adaptation strategies are available.

### Option B — Amplitude normalization (fast, recommended first)

Rescales your blue signal to match the training data's amplitude distribution before inference.  No fine-tuning required.

```python
pred = hemotcn.correct(
    data      = "/path/to/session",
    indicator = "GCaMP6s",
    normalize = True,       # <-- Option B
)
```

### Option A — Spectral fine-tuning (advanced, multiple sessions)

Fine-tunes the model so its output PSDs match the expected post-correction spectral shape (from the training set prior).  Requires at least 2–3 sessions (~5 min each at 20 Hz) for stable PSD estimates.

```python
from hemotcn.registry import load_model
from hemotcn.adapt import spectral_finetune
from hemotcn.io.mat import scan_mat_folder, load_mat_session

model, enc, cfg = load_model("HemoTCN-Base", device="cuda")

# Load your blue-only sessions
sessions = [
    load_mat_session(scan_mat_folder(f"/data/session_{i}"), fs_hz=20.0)
    for i in range(5)
]

adapted_model = spectral_finetune(
    model, enc,
    blue_sessions = sessions,
    indicator     = "GCaMP6s",
    n_epochs      = 10,
    device        = "cuda",
)

# Then run inference with the adapted model
from hemotcn.inference import reconstruct_session
pred = reconstruct_session(sessions[0], adapted_model, enc, "GCaMP6s")
```

See `examples/blue_only_adapt.py` for a complete script.

---

## Training on your own data

### Step 1 — Ingest: scan your data and write unified NPZs

```bash
python train/ingest.py \
    --data_root /path/to/your/data \
    --out_dir   /path/to/unified_sessions \
    --indicator GCaMP6s \
    --lab       my_lab \
    --fs_hz     20.0
```

Supports mixed formats in the same folder tree.  Multiple `--data_root` arguments accepted.  Place a sidecar `.yaml` alongside any session to override auto-detected metadata.

### Step 2 — Build dataset: sliding windows

```bash
python train/build_dataset.py \
    --sessions_dir /path/to/unified_sessions \
    --out_dir      /path/to/window_datasets \
    --window_size  256 \
    --stride       128 \
    --balance_by   indicator
```

### Step 3a — Train from scratch

```bash
python train/train.py \
    --dataset_dir /path/to/window_datasets \
    --out_dir     /path/to/runs/my_model_v1 \
    --n_epochs    40 \
    --lr          1e-3
```

### Step 3b — Fine-tune a pretrained model on your data

Use this when you have a small number of dual-wavelength sessions and want to adapt a pretrained model rather than train from scratch.

```bash
python train/finetune.py \
    --dataset_dir /path/to/window_datasets \
    --model_name  HemoTCN-Base \
    --out_dir     /path/to/runs/my_finetune_v1 \
    --n_epochs    15 \
    --lr          2e-4
```

With very few sessions (< 5), add `--freeze_tcn` to only fine-tune the embedding layers:

```bash
python train/finetune.py ... --freeze_tcn
```

---

## Validation metrics

```python
from hemotcn.metrics import session_metrics

metrics = session_metrics(
    blue      = sess["blue"],
    pred      = pred,
    corrected = sess["corrected"],   # optional; omit for blue-only
    fs        = 20.0,
    sides     = sess["sides"],
)

print(metrics["fsi_blue"])          # fast-slow index before correction
print(metrics["fsi_pred"])          # fast-slow index after correction
print(metrics["fc_sim_pred_vs_true"])  # FC similarity to ground truth
print(metrics["mean_corr_r2"])      # mean R² of correction signal
```

---

## Architecture

**CrossLabTCN** — 129,585 parameters

```
Input [B, T]  (blue dF/F per window)
  + Embeddings: region (23), side (3), indicator (3), lab (2)  →  meta [B, 64]
  → input_proj  1x1 Conv1d  (1 + 64) → 64 channels
  → 5 × ResidualTCNBlock  (dilations 1, 2, 4, 8, 16)
  → corrected_head  1x1 Conv1d  → [B, T]
  + x_blue  (residual add; model predicts correction delta)
Output [B, T]  (predicted corrected dF/F)
```

Each embedding table row is a learned 16-dimensional vector.  For labs not seen during training, the averaged lab embedding is used automatically.

---

## External lab usage

If your lab is not in the training set, a warning is issued and the averaged lab embedding is used:

```
UserWarning: Lab 'new_lab' is not in the training set (['connort2_lab', 'kondo_2025_braidyn']).
Using averaged lab embedding. Results may vary — consider fine-tuning on your own data.
```

To suppress the warning and register your lab properly, run the fine-tuning workflow above.

---

## Citation

*(Add paper citation here when published.)*

---

## License

*(Add license here.)*
