# HemoTCN

**Deep learning hemodynamic correction for widefield calcium imaging — no violet channel required at inference.**

HemoTCN removes hemodynamic contamination from blue-channel (470 nm) dF/F signals in cortical widefield one-photon calcium imaging. A pretrained Temporal Convolutional Network learns the mapping from raw blue to hemodynamically corrected signal across a multi-lab training set, so you can apply correction to new sessions without simultaneous violet (405 nm) acquisition.

> **Paper:** *(citation forthcoming)*
> **Dataset:** Kondo et al., *Sci Data* 2025. doi: [10.1038/s41597-025-05482-y](https://doi.org/10.1038/s41597-025-05482-y)
> **Maintained by:** Tenesha Connor — Yildirim Lab

---

## What HemoTCN does

| Without HemoTCN | With HemoTCN |
|---|---|
| Blue channel dF/F contaminated with slow hemodynamic artifact | Hemodynamic artifact removed; neural-band signal recovered |
| Requires simultaneous 405 nm isosbestic channel for correction | Runs on blue-channel-only data at inference |
| Manual regression pipelines vary across labs | Standardized, reproducible correction in one click |

**Performance on held-out test sessions:**
- Pearson correlation with ground truth: **r = 0.9713**
- Mean absolute error: **MAE = 4.97 × 10⁻³**
- Fast-Slow Index recovery matches ground truth corrected signal

---

---

## Screenshots

**Run Hemodynamic Correction** — load a session, pick your model and settings, run correction in one click.

![Run Correction](docs/screenshot_correct.png)

**Correction Results** — signal traces (blue input vs. HemoTCN corrected vs. ground truth), PSD, band power, and FSI side by side.

![Correction Results](docs/screenshot_correct_results.png)

**Evaluate Correction Quality** — load a dual-wavelength session to get full quantitative metrics (correlation, MAE, FC similarity).

![Evaluate Quality](docs/screenshot_evaluate.png)

**Model Library — HemoTCN-Base** — architecture details, test correlation (r = 0.9713), and weight installation status.

![Model Library Base](docs/screenshot_model_library.png)

**Model Library — HemoTCN-Spectral** — PSD-loss fine-tuned variant optimized for spectral and band power analyses.

![Model Library Spectral](docs/screenshot_model_library2.png)


## Quickstart — GUI (recommended)

HemoTCN ships with a point-and-click Streamlit interface. No coding required.

### 1. Install

**Requirements:** [Miniforge](https://github.com/conda-forge/miniforge/releases/latest) (Windows) · Python ≥ 3.9 · PyTorch ≥ 2.0

```bash
# Clone the repo
git clone https://github.com/teneshaconnor24/HemoTCN
cd hemotcn

# Create and activate environment
conda create -n hemotcn python=3.10 -y
conda activate hemotcn

# Install
pip install -e .
pip install streamlit plotly

# Optional: NWB support
pip install pynwb
```

> **Windows users:** See [INSTALL.md](INSTALL.md) for a step-by-step walkthrough with Miniforge screenshots.

### 2. Download pretrained weights

Download weights from the [GitHub Releases page](https://github.com/teneshaconnor24/HemoTCN/releases) and place them in `hemotcn/weights/`:

```
hemotcn/
  weights/
    HemoTCN-Base.pt       ← required
    HemoTCN-Spectral.pt   ← optional
```

### 3. Launch the GUI

```bash
streamlit run app.py
```

Your browser opens automatically at `http://localhost:8501`.

---

## GUI walkthrough

The interface has five pages accessible from the sidebar.

---

### Step 1 · Run Hemodynamic Correction

Select your session data and run inference in three steps:

1. **Input mode** — single file, multiple files (Ctrl/Shift click), or an entire folder (batch)
2. **Pick session file(s)** — accepts `.mat`, `.npz`, `.nwb`, or `.csv`
3. **Model and settings** — choose HemoTCN-Base (recommended for most users), set your calcium indicator and hemisphere

Supported indicators: `GCaMP6f` · `GCaMP6s` · `jGCaMP8m`

Supported brain regions (23 Allen CCF): `AUDp, AUDs, MOp, MOs, OB, RSPagl, RSPd, RSPv, SSp_bfd, SSp_ll, SSp_m, SSp_n, SSp_tr, SSp_ul, SSp_un, SSs, VISa, VISal, VISam, VISl, VISp, VISpm, VISrl`

> Regions outside this list are skipped with a warning. To support new regions, use the Fine-Tune or Train pages.

**Blue-channel-only labs** — if you do not have a violet/isosbestic channel, select your adaptation strategy under *Adaptation Strategy*:
- **Use pretrained model as-is** — works well if your rig is similar to the training labs
- **Option B: Quick normalization** — rescales your signal amplitude to match the training distribution (recommended first try, no retraining)
- **Option A: Spectral fine-tune** — unsupervised fine-tuning using 2–3+ of your own sessions; best spectral recovery

---

### Step 2 · Inspect Correction Result

After running correction, the Inspect panel shows:

- **Signal traces** — blue input, HemoTCN corrected, and ground truth (if available) overlaid per region
- **Power Spectral Density** — Welch PSD with δ / θ / α band overlays
- **Fast-Slow Index (FSI)** — (P_theta + P_alpha) / P_delta for blue vs. corrected vs. ground truth
- **Region selector** — switch between any of your 23 regions from a dropdown

---

### Step 3 · Evaluate Correction Quality

Load a session with ground-truth corrected signals (dual-wavelength) to get a full quantitative report:

- Per-region Pearson correlation and MAE
- Band power comparison (δ, θ, α)
- Functional connectivity matrix similarity (Fisher-z Pearson r)
- Summary CSV export

---

### Step 4 · Fine-Tune on Your Data *(optional)*

Have your own dual-wavelength sessions? Fine-tune HemoTCN-Base on your lab's data:

1. Point to your windowed dataset (built by `train/ingest.py → train/build_dataset.py`)
2. Choose a pretrained starting point (HemoTCN-Base recommended)
3. Set epochs (10–20 typical), learning rate (2e-4 default), batch size
4. Optionally freeze the TCN backbone and only fine-tune embedding layers (best for < 5 sessions)
5. Click **Start Fine-Tuning** — progress logs stream live

The fine-tuned checkpoint is saved to your output folder and auto-registered in the Model Library.

---

### Step 5 · Train a New Model *(advanced)*

Train a HemoTCN model entirely from scratch on your own data:

**Step 1 · Ingest** — scans your raw data folder (supports `.mat`, `.npz`, `.nwb`, `.csv`) and writes unified session NPZs

**Step 2 · Build Dataset** — slides 256-frame windows (128-frame stride) across sessions and writes a windowed training archive

**Step 3 · Train** — trains the CrossLabTCN model with early stopping; streams loss curves live

All three steps are run from within the GUI with folder pickers — no command line needed.

---

### Step 6 · Model Library

Browse all registered pretrained and custom model checkpoints:

- Architecture summary (TCN blocks, embedding dim, hidden channels)
- Training performance (test correlation, MAE, best epoch)
- Supported vocabulary (regions, indicators, labs)
- Weight file installation status
- One-click registration of custom `.pt` checkpoints

---

## Quickstart — Python API

If you prefer scripting:

```python
import hemotcn

# List available models
hemotcn.list_models()

# Correct a session (folder of .mat files, one per brain region)
pred = hemotcn.correct(
    data      = "/path/to/session_folder",
    indicator = "GCaMP6s",    # GCaMP6f | GCaMP6s | jGCaMP8m
    device    = "cuda",       # or "cpu"
)
# pred: float32 array [T, n_roi]  — predicted corrected dF/F

# With blue-only amplitude normalization (Option B)
pred = hemotcn.correct(
    data      = "/path/to/session_folder",
    indicator = "GCaMP6s",
    normalize = True,
)
```

---

## Input formats

HemoTCN auto-detects format — no special folder layout required:

| Format | Notes |
|---|---|
| `.mat` | MATLAB v5 (scipy) or v7.3 HDF5 (h5py). Variable names auto-detected. |
| `.npz` | HemoTCN native or HemoLearn legacy flat-array format. |
| `.nwb` | Neurodata Without Borders (requires `pynwb`; tested on BraiDyn/Kondo 2025). |
| `.csv` / `.tsv` | Rows = time, columns = regions. Side inferred from `_left` / `_right` suffixes. |

**Multi-file sessions** (one `.mat` per region) → point to the session folder.
**Single unified file** (NPZ, NWB, CSV) → point directly to the file.

**Sidecar YAML** — if metadata cannot be auto-detected, place a `.yaml` next to your data:

```yaml
# session_folder.yaml
indicator:    GCaMP6s
lab:          my_lab_name
fs_hz:        20.0
region_names: [MOp, VISp, RSPagl]
sides:        [left, right, bilateral]
```

---

## Pretrained models

| Model | Description | test_corr | test_MAE | Best for |
|---|---|---|---|---|
| `HemoTCN-Base` | General purpose · all 3 indicators · 23 regions | 0.9713 | 0.00497 | Most use cases |
| `HemoTCN-Spectral` | PSD-loss fine-tune of Base | 0.9691 | 0.00534 | Downstream spectral / FSI / band power analysis |

Weights are hosted on the [Releases page](https://github.com/teneshaconnor24/HemoTCN/releases). The Model Library page will show "Not installed" with a download path if weights are missing.

---

## External lab usage

If your lab was not in the training set, HemoTCN automatically uses the averaged lab embedding and issues a warning:

```
UserWarning: Lab 'new_lab' not in training set (['connort2_lab', 'kondo_2025_braidyn']).
Using averaged lab embedding. Consider fine-tuning on your own data.
```

This works well in practice. To fully adapt the model to your rig, use the Fine-Tune page.

---

## Architecture

**CrossLabTCN** — 129,585 parameters

```
Input [B, T]  ← 256-frame blue dF/F window, one region
  + Embeddings: region(23) · side(3) · indicator(3) · lab(2)  →  meta [B, 64]
  → input_proj    1×1 Conv1d  (1+64) → 64 ch
  → 5 × ResidualTCNBlock  dilations: 1, 2, 4, 8, 16
      each: Conv1d → BN → ReLU → Conv1d → BN → ReLU + skip → dropout(0.1)
  → output_head   1×1 Conv1d  → [B, T]
  + x_blue  (residual: model predicts correction delta, not absolute signal)
Output [B, T]  ← predicted hemodynamically corrected dF/F
```

---

## Training data

HemoTCN-Base was trained on dual-wavelength widefield sessions from two labs:
- **Yildirim Lab** — local GCaMP recordings (connort2_lab)
- **Kondo / Bhaskaran Lab** — public BraiDyn dataset via [DANDI](https://dandiarchive.org/) (kondo_2025_braidyn): Kondo M, Sehara K, Harukuni R, Aoki R, Sugimoto S, Tanaka YR, Matsuzaki M, Nakae K. Multimodal dataset linking wide-field calcium imaging to behavior changes in operant lever-pull task in mice. *Sci Data.* 2025 Jul 29;12(1):1264. doi: [10.1038/s41597-025-05482-y](https://doi.org/10.1038/s41597-025-05482-y). PMID: 40730544.

All sessions resampled to 20 Hz. Ground-truth corrected signals derived by linear regression of the 405 nm isosbestic channel onto the 470 nm blue channel.

---

## Command-line training reference

```bash
# Step 1 — Ingest raw data
python train/ingest.py \
    --data_root /path/to/data \
    --out_dir   /path/to/unified_sessions \
    --indicator GCaMP6s --lab my_lab --fs_hz 20.0

# Step 2 — Build windowed dataset
python train/build_dataset.py \
    --sessions_dir /path/to/unified_sessions \
    --out_dir      /path/to/window_datasets

# Step 3a — Train from scratch
python train/train.py \
    --dataset_dir /path/to/window_datasets \
    --out_dir     /path/to/runs/my_model_v1 \
    --n_epochs 40 --lr 1e-3

# Step 3b — Fine-tune pretrained model
python train/finetune.py \
    --dataset_dir /path/to/window_datasets \
    --model_name  HemoTCN-Base \
    --out_dir     /path/to/runs/my_finetune_v1 \
    --n_epochs 15 --lr 2e-4

# Fine-tune embeddings only (< 5 sessions)
python train/finetune.py ... --freeze_tcn
```

---

## Validation metrics

```python
from hemotcn.metrics import session_metrics

metrics = session_metrics(
    blue      = sess["blue"],
    pred      = pred,
    corrected = sess["corrected"],  # optional — omit for blue-only
    fs        = 20.0,
    sides     = sess["sides"],
)

print(metrics["fsi_blue"])             # fast-slow index before correction
print(metrics["fsi_pred"])             # fast-slow index after correction
print(metrics["fc_sim_pred_vs_true"])  # FC similarity to ground truth
print(metrics["mean_corr_r2"])         # mean R² of correction signal
```

---

## Citation

*(Add citation when published.)*

---

## License

*(Add license.)*
