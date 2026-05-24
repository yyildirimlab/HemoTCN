# HemoTCN — Installation Guide

Step-by-step installation for Windows users with no prior Python experience.  
Estimated time: **10–15 minutes**.

---

## What you need

- A Windows 10 or 11 computer
- ~2 GB free disk space
- Internet connection (for the one-time install)
- A GPU is **not required** — HemoTCN runs fine on CPU for inference

---

## Step 1 — Install Miniforge

Miniforge is a lightweight Python environment manager. If you already have Anaconda or Miniforge installed, skip to Step 2.

1. Go to: https://github.com/conda-forge/miniforge/releases/latest
2. Download **Miniforge3-Windows-x86_64.exe**
3. Run the installer. Use all default settings.
4. When it finishes, open **Miniforge Prompt** from the Start menu (search "Miniforge Prompt").

> You should see a terminal window with `(base)` at the start of the line. That means it worked.

---

## Step 2 — Download HemoTCN

Option A — with Git (recommended):
```bash
git clone https://github.com/teneshaconnor24/HemoTCN
cd hemotcn
```

Option B — without Git:
1. Go to the HemoTCN GitHub page
2. Click the green **Code** button → **Download ZIP**
3. Extract the ZIP to a folder (e.g. `C:\Users\YourName\hemotcn`)
4. In Miniforge Prompt, navigate to that folder:
```bash
cd C:\Users\YourName\hemotcn
```

---

## Step 3 — Create a Python environment

In your Miniforge Prompt, run:

```bash
conda create -n hemotcn python=3.10 -y
conda activate hemotcn
```

You should now see `(hemotcn)` at the start of the line instead of `(base)`.

> **Important:** Every time you open a new Miniforge Prompt to use HemoTCN, you need to run `conda activate hemotcn` first.

---

## Step 4 — Install HemoTCN

```bash
pip install -e .
pip install streamlit plotly
```

This will take 2–5 minutes while it downloads dependencies.

**Optional — NWB file support:**
```bash
pip install pynwb
```

---

## Step 5 — Download pretrained weights

1. Go to the [HemoTCN Releases page](https://github.com/teneshaconnor24/HemoTCN/releases)
2. Download `HemoTCN-Base.pt` (and optionally `HemoTCN-Spectral.pt`)
3. Place the downloaded `.pt` files into the `hemotcn/weights/` folder:

```
hemotcn/
  weights/
    HemoTCN-Base.pt        ← put it here
    HemoTCN-Spectral.pt    ← optional
    registry.yaml          ← already there, do not delete
```

---

## Step 6 — Launch the GUI

In Miniforge Prompt (with the `hemotcn` environment active):

```bash
streamlit run app.py
```

Your default browser will open automatically at `http://localhost:8501`.  
You should see the HemoTCN sidebar with five pages.

> If the browser does not open automatically, copy `http://localhost:8501` into your browser manually.

---

## Updating HemoTCN

To update to a newer version:

```bash
cd C:\path\to\hemotcn
git pull
conda activate hemotcn
pip install -e .
```

Or run the included PowerShell script (preserves your weights):

```powershell
.\update_hemotcn.ps1
```

---

## Troubleshooting

**"streamlit is not recognized"**
→ Make sure you ran `conda activate hemotcn` before launching.

**"ModuleNotFoundError: No module named 'torch'"**
→ Run `pip install torch` and try again.

**The browser opens but shows a blank page**
→ Wait 10–15 seconds and refresh. Streamlit takes a moment to start.

**"FileNotFoundError: Weights not found"**
→ Make sure `HemoTCN-Base.pt` is in the `hemotcn/weights/` folder (Step 5).

**App crashes when loading a .mat file**
→ Confirm the file contains `blue_dFoF` and `violet_dFoF` arrays (or see Input Formats in the README).

**I don't have a GPU — will it still work?**
→ Yes. HemoTCN runs on CPU. Inference on a single 5-minute session takes ~10–20 seconds on a modern laptop.

---

## System requirements

| | Minimum | Recommended |
|---|---|---|
| OS | Windows 10 | Windows 11 |
| RAM | 8 GB | 16 GB |
| GPU | Not required | NVIDIA (CUDA) for faster fine-tuning |
| Storage | 1 GB | 5 GB (for training datasets) |
| Python | 3.9 | 3.10 |

---

## Getting help

If you run into an issue not covered here, please open a [GitHub Issue](https://github.com/teneshaconnor24/HemoTCN/issues) with:
1. Your Windows version
2. The full error message (copy-paste from the terminal)
3. What file format you were trying to load
