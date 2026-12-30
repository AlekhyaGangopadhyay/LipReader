# Kaggle GPU & Dataset Guide

**Project preference** — Submit one GPU notebook at a time. Check the current Kaggle jobs before pushing. A queued GPU request counts as active. Wait for it to finish or confirm cancellation before submitting a new GPU notebook or retry.

## 1. Installed Setup & File Locations
- **Kaggle Username:** `alekhya7gangopadhyay`

| Purpose | Path |
|---|---|
| Kaggle CLI executable | `D:\anaconda3\Scripts\kaggle.exe` (v2.2.6) |
| Kaggle Python package | `D:\anaconda3\Lib\site-packages\kaggle\` |
| Active API access token (`KGAT_...`) | `C:\Users\iamal\.kaggle\access_token` |
| Legacy token file (unused/superseded) | `C:\Users\iamal\.kaggle\kaggle.json` |
| M14 kernel metadata (`enable_gpu: true`) | `e:\LIP2SPEECH\kaggle_runs\m14_grid\kernel-metadata.json` |
| M14 staged notebook for Kaggle | `e:\LIP2SPEECH\kaggle_runs\m14_grid\M14_GRID_Kaggle.ipynb` |
| M14 downloaded outputs folder (when pulled) | `e:\LIP2SPEECH\kaggle_runs\m14_grid\output\` |

> **Tip:** Add `D:\anaconda3\Scripts` to your Windows `PATH` if you want to run `kaggle` instead of `D:\anaconda3\Scripts\kaggle.exe`.

---

## 2. Running a Notebook on Kaggle GPU (CLI)

### Step 1: Create a dedicated run folder
Keep each notebook in its own folder with its own `kernel-metadata.json` (for example, `e:\LIP2SPEECH\kaggle_runs\m14_grid\`).

### Step 2: Create `kernel-metadata.json`
```json
{
  "id": "alekhya7gangopadhyay/m14-grid-kaggle",
  "title": "M14 GRID Kaggle",
  "code_file": "M14_GRID_Kaggle.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": [
    "jedidiahangekouakou/grid-corpus-dataset-for-training-lipnet",
    "alekhya7gangopadhyay/m10-grid-weights"
  ],
  "competition_sources": [],
  "kernel_sources": []
}
```
- Update `"id"`, `"title"`, `"code_file"`, and `"dataset_sources"` when setting up a different notebook.
- Any dataset listed in `"dataset_sources"` is automatically mounted at `/kaggle/input/<dataset-slug>/` during the run.

### Step 3: Push & Start on Kaggle GPU
Copy your latest `.ipynb` into the run folder, then push:
```powershell
D:\anaconda3\Scripts\kaggle.exe kernels push -p e:\LIP2SPEECH\kaggle_runs\m14_grid
```

### Step 4: Check Run Status
```powershell
D:\anaconda3\Scripts\kaggle.exe kernels status alekhya7gangopadhyay/m14-grid-kaggle
```
Statuses include `QUEUED`, `RUNNING`, `COMPLETE`, and `ERROR`.

### Step 5: Download Outputs & Logs
Once status is `COMPLETE`:
```powershell
D:\anaconda3\Scripts\kaggle.exe kernels output alekhya7gangopadhyay/m14-grid-kaggle -p e:\LIP2SPEECH\kaggle_runs\m14_grid\output
```

### Useful Kernel Commands
- **List your notebooks:**
  ```powershell
  D:\anaconda3\Scripts\kaggle.exe kernels list --mine
  ```
- **Pull an existing notebook from Kaggle:**
  ```powershell
  D:\anaconda3\Scripts\kaggle.exe kernels pull <owner>/<slug> -p <folder> -m
  ```

---

## 3. Running a Notebook Manually via Kaggle Web UI
1. Go to [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook** → **File → Import Notebook** and upload your `.ipynb`.
2. In the right sidebar:
   - Click **+ Add Input** to attach required datasets (e.g. `grid-corpus-dataset-for-training-lipnet`, `m10-grid-weights`).
   - Under **Session options → Accelerator**, select a GPU (e.g. **GPU T4 x2** or **GPU P100**).
3. Click **Save Version → Save & Run All (Commit)** to execute the notebook on Kaggle's GPU in the background.

---

## 4. Accessing Kaggle Datasets
- **Inside a Kaggle GPU notebook:** Add `"owner/dataset-slug"` to `"dataset_sources"` in `kernel-metadata.json` (no local download required).
- **Search public datasets:**
  ```powershell
  D:\anaconda3\Scripts\kaggle.exe datasets list -s "grid lipreading"
  ```
- **List your own datasets:**
  ```powershell
  D:\anaconda3\Scripts\kaggle.exe datasets list --mine
  ```
- **Download a dataset to your PC:**
  ```powershell
  D:\anaconda3\Scripts\kaggle.exe datasets download -d <owner>/<dataset-slug> -p D:\datasets\my_dataset --unzip
  ```
- **Upload a local folder as a Kaggle dataset:**
  ```powershell
  D:\anaconda3\Scripts\kaggle.exe datasets init -p <folder>
  D:\anaconda3\Scripts\kaggle.exe datasets create -p <folder>
  ```
