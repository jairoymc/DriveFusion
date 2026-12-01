# DriveFusion

Waymo multi-sensor fusion and localization experiments.

The goal of DriveFusion is to gain hands-on experience with autonomous driving datasets, sensor modalities, and state-of-the-art perception and prediction methods by building an end-to-end camera-LiDAR perception pipeline using the Waymo Open Dataset. The project focuses on 3D object detection, multimodal BEV fusion, temporal transformers, multi-object tracking, and motion forecasting, with an emphasis on understanding the underlying algorithms, system architecture, and practical deployment challenges.

## Layout

```text
DriveFusion/
  src/
    drivefusion/          # Python package (import drivefusion.*)
  data/raw/               # parquets & videos (gitignored)
  .venv/                  # local env (gitignored)
```

## Environment (Python 3.11)

The project uses a **local environment at** `.venv/` (not committed).

If you **renamed or moved the repo folder**, delete `.venv` and recreate it. Conda prefix envs bake in the old absolute path (`waymo-localization` → broken `encodings` after rename).

### 1. Create `.venv`

**Conda (recommended on macOS if** `python3.11` **is not on your PATH):**

```bash
cd DriveFusion
conda create -y -p "$PWD/.venv" python=3.11 pip
```

**Or** with the standard library venv (only if `python3.11` is installed):

```bash
cd DriveFusion
python3.11 -m venv .venv
```



### 2. Activate

This repo’s `.venv` is a **conda prefix env** (`conda create -p .venv ...`). Use **only**:

```bash
cd ~/waymo/DriveFusion
conda activate "$PWD/.venv"
```

Do **not** use `source .venv/bin/activate` on the same machine as conda `(base)` — `which python` can stay on `/opt/anaconda3` (3.12) even though the prompt says `(.venv)`.

Confirm:

```bash
python --version   # Python 3.11.x
which python       # .../DriveFusion/.venv/bin/python
```



#### If the prompt is stuck on `(.venv)` after `conda deactivate`

`conda deactivate` only exits **conda** layers `(base)`, not a prior `source .venv/bin/activate`. Run:

```bash
deactivate          # repeat until the (.venv) prefix is gone (may need 2–3 times)
conda activate "$PWD/.venv"
```

Or open a **new terminal** tab and run only `conda activate "$PWD/.venv"` (never `source`).

If you used `python3.11 -m venv .venv` instead of conda, then use `source .venv/bin/activate` / `deactivate` and skip conda for that env.

### 3. Install dependencies

With the env activated:

```bash
pip install --upgrade pip
pip install -e .
pip install torch torchvision
pip install scipy "opencv-python>=4.8,<5" matplotlib
pip install rerun-sdk pyyaml tqdm pytest
pip install jupyter ipykernel open3d
```

Use `opencv-python` **4.x** (wheels). Unpinned `opencv-python` on some platforms may build OpenCV 5 from source and take a long time.

## Data

Waymo parquet segments and derived videos live under `data/raw/` (gitignored). Download from GCS separately.

## Git

Commit `src/`, `pyproject.toml`, and this README. Do **not** commit `.venv/`, `data/`, or `__pycache__/`.
