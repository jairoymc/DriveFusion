# DriveFusion

Waymo multi-sensor fusion and localization experiments.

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

**Conda prefix env:**

```bash
conda activate /full/path/to/DriveFusion/.venv
```

**Shell venv:**

```bash
source .venv/bin/activate
```

Confirm:

```bash
python --version   # Python 3.11.x
which python       # should point inside .venv
```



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
