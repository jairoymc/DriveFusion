# DriveFusion

The goal of DriveFusion is to gain hands-on experience with autonomous driving data and modern deep learning architectures, focusing on **3D perception, multimodal BEV fusion, spatiotemporal modeling, foundation models, tracking, and motion forecasting**, using the [Waymo Open Dataset](https://waymo.com/open/) (v2 Parquet components).

The project aims to progressively develop a multimodal, multitask, spatiotemporal perception system that combines camera and LiDAR observations into a shared learned representation of the driving environment.

## Development Roadmap

| Phase | Architecture | Objective |
|---|---|---|
| 0 | Data Pipeline and Geometry | Sensor loading, calibration, synchronization, motion compensation, and visualization |
| 1 | CenterPoint-Pillar | Train a LiDAR-only 3D object detector using learned pillar features, a BEV CNN backbone, and a center-based detection head for bounding box and velocity estimation |
| 2 | DINOv2 + Lift-Splat-Shoot + CenterPoint Head | Leverage a pretrained visual foundation model and train a camera-only BEV detector |
| 3 | BEVFusion | Train a multimodal fusion network and fine-tune the LiDAR and camera encoders to produce a unified spatial BEV representation |
| 4 | Temporal BEV Transformer | Train a temporal attention module to aggregate historical multimodal BEV features through ego-motion alignment and temporal modeling |
| 5 | Multitask Perception | Extend the shared spatiotemporal representation with occupancy prediction and semantic segmentation heads alongside 3D detection and velocity estimation |
| 6 | Multi-Object Tracking + Motion Transformer | Associate detections across frames, estimate object state histories, and train a motion forecasting model to predict multiple possible future trajectories |

### Full architecture and training plan

Diagram of the target stack (inputs → BEV branches → fusion → temporal transformer → task heads) and what is trainable in **Phase 1** (CenterPoint-Pillar) vs. later phases. Blue/green = trainable by phase; grey = frozen pretrained (e.g. DINOv2).

![DriveFusion full architecture and training plan](docs/images/architecture-training-plan.jpg)

## Current Status

The repository currently focuses on **Phase 0: data loading, sensor geometry, motion compensation, temporal indexing, and Matplotlib visualization** of ground-truth labels and sensor observations.

The next milestone is to establish a PyTorch training pipeline and train a LiDAR-only 3D object detector before progressively introducing camera features, multimodal fusion, and temporal modeling.

Each phase will be independently trained and evaluated where applicable, enabling systematic comparisons of detection accuracy, temporal consistency, computational efficiency, and the contribution of individual architectural components.
Development uses AI coding assistants where helpful; every change is **reviewed, run, and understood** before it is kept—treating generated code as a draft, not a black box.

## Layout

```text
DriveFusion/
  src/
    datasets/             # WaymoDataset, Frame types (import datasets.*)
    geometry/             # boxes, camera projection, lidar deskew (import geometry.*)
    visualization/        # plotting helpers (import visualization.*)
  notebooks/
    visualization.ipynb   # GT overlays, range images, BEV
  docs/
    images/               # architecture / roadmap figures
  tests/
  data/raw/               # per-component parquets (gitignored)
  .venv/                  # local env (gitignored)
```

Editable install (`pip install -e .`) puts `src/` on the path so notebooks use `from datasets.waymo import WaymoDataset` (see `pyproject.toml` → `[tool.pytest.ini_options] pythonpath`).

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

Core deps are declared in `pyproject.toml` (numpy, pyarrow, pillow, matplotlib, scipy, imageio, …). With the env activated:

```bash
pip install --upgrade pip
pip install -e ".[test]"
```

**Notebook / optional extras** (not all in `pyproject.toml` yet):

```bash
pip install torch torchvision
pip install "opencv-python>=4.8,<5"
pip install rerun-sdk pyyaml tqdm jupyter ipykernel open3d
```

Use `opencv-python` **4.x** (wheels). Unpinned `opencv-python` on some platforms may build OpenCV 5 from source and take a long time.

### 4. Tests

```bash
pytest
```

Smoke tests run without full Waymo data; integration tests skip if `data/raw/` sample segments are missing.

## Data

Waymo v2 **component parquets** live under `data/raw/` (gitignored). Each component is a folder; one file per segment:

```text
data/raw/
  camera_image/{segment_id}.parquet
  camera_box/
  camera_calibration/
  lidar/
  lidar_calibration/
  lidar_pose/
  lidar_box/
  vehicle_pose/
  …
```

Download from GCS separately ([Waymo Open Dataset](https://waymo.com/open/download/)).

Point the loader at the raw root:

```python
from pathlib import Path
from datasets.waymo import WaymoDataset

dataset = WaymoDataset(Path("data/raw"))
segment_id = dataset.get_segment_ids()[0]
ts = dataset.get_timestamps(segment_id)[0]
```



## `WaymoDataset`

`datasets.waymo.WaymoDataset` reads filtered rows from the parquets above.


| Area          | Methods                                                                                                               |
| ------------- | --------------------------------------------------------------------------------------------------------------------- |
| Index         | `get_segment_ids`, `get_timestamps`                                                                                   |
| Camera        | `get_camera_image`, `get_camera_calibration`, `get_2d_labels` / `get_2d_boxes`                                        |
| LiDAR         | `get_lidar_range_image`, `get_lidar_calibration`, `get_lidar_pose_range_image`                                        |
| Labels / pose | `get_3d_labels` / `get_3d_boxes` (boxes in **vehicle** frame; `velocities` in **global** ENU m/s), `get_vehicle_pose` |
| Temporal      | `get_sequence` — backward stride from an end timestamp, returned **oldest → newest**                                  |


**Caching:** `WaymoDataset(root, max_segments=2)` keeps up to `max_segments` segments in memory. Per segment, the loader caches frame timestamps, full tables for calibrations, `vehicle_pose`, `camera_box`, and `lidar_box`, and serves them via in-memory filters. **Camera images** and **lidar range** data still use per-call parquet reads (heavy payloads).

**`Frame`:** `datasets.frame.Frame` is the unified per-timestamp container (`CameraFrame`, `LidarFrame`, 3D GT). `get_frame` / `get_sequence` are the intended API; per-sensor frame assembly is still being wired—notebooks today call the granular getters above plus `visualization.*`.

## Visualization

Use `visualization` for matplotlib figures (see `notebooks/visualization.ipynb`):

- **Camera:** `plot_camera_grid_2d_and_3d_boxes` — 2D `camera_box` vs projected 3D `lidar_box` mosaic
- **LiDAR:** `plot_range_image`, `plot_range_depth`, `plot_gt_lidar_3d_and_bev` (deskewed TOP cloud + GT wireframes + BEV)

Geometry helpers live under `geometry/` (3D box wireframes, pinhole projection, range-image → XYZ, motion compensation).

## Git

Commit `src/`, `tests/`, `notebooks/`, `docs/`, `pyproject.toml`, and this README. Do **not** commit `.venv/`, `data/`, `__pycache__/`, or `.pytest_cache/`.