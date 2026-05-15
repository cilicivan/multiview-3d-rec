# multiview-3d-rec

> This work is part of the **DIGIPHY** project (*XR Communication and Interaction Through a Dynamically Updated Digital Twin of a Smart Space*), funded by the European Union – NextGenerationEU, grant number NPOO.C3.2.R3-I1.04.0070.

Prototype implementation of a modular multi-view 3D reconstruction pipeline for the paper:

**Cost-Aware Scheduling under Latency Constraints for Multi-View 3D Reconstruction Across the Edge–Cloud Continuum**

The pipeline consists of three stages:
1. **Depth estimation** — per-view monocular depth prediction using [UniK3D](https://github.com/lpiccinelli-eth/UniK3D)
2. **Multi-view fusion** — feed-forward 3D reconstruction using [MapAnything](https://github.com/facebookresearch/map-anything)
3. **Merging and splatting** — point cloud merging, voxel downsampling, and export in [3D Gaussian Splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) PLY format

Each stage can run locally or be forwarded to a remote host via HTTP, enabling flexible edge–cloud deployment configurations (E–E–E, E–E–C, E–C–C, C–C–C) without modifying the pipeline logic.

---

## Setup

### Conda environment

```bash
conda env create -f environment.yml
conda activate mvr
```

### Install submodules

```bash
git submodule update --init --recursive
pip install -e UniK3D/
pip install -e map-anything/
```

> **Important:** Before installing UniK3D, edit `UniK3D/pyproject.toml` and change:
> ```
> requires-python = ">=3.11.0"
> ```
> to:
> ```
> requires-python = ">=3.10.0"
> ```
> MapAnything requires Python 3.10 and the environment is pinned to 3.10.

---

## Running the service

Start the service on each node that will participate in the pipeline:

```bash
uvicorn pipeline_service:app --host 0.0.0.0 --port 8000
```

Models are loaded lazily on first use. The depth and fusion stages require a CUDA-capable GPU; the splatting stage is CPU/memory bound.

---

## API

The service exposes three endpoints. Each accepts optional query parameters to chain execution to the next stage, either in-process (`local`) or on a remote host (`host:port`).

### `POST /depth`

Accepts a batch of images as `multipart/form-data` and runs UniK3D depth inference.

| Parameter | Values | Description |
|-----------|--------|-------------|
| `depth_out` | `rays` (default), `intrinsics` | Output geometric info: per-pixel ray directions from UniK3D, or hardcoded camera intrinsics |
| `model` | `local`, `host:port` | Where to run the fusion stage. Omit to return depth NPZ directly |
| `splat` | `local`, `host:port` | Where to run the splatting stage. Only used when `model` is also set |

**Output (when no `model` param):** NPZ with `imgs_uint8`, `depth_z`, and `ray_directions` or `intrinsics`.

### `POST /model`

Accepts an NPZ body (output of `/depth`) and runs MapAnything multi-view fusion.

| Parameter | Values | Description |
|-----------|--------|-------------|
| `splat` | `local`, `host:port` | Where to run the splatting stage. Omit to return model NPZ directly |

**Input NPZ keys:** `imgs_uint8`, `depth_z`, and either `ray_directions` or `intrinsics`.

**Output (when no `splat` param):** NPZ with `pts3d`, `conf`, `img_no_norm`, `camera_poses`, `intrinsics`.

### `POST /splat`

Accepts an NPZ body (output of `/model`) and produces a 3DGS PLY file.

No query parameters. Merges point clouds from all views, applies voxel downsampling, and writes `outputs/splats_3dgs.ply`.

**Output:** JSON with point count, output file path, and per-stage timing.

---

## Deployment examples

All three stages on one host:
```
POST /depth?model=local&splat=local
```

Depth and fusion on edge, splatting on cloud:
```
POST /depth?model=local&splat=10.0.0.2:8000
```

Depth on edge, fusion and splatting on cloud:
```
POST /depth?model=10.0.0.2:8000&splat=local
```

Fusion stage only, forwarding splat to another host:
```
POST /model?splat=10.0.0.3:8000
```

---

## Client

Place input images (JPG, PNG, etc.) in a directory and run:

```bash
python3 client.py [options]
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--pipeline-url` | `http://<IP-ADDRESS>:8000/depth` | URL of the `/depth` endpoint on the first node |
| `--model-host` | `local` | `model` query param forwarded to the service (`local` or `host:port`) |
| `--splat-host` | `local` | `splat` query param forwarded to the service (`local` or `host:port`) |
| `--input-dir` | `inputs/full-hd` | Directory containing input images |
| `--csv` | `timings.csv` | CSV file to append per-request timing measurements |

The client appends a row to the CSV for every request with the following timing columns:

| Column | Description |
|--------|-------------|
| `unik3d_s` | UniK3D inference time |
| `depth_total_s` | Total time for the depth stage |
| `upload_depth_to_model_s` | Transfer time between depth and fusion nodes |
| `mapanything_s` | MapAnything inference time |
| `model_total_s` | Total time for the fusion stage |
| `upload_model_to_splat_s` | Transfer time between fusion and splatting nodes |
| `merge_s` | Point cloud merge and downsampling time |
| `export_s` | 3DGS PLY export time |
| `splat_total_s` | Total time for the splatting stage |
| `overall_s` | End-to-end request time measured by the client |

### Batch testing script

`client_script.sh` launches multiple concurrent client instances to stress-test the service or collect repeated measurements. Edit the script to set `--pipeline-url`, `--model-host`, `--splat-host`, `NUM_INSTANCES`, and `INPUT_DIR`. Logs are written to `logs/log_<i>.txt`.

---

## Service internals

- **GPU serialization:** Depth and fusion inference share a single-worker thread pool (`_inference_pool`) to serialize GPU access and avoid contention under concurrent requests.
- **CPU offload:** NPZ serialization, point cloud export, and other CPU-heavy operations run on the default asyncio executor separately from GPU work.
- **Lazy model loading:** UniK3D and MapAnything are loaded on first request, not at startup.
- **Timing propagation:** Each stage records fine-grained timing and passes it downstream; the final JSON response from a chained request always contains the complete timing breakdown across all stages and transfers.

### Configurable constants (top of `pipeline_service.py`)

| Constant | Default | Description |
|----------|---------|-------------|
| `TARGET_SIZE` | `(1920, 1080)` | Images are resized to this (W, H) before inference |
| `UNIK3D_MODEL` | `lpiccinelli/unik3d-vitb` | HuggingFace model ID for UniK3D |
| `MAP_MODEL_NAME` | `facebook/map-anything` | HuggingFace model ID for MapAnything |
| `CONF_THRESHOLD` | `0.0` | Minimum confidence to include a point in the output cloud |
| `VOXEL_SIZE` | `0.01` | Voxel size for Open3D downsampling (meters); set to 0 to skip |
| `BASE_SCALE` | `0.02` | Initial Gaussian scale for 3DGS export |
| `OPACITY` | `0.98` | Initial Gaussian opacity for 3DGS export |
| `OUT_DIR` | `outputs` | Directory where the PLY file is written |
| `HTTP_TIMEOUT` | `600.0` | Timeout (seconds) for inter-node HTTP requests |

---

## Hardware used in the paper

| Node | Hardware |
|------|----------|
| Edge | NVIDIA AGX Orin |
| Cloud | VM — 16 CPU cores, 120 GB RAM, NVIDIA A100 40 GB |

Input images are Full HD JPEGs. For a batch of 4 images (2.6 MB input):
- Depth stage output (depth NPZ): ~55.4 MB
- Fusion stage output (model NPZ): ~16.3 MB

---

## Citation

If you use this code, please cite:

// place for citation
