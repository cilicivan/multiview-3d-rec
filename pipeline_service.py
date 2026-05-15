#!/usr/bin/env python3
# pipeline_service.py
#
# Unified pipeline with three endpoints:
#   POST /depth  — UniK3D batched depth inference
#   POST /model  — MapAnything inference
#   POST /splat  — merge point cloud + export 3DGS PLY
#
# Each endpoint accepts optional query params to forward its output downstream:
#   /depth?model=local&splat=<IP-ADDRESS>:8000   run depth locally, forward to local model, forward to remote splat
#   /depth?model=<IP-ADDRESS>:8000               run depth locally, forward to remote /model (which handles splat)
#   /model?splat=local                         run model locally, forward to local splat
#   /model?splat=<IP-ADDRESS>:8000               run model locally, forward to remote /splat
#
# "local"     — run the next step in-process (no HTTP hop, no NPZ serialization)
# "host:port" — POST to http://host:port/<step>
#
# /depth input:  multipart/form-data images (same as depth_service_batched)
# /model input:  NPZ body with imgs_uint8, depth_z, ray_directions (same shape as depth output)
# /splat input:  NPZ body with pts3d, conf, img_no_norm (same shape as model output)
#
# Run:
#   uvicorn pipeline_service:app --host 0.0.0.0 --port 8000
#
# Curl examples:
#   curl -F "files=@1.jpg" -F "files=@2.jpg" "http://HOST:8000/depth?model=local&splat=local"
#   curl -F "files=@1.jpg" -F "files=@2.jpg" "http://HOST:8000/depth?model=local" --output depth.npz
#   curl --data-binary @depth.npz "http://HOST:8000/model?splat=local"

import asyncio
import functools
import io
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

import httpx
import numpy as np
import open3d as o3d
from PIL import Image

import torch
from fastapi import FastAPI, File, Request, Response, UploadFile
from fastapi.responses import JSONResponse

# ---- config ----
TARGET_SIZE = (1920, 1080)  # (W, H)
#TARGET_SIZE = (1280, 720)  # HD
#TARGET_SIZE = (2560, 1440)
#TARGET_SIZE = (896, 672)
#TARGET_SIZE = (4000, 3000)
UNIK3D_MODEL = "lpiccinelli/unik3d-vitb"
MAP_MODEL_NAME = "facebook/map-anything"
MAP_WORKING_SNAPSHOT = "6f3a25bfbb8fcc799176bb01e9d07dfb49d5416a"
CONF_THRESHOLD = 0.0
VOXEL_SIZE = 0.01
BASE_SCALE = 0.02
OPACITY = 0.98
OUT_DIR = "outputs"
HTTP_TIMEOUT = 600.0

# Hardcoded intrinsics (used when depth_out="intrinsics")
INTRINSICS_K = np.array([
    [1023.0, 0.0, 958.9],
    [0.0, 1009.0, 543.1],
    [0.0, 0.0, 1.0],
], dtype=np.float32)

app = FastAPI(title="pipeline_service")
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.benchmark = True

# Single-worker pool serializes GPU access across concurrent requests.
# CPU-heavy work (splat, NPZ serialization) uses the default asyncio executor.
_inference_pool = ThreadPoolExecutor(max_workers=1)


# ---- lazy model loading ----

_unik3d = None
_map_model = None


def _get_unik3d():
    global _unik3d
    if _unik3d is None:
        from unik3d.models import UniK3D
        _unik3d = UniK3D.from_pretrained(UNIK3D_MODEL).to(device)
        _unik3d.resolution_level = 9
        _unik3d.interpolation_mode = "bilinear"
        _unik3d.eval()
    return _unik3d


def _get_map_model():
    global _map_model
    if _map_model is None:
        from mapanything.models import MapAnything
        _map_model = MapAnything.from_pretrained(MAP_MODEL_NAME, revision=MAP_WORKING_SNAPSHOT).to(device)
        _map_model.eval()
    return _map_model


# ===========================================================================
# /depth internals
# ===========================================================================

def _read_resize_rgb(file_bytes: bytes) -> np.ndarray:
    pil = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    pil = pil.resize(TARGET_SIZE, Image.BILINEAR)
    return np.array(pil, dtype=np.uint8)  # (H,W,3)


def _run_depth_sync(raw_bytes_list: list, depth_out: str = "rays") -> tuple:
    """CPU+GPU depth inference. Called from _run_depth via run_in_executor.
    Returns (imgs_bhwc, depth_np, rays_or_intrinsics, timing) where
    timing = {"unik3d_s": float, "depth_total_s": float}."""
    t0 = time.perf_counter()
    imgs = [_read_resize_rgb(b) for b in raw_bytes_list]
    imgs_bhwc = np.stack(imgs, axis=0)  # (V,H,W,3) uint8

    black = (imgs_bhwc[..., 0] == 0) & (imgs_bhwc[..., 1] == 0) & (imgs_bhwc[..., 2] == 0)
    rgb = torch.from_numpy(imgs_bhwc).permute(0, 3, 1, 2).to(device)  # (V,3,H,W)

    t_infer = time.perf_counter()
    with torch.inference_mode():
        out = _get_unik3d().infer(rgb)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_infer = time.perf_counter() - t_infer

    depth = out["depth"]
    rays = out["rays"]

    if depth.ndim == 4 and depth.shape[1] == 1:
        depth = depth[:, 0]
    if rays.ndim == 4 and rays.shape[1] == 3:
        rays = rays.permute(0, 2, 3, 1).contiguous()

    depth_np = depth.detach().float().cpu().numpy().astype(np.float32)
    rays_np = rays.detach().float().cpu().numpy().astype(np.float32)

    n = np.linalg.norm(rays_np, axis=-1, keepdims=True)
    rays_np = rays_np / np.clip(n, 1e-6, None)
    depth_np[black] = 0.0

    t_total = time.perf_counter() - t0
    timing = {"unik3d_s": round(t_infer, 3), "depth_total_s": round(t_total, 3)}
    print(f"/depth  unik3d={t_infer:.3f}s  total={t_total:.3f}s  depth_out={depth_out}")

    if depth_out == "intrinsics":
        V = imgs_bhwc.shape[0]
        intrinsics = np.repeat(INTRINSICS_K[None], V, axis=0)  # (V,3,3)
        return imgs_bhwc, depth_np, intrinsics, timing
    else:
        return imgs_bhwc, depth_np, rays_np, timing


async def _run_depth(
    files: List[UploadFile],
    depth_out: str = "rays",
) -> tuple:
    """Runs UniK3D on uploaded images.
    Returns (imgs_uint8, depth_z, ray_directions, timing) or (imgs_uint8, depth_z, intrinsics, timing)
    depending on depth_out. All array outputs are numpy arrays."""
    t0 = time.perf_counter()
    # Truly async: read all uploads concurrently without blocking the event loop
    raw_bytes = await asyncio.gather(*[f.read() for f in files])
    print(f"/depth  File upload/reading: {(time.perf_counter()-t0):.3f}s")

    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        _inference_pool, _run_depth_sync, raw_bytes, depth_out
    )


# ===========================================================================
# /model internals
# ===========================================================================

def _run_model(
    imgs: np.ndarray,
    depth_z: np.ndarray,
    ray_directions: Optional[np.ndarray] = None,
    intrinsics: Optional[np.ndarray] = None,
) -> tuple:
    """Runs MapAnything on depth arrays.
    Returns (pts3d, conf, img_no_norm, camera_poses, intrinsics, timing) as numpy arrays + timing dict.
    timing = {"mapanything_s": float, "model_total_s": float}."""
    from mapanything.utils.image import preprocess_inputs

    t0 = time.perf_counter()

    views = []
    for i in range(imgs.shape[0]):
        v = {
            "img": torch.from_numpy(imgs[i]),
            "depth_z": torch.from_numpy(depth_z[i]),
        }
        if ray_directions is not None:
            v["ray_directions"] = torch.from_numpy(ray_directions[i])
        elif intrinsics is not None:
            v["intrinsics"] = torch.from_numpy(intrinsics[i])
        views.append(v)

    processed = preprocess_inputs(views)

    t_infer = time.perf_counter()
    with torch.inference_mode():
        out_views = _get_map_model().infer(processed, memory_efficient_inference=False, apply_confidence_mask=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_infer = time.perf_counter() - t_infer

    # upscale intrinsics to original input resolution
    for i, ov in enumerate(out_views):
        intr = ov["intrinsics"][0].detach().clone()
        H_in, W_in = int(imgs[i].shape[0]), int(imgs[i].shape[1])
        ino = ov["img_no_norm"][0]
        H_m, W_m = (int(ino.shape[1]), int(ino.shape[2])) if ino.shape[0] == 3 else (int(ino.shape[0]), int(ino.shape[1]))
        intr[0, 0] *= W_in / W_m
        intr[1, 1] *= H_in / H_m
        intr[0, 2] *= W_in / W_m
        intr[1, 2] *= H_in / H_m
        ov["intrinsics"] = intr
        ov["camera_poses"] = ov["camera_poses"][0].detach().clone()

    pts3d = np.stack([v["pts3d"].detach().cpu().numpy() for v in out_views])
    conf = np.stack([v["conf"].detach().cpu().numpy() for v in out_views])
    img_no_norm = np.stack([v["img_no_norm"].detach().cpu().numpy() for v in out_views])
    camera_poses = np.stack([v["camera_poses"].detach().cpu().numpy() if isinstance(v["camera_poses"], torch.Tensor)
                              else v["camera_poses"] for v in out_views])
    intrinsics_out = np.stack([v["intrinsics"].detach().cpu().numpy() if isinstance(v["intrinsics"], torch.Tensor)
                                else v["intrinsics"] for v in out_views])

    t_total = time.perf_counter() - t0
    timing = {"mapanything_s": round(t_infer, 3), "model_total_s": round(t_total, 3)}
    print(f"/model  mapanything={t_infer:.3f}s  total={t_total:.3f}s")
    return pts3d, conf, img_no_norm, camera_poses, intrinsics_out, timing


# ===========================================================================
# /splat internals
# ===========================================================================

def _logit(x: np.ndarray, eps=1e-6):
    x = np.clip(x, eps, 1.0 - eps)
    return np.log(x / (1.0 - x))


def _run_splat(
    pts3d: np.ndarray,
    conf: np.ndarray,
    img_no_norm: np.ndarray,
) -> dict:
    """Merges point cloud and exports 3DGS PLY. Returns timing dict."""
    t0 = time.perf_counter()

    all_xyz, all_rgb = [], []
    for i in range(pts3d.shape[0]):
        p = pts3d[i, 0].reshape(-1, 3)
        c = conf[i, 0].reshape(-1)
        im = img_no_norm[i, 0]
        if im.ndim == 3 and im.shape[0] == 3:
            im = np.transpose(im, (1, 2, 0))
        col = im.reshape(-1, 3).astype(np.float32)
        if col.max() > 1.5:
            col /= 255.0
        valid = np.isfinite(p).all(axis=1) & (c > CONF_THRESHOLD)
        all_xyz.append(p[valid].astype(np.float64))
        all_rgb.append(np.clip(col[valid], 0.0, 1.0).astype(np.float64))

    xyz = np.concatenate(all_xyz)
    rgb = np.concatenate(all_rgb)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    if VOXEL_SIZE > 0:
        pcd = pcd.voxel_down_sample(float(VOXEL_SIZE))
    t_merge = time.perf_counter() - t0

    # export 3DGS PLY
    t1 = time.perf_counter()
    xyz = np.asarray(pcd.points, dtype=np.float32)
    rgb = np.clip(np.asarray(pcd.colors, dtype=np.float32), 0.0, 1.0)
    C0 = 0.282095
    f_dc = (rgb - 0.5) / C0
    op = _logit(np.full((xyz.shape[0], 1), float(OPACITY), dtype=np.float32))
    sc = np.log(np.clip(np.full((xyz.shape[0], 3), float(BASE_SCALE), dtype=np.float32), 1e-8, None))
    rot = np.zeros((xyz.shape[0], 4), dtype=np.float32)
    rot[:, 0] = 1.0
    f_rest = np.zeros((xyz.shape[0], 45), dtype=np.float32)

    header = [
        "ply", "format binary_little_endian 1.0",
        f"element vertex {xyz.shape[0]}",
        "property float x", "property float y", "property float z",
        "property float scale_0", "property float scale_1", "property float scale_2",
        "property float rot_0", "property float rot_1", "property float rot_2", "property float rot_3",
        "property float opacity",
        "property float f_dc_0", "property float f_dc_1", "property float f_dc_2",
        *[f"property float f_rest_{i}" for i in range(45)],
        "end_header\n",
    ]

    out_ply = os.path.join(OUT_DIR, "splats_3dgs.ply")
    os.makedirs(OUT_DIR, exist_ok=True)
    pack_fmt = "<" + "f" * 59
    with open(out_ply, "wb") as f:
        f.write(("\n".join(header)).encode("ascii"))
        for i in range(xyz.shape[0]):
            f.write(struct.pack(pack_fmt,
                                *xyz[i].tolist(), *sc[i].tolist(), *rot[i].tolist(),
                                float(op[i, 0]), *f_dc[i].tolist(), *f_rest[i].tolist()))
    t_splat = time.perf_counter() - t1

    t_total = time.perf_counter() - t0
    print(f"/splat  merge={t_merge:.3f}s  export={t_splat:.3f}s  total={t_total:.3f}s  points={len(pcd.points)}")

    return {
        "points": int(len(pcd.points)),
        "wrote": {"splats_3dgs": out_ply},
        "timing": {
            "merge_s": round(t_merge, 3),
            "export_s": round(t_splat, 3),
            "splat_total_s": round(t_total, 3),
        },
    }


# ===========================================================================
# forwarding helpers  (NPZ packing lives here, not in _run_* functions)
# ===========================================================================

async def _forward_to_model(
    imgs: np.ndarray,
    depth_z: np.ndarray,
    rays_or_intrinsics: np.ndarray,
    depth_out: str,
    model: str,
    splat: Optional[str],
    depth_timing: Optional[dict] = None,
) -> Response:
    """Forward depth output to /model — local (arrays, no NPZ) or remote (serialized NPZ).
    depth_timing is propagated forward and merged into the final timing dict."""
    loop = asyncio.get_running_loop()
    depth_timing = depth_timing or {}

    if model == "local":
        ray_directions = rays_or_intrinsics if depth_out != "intrinsics" else None
        intrinsics = rays_or_intrinsics if depth_out == "intrinsics" else None
        fn = functools.partial(_run_model, imgs, depth_z, ray_directions=ray_directions, intrinsics=intrinsics)
        pts3d, conf, img_no_norm, camera_poses, intrinsics_out, model_timing = await loop.run_in_executor(_inference_pool, fn)

        if splat:
            upstream = {**depth_timing, "upload_depth_to_model_s": 0.0, **model_timing}
            return await _forward_to_splat(pts3d, conf, img_no_norm, splat, upstream)

        def _pack_model():
            buf = io.BytesIO()
            np.savez_compressed(buf, pts3d=pts3d, conf=conf, img_no_norm=img_no_norm,
                                camera_poses=camera_poses, intrinsics=intrinsics_out)
            return buf.getvalue()
        npz_bytes = await loop.run_in_executor(None, _pack_model)
        print(f"/model  payload={len(npz_bytes)/1024/1024:.1f}MB")
        return Response(npz_bytes, media_type="application/octet-stream")

    # remote: pack NPZ then POST, measure total transfer time
    t0 = time.perf_counter()
    def _pack_depth():
        buf = io.BytesIO()
        if depth_out == "intrinsics":
            np.savez(buf, imgs_uint8=imgs, depth_z=depth_z, intrinsics=rays_or_intrinsics)
        else:
            np.savez(buf, imgs_uint8=imgs, depth_z=depth_z, ray_directions=rays_or_intrinsics)
        return buf.getvalue()
    npz_bytes = await loop.run_in_executor(None, _pack_depth)
    print(f"/depth  npz payload={len(npz_bytes)/1024/1024:.1f}MB  time={(time.perf_counter()-t0):.3f}s  forwarding to {model}")
    url = f"http://{model}/model"
    params = {"splat": splat} if splat else {}
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        r = await client.post(url, content=npz_bytes, params=params)
    t_upload = round(time.perf_counter() - t0, 3)

    # If splat was chained, remote /model returns JSON with model+splat timing; inject depth timing
    if splat:
        result = r.json()
        result["timing"] = {**depth_timing, **result.get("timing", {})}
        return JSONResponse(result, status_code=r.status_code)

    # No splat — remote /model returns NPZ, pass through as-is
    return Response(r.content, media_type=r.headers.get("content-type", "application/octet-stream"),
                    status_code=r.status_code)


async def _forward_to_splat(
    pts3d: np.ndarray,
    conf: np.ndarray,
    img_no_norm: np.ndarray,
    splat: str,
    upstream_timing: Optional[dict] = None,
) -> Response:
    """Forward model output to /splat — local (arrays, no NPZ) or remote (serialized NPZ).
    upstream_timing is merged into the final timing dict; upload time is added here."""
    loop = asyncio.get_running_loop()
    upstream_timing = upstream_timing or {}

    if splat == "local":
        result = await loop.run_in_executor(None, _run_splat, pts3d, conf, img_no_norm)
        result["timing"] = {**upstream_timing, "upload_model_to_splat_s": 0.0, **result["timing"]}
        return JSONResponse(result)

    # remote: pack NPZ then POST, measure total transfer time
    t0 = time.perf_counter()
    def _pack_splat():
        buf = io.BytesIO()
        np.savez(buf, pts3d=pts3d, conf=conf, img_no_norm=img_no_norm)
        return buf.getvalue()
    npz_bytes = await loop.run_in_executor(None, _pack_splat)
    print(f"/model  npz payload={len(npz_bytes)/1024/1024:.1f}MB  time={(time.perf_counter()-t0):.3f}s  forwarding to {splat}")
    url = f"http://{splat}/splat"
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        r = await client.post(url, content=npz_bytes)
    t_upload = round(time.perf_counter() - t0, 3)

    result = r.json()
    result["timing"] = {**upstream_timing, **result.get("timing", {})}
    return JSONResponse(result, status_code=r.status_code)


# ===========================================================================
# endpoints
# ===========================================================================

@app.post("/depth")
async def depth(
    files: List[UploadFile] = File(...),
    model: Optional[str] = None,
    splat: Optional[str] = None,
    depth_out: str = "rays",
):
    """
    Input:  multipart images
    Output: NPZ (depth_z, imgs_uint8, ray_directions|intrinsics) — or forwards downstream

    ?depth_out=rays         include ray_directions in NPZ (default)
    ?depth_out=intrinsics   include hardcoded intrinsics K in NPZ instead
    ?model=local            run MapAnything in-process after depth (no NPZ serialization)
    ?model=host:port        POST depth NPZ to http://host:port/model
    ?model=local&splat=...  chain all three steps
    """
    imgs, depth_z, rays_or_intrinsics, depth_timing = await _run_depth(files, depth_out=depth_out)

    if model:
        return await _forward_to_model(imgs, depth_z, rays_or_intrinsics, depth_out, model, splat, depth_timing)

    loop = asyncio.get_running_loop()
    def _pack():
        buf = io.BytesIO()
        if depth_out == "intrinsics":
            np.savez(buf, imgs_uint8=imgs, depth_z=depth_z, intrinsics=rays_or_intrinsics)
        else:
            np.savez(buf, imgs_uint8=imgs, depth_z=depth_z, ray_directions=rays_or_intrinsics)
        return buf.getvalue()
    npz_bytes = await loop.run_in_executor(None, _pack)
    print(f"/depth  npz payload={len(npz_bytes)/1024/1024:.1f}MB")
    return Response(npz_bytes, media_type="application/octet-stream")


@app.post("/model")
async def model_endpoint(
    req: Request,
    splat: Optional[str] = None,
):
    """
    Input:  NPZ body (imgs_uint8, depth_z, ray_directions | intrinsics)
    Output: NPZ (pts3d, conf, img_no_norm, camera_poses, intrinsics) — or forwards downstream

    ?splat=local       run splat in-process after model (no NPZ serialization)
    ?splat=host:port   POST model NPZ to http://host:port/splat
    """
    t0 = time.perf_counter()
    npz_bytes = await req.body()
    t_upload = time.perf_counter() - t0
    print(f"/model  Req body await: {t_upload:.3f}s")

    loop = asyncio.get_running_loop()
    npz = np.load(io.BytesIO(npz_bytes))
    imgs = npz["imgs_uint8"]
    depth_z = npz["depth_z"]
    ray_directions = npz["ray_directions"] if "ray_directions" in npz else None
    intrinsics = npz["intrinsics"] if "intrinsics" in npz else None

    fn = functools.partial(_run_model, imgs, depth_z, ray_directions=ray_directions, intrinsics=intrinsics)
    pts3d, conf, img_no_norm, camera_poses, intrinsics_out, model_timing = await loop.run_in_executor(_inference_pool, fn)

    if splat:
        # upload_depth_to_model_s: how long it took THIS node to receive the depth payload
        upstream = {"upload_depth_to_model_s": round(t_upload, 3), **model_timing}
        return await _forward_to_splat(pts3d, conf, img_no_norm, splat, upstream)

    def _pack():
        buf = io.BytesIO()
        np.savez_compressed(buf, pts3d=pts3d, conf=conf, img_no_norm=img_no_norm,
                            camera_poses=camera_poses, intrinsics=intrinsics_out)
        return buf.getvalue()
    npz_out = await loop.run_in_executor(None, _pack)
    print(f"/model  payload={len(npz_out)/1024/1024:.1f}MB")
    return Response(npz_out, media_type="application/octet-stream")


@app.post("/splat")
async def splat_endpoint(req: Request):
    """
    Input:  NPZ body (pts3d, conf, img_no_norm)
    Output: JSON with point count, timings, and path to written PLY
    """
    t0 = time.perf_counter()
    npz_bytes = await req.body()
    t_upload = time.perf_counter() - t0
    print(f"/splat  Req body await: {t_upload:.3f}s")

    loop = asyncio.get_running_loop()
    npz = np.load(io.BytesIO(npz_bytes))
    result = await loop.run_in_executor(None, _run_splat, npz["pts3d"], npz["conf"], npz["img_no_norm"])
    result["timing"]["upload_model_to_splat_s"] = round(t_upload, 3)
    return JSONResponse(result)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
