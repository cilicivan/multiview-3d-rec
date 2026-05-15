#!/usr/bin/env python3
import csv
import glob
import os
import time
import argparse

import requests

# Defaults (used if no args provided)
DEFAULT_PIPELINE_URL = "http://<IP-ADDRESS>:8000/depth"
DEFAULT_MODEL_HOST = "local"
DEFAULT_SPLAT_HOST = "local"

DEPTH_OUT = "intrinsics"  # or rays
TARGET_SIZE = (1280, 720)  # HD


def load_inputs(inputs_dir="inputs"):
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    paths = []
    for e in exts:
        paths += glob.glob(os.path.join(inputs_dir, e))
    return sorted(paths)


def parse_args():
    parser = argparse.ArgumentParser(description="Send images to pipeline")

    parser.add_argument(
        "--pipeline-url",
        default=DEFAULT_PIPELINE_URL,
        help="Pipeline URL"
    )
    parser.add_argument(
        "--model-host",
        default=DEFAULT_MODEL_HOST,
        help="Model host"
    )
    parser.add_argument(
        "--splat-host",
        default=DEFAULT_SPLAT_HOST,
        help="Splat host"
    )
    parser.add_argument(
        "--csv",
        default="timings.csv",
        help="CSV file to append timings to (default: timings.csv)"
    )
    parser.add_argument(
        "--input-dir",
        default="inputs/full-hd",
        help="Directory containing input images (default: inputs/full-hd)"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    pipeline_url = args.pipeline_url
    model_host = args.model_host
    splat_host = args.splat_host
    csv_file = args.csv
    input_dir = args.input_dir

    t0 = time.perf_counter()

    paths = load_inputs(input_dir)
    if not paths:
        raise SystemExit("No images in inputs/")

    files = [
        ("files", (os.path.basename(p), open(p, "rb"), "application/octet-stream"))
        for p in paths
    ]

    total_mb = sum(os.path.getsize(p) for p in paths) / 1024 / 1024
    print(f"Sending {len(paths)} images ({total_mb:.1f} MB)")
    print(f"Destination URL: {pipeline_url}?depth_out={DEPTH_OUT}&model={model_host}&splat={splat_host}")

    t_req = time.perf_counter()
    r = requests.post(
        pipeline_url,
        files=files,
        params={"depth_out": DEPTH_OUT, "model": model_host, "splat": splat_host},
        timeout=60000,
    )
    r.raise_for_status()
    t_req = time.perf_counter() - t_req

    result = r.json()
    print(result)
    print(f"Request time: {t_req:.3f}s")
    print(f"Total client time: {time.perf_counter() - t0:.3f}s")

    _append_csv(result, t_req, csv_file)


CSV_COLUMNS = [
    "unik3d_s", "depth_total_s", "upload_depth_to_model_s",
    "mapanything_s", "model_total_s", "upload_model_to_splat_s",
    "merge_s", "export_s", "splat_total_s", "overall_s",
]


def _append_csv(result: dict, request_time: float, csv_file: str):
    timing = result.get("timing", {})
    row = {col: timing.get(col, "") for col in CSV_COLUMNS}
    row["overall_s"] = round(request_time, 3)

    write_header = not os.path.exists(csv_file)
    with open(csv_file, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    print(f"Timings appended to {csv_file}")


if __name__ == "__main__":
    main()