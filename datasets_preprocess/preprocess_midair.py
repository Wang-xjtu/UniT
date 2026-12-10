# Licensed under the license in the root directory of this source tree.

"""Prepare Mid-Air training RGB, camera-z depth and calibration.

Output is <environment>/<condition>/<trajectory>/{img,depth,cam}.
Depth PNGs encode float16 meters; camera NPZ files store camera-to-world pose.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image

from datasets_preprocess.common import prepare_output


def quat_to_R_wxyz(q):
    """Convert the source w/x/y/z body attitude to a rotation matrix."""
    w, x, y, z = map(float, q)
    n = np.sqrt(w * w + x * x + y * y + z * z) + 1e-12
    w, x, y, z = w / n, x / n, y / n, z / n

    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    return R


def body_to_world(p_w, q_wxyz):
    """Assemble body-to-world pose in the source NED world coordinates."""
    p_w = np.asarray(p_w, dtype=np.float64).reshape(3)
    q = np.asarray(q_wxyz, dtype=np.float64).reshape(4)

    R_wb = quat_to_R_wxyz(q)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_wb
    T[:3, 3] = p_w
    return T


def range_to_z_depth(depth_range):
    H, W = depth_range.shape
    f = W / 2.0  # Mid-Air: f = W/2 = H/2 (square)
    cx, cy = W / 2.0, H / 2.0

    u = np.arange(W, dtype=np.float32)[None, :]  # (1, W)
    v = np.arange(H, dtype=np.float32)[:, None]  # (H, 1)

    ray_norm = np.sqrt((u - cx) ** 2 + (v - cy) ** 2 + f**2)  # (H, W)
    zdepth = depth_range * (f / ray_norm)
    return zdepth


def camera_to_world(T_wb):
    """Compose the fixed OpenCV-camera-to-body axes and 0.5 m offset with body-to-world pose."""

    T_cb = np.eye(4, dtype=T_wb.dtype)

    T_cb[:3, :3] = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=T_wb.dtype)

    T_cb[:3, 3] = np.array([0.5, 0.0, 0.0], dtype=T_wb.dtype)

    T_wc = T_wb @ T_cb

    return T_wc


def resize_max_side(img, target=518, interp=cv2.INTER_AREA):
    """Resize RGB with the original aspect-preserving 518-pixel scaling."""
    H, W = img.shape[:2]
    scale = float(target) / float(max(H, W))
    new_W = int(round(W * scale))
    new_H = int(round(H * scale))
    resized = cv2.resize(img, (new_W, new_H), interpolation=interp)
    return resized, scale


def _to_str(x):
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8")
    return str(x)


def open_float16_png(path: Path) -> np.ndarray:
    """The raw PNG stores float16 range bits inside uint16 pixels."""
    with Image.open(path) as image:
        encoded = np.asarray(image, np.uint16).copy()
    encoded.dtype = np.float16
    return encoded


def save_float16_png(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.float16).view(np.uint16)).save(path)


def process_trajectory(task: tuple[Path, Path, str], output: Path) -> str:
    database_path, relative_condition, trajectory = task
    with h5py.File(database_path, "r") as database:
        records = database[trajectory]
        colors = records["camera_data"]["color_left"]
        depths = records["camera_data"]["depth"]
        positions = records["groundtruth"]["position"]
        attitudes = records["groundtruth"]["attitude"]
        if len(colors) == 0 or len(colors) != len(depths):
            raise ValueError(f"RGB/depth records are empty or unpaired: {database_path}:{trajectory}")
        sequence_name = None
        for index in range(len(colors)):
            color_relative = Path(_to_str(colors[index]))
            depth_relative = Path(_to_str(depths[index]))
            if (
                color_relative.is_absolute() or depth_relative.is_absolute()
                or ".." in color_relative.parts or ".." in depth_relative.parts
            ):
                raise ValueError(f"Frame paths must stay inside the condition: {database_path}:{trajectory}")
            if len(color_relative.parts) != 3:
                raise ValueError(f"Expected color_left/trajectory/frame path, got {color_relative}")
            if sequence_name is None:
                sequence_name = color_relative.parts[1]
            elif sequence_name != color_relative.parts[1]:
                raise ValueError(f"Mixed trajectory directories in {database_path}:{trajectory}")
            bgr = cv2.imread(str(database_path.parent / color_relative), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Could not decode Mid-Air RGB: {database_path.parent / color_relative}")
            depth_range = open_float16_png(database_path.parent / depth_relative)
            bgr, _ = resize_max_side(bgr, target=518, interp=cv2.INTER_AREA)
            depth_range = cv2.resize(
                depth_range.astype(np.float32), (bgr.shape[1], bgr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(np.float16)
            z_depth = range_to_z_depth(depth_range).astype(np.float16)
            gt_index = index * 4  # Ground truth is sampled four times per RGB frame.
            if gt_index >= len(positions) or gt_index >= len(attitudes):
                raise ValueError(f"Missing ground truth for frame {index}: {database_path}:{trajectory}")
            pose = body_to_world(
                positions[gt_index, :].astype(np.float64),
                attitudes[gt_index, :].astype(np.float64),
            ).astype(np.float32)
            pose = camera_to_world(pose).astype(np.float32)
            sequence = output / relative_condition / sequence_name
            for folder in ("img", "depth", "cam"):
                (sequence / folder).mkdir(parents=True, exist_ok=True)
            stem = color_relative.stem
            if not cv2.imwrite(str(sequence / "img" / f"{stem}.JPEG"), bgr):
                raise OSError(f"Could not save Mid-Air RGB: {sequence}/{stem}")
            save_float16_png(z_depth, sequence / "depth" / f"{stem}.PNG")
            np.savez(sequence / "cam" / f"{stem}.npz", pose=pose.astype(np.float32))
    return (relative_condition / sequence_name).as_posix()


def find_trajectories(root: Path) -> list[tuple[Path, Path, str]]:
    """Accept a Mid-Air root or one extracted environment such as Kite_training."""
    direct = sorted(root.glob("*/sensor_records.hdf5"))
    databases = [(path, Path(root.name) / path.parent.name) for path in direct]
    if not databases:
        databases = [
            (path, path.parent.relative_to(root))
            for path in sorted(root.glob("*/*/sensor_records.hdf5"))
            if path.parent.parent.name.lower().endswith("_training")
        ]
    tasks = []
    for path, relative_condition in databases:
        with h5py.File(path, "r") as database:
            tasks.extend((path, relative_condition, name) for name in sorted(database.keys()))
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Mid-Air root or one training environment")
    parser.add_argument("--output-dir", type=Path, required=True, help="New processed_midair root")
    parser.add_argument("--workers", type=int, default=1, help="Trajectories processed concurrently (default: 1)")
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    tasks = find_trajectories(args.input_dir)
    if not tasks:
        parser.error(f"No training sensor_records.hdf5 trajectories found in {args.input_dir}")
    output = prepare_output(args.input_dir, args.output_dir)
    process = partial(process_trajectory, output=output)
    if args.workers == 1:
        sequences = [process(task) for task in tasks]
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            sequences = list(pool.map(process, tasks))
    (output / "sequence_list.txt").write_text("\n".join(sequences) + "\n")
    print(f"Prepared {len(sequences)} Mid-Air trajectories in {output}")


if __name__ == "__main__":
    main()
