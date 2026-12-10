# Licensed under the license in the root directory of this source tree.

"""Prepare MatrixCity training blocks as filtered frame sequences.

Output is <city>/<view>/<split>/<block>/<sequence>/{img,depth,cam}.
Use raw train/test block manifests with frame_index and rot_mat, not the
normalized pose/ manifests. Depth stays in centimeters; camera files store
OpenCV world-to-camera extrinsics.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import cv2
import numpy as np

from datasets_preprocess.common import prepare_output
from datasets_preprocess.utils.geometry import nerfstudio_to_opencv_extrinsics


MAX_SIDE = 518
DISTANCE_THRESHOLD = 50.0
ANGLE_THRESHOLD_DEGREES = 25.0
MIN_SEQUENCE_FRAMES = 40


def resize_max_side(img: np.ndarray, max_side: int = 518, interp=cv2.INTER_AREA):
    """Downsize RGB while preserving aspect ratio; return the original uniform scale."""
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img, 1.0
    scale = max_side / float(m)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    return resized, scale


def compute_K_from_fov(camera_angle_x: float, width: int, height: int):
    """Construct pinhole intrinsics from the horizontal field of view in radians."""
    fx = 0.5 * width / math.tan(0.5 * camera_angle_x)
    fy = fx  # if square pixels assumed
    # Match the principal point in the official MatrixCity camera export.
    cx = width * 0.5
    cy = height * 0.5
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    return K


def pose_metrics(cam2world_prev: np.ndarray, cam2world_curr: np.ndarray):
    """Compare translation and the source NeRF camera forward direction (-Z)."""
    R0 = cam2world_prev[:3, :3]
    t0 = cam2world_prev[:3, 3]
    R1 = cam2world_curr[:3, :3]
    t1 = cam2world_curr[:3, 3]

    dist = float(np.linalg.norm(t1 - t0))

    fwd_cam = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    f0 = R0 @ fwd_cam
    f1 = R1 @ fwd_cam
    f0 /= np.linalg.norm(f0) + 1e-12
    f1 /= np.linalg.norm(f1) + 1e-12
    cosang = float(np.clip(np.dot(f0, f1), -1.0, 1.0))
    ang = math.degrees(math.acos(cosang))
    return dist, ang


def should_split(
    cam2world_prev: np.ndarray,
    cam2world_curr: np.ndarray,
    dist_thresh: float,
    ang_thresh_deg: float,
):
    dist, ang = pose_metrics(cam2world_prev, cam2world_curr)
    return (dist > dist_thresh) or (ang > ang_thresh_deg), dist, ang


def is_low_structure_rgb(
    img_bgr,
    min_kp=80,
    edge_ratio_thr=0.02,
    color_std_thr=25,
    v_mean_thr=170,
    s_mean_thr=60,
):
    """Reject low-texture, low-edge-density sky/sea-like RGB frames."""

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(500)
    kps = orb.detect(gray, None)
    num_kp = 0 if kps is None else len(kps)
    low_texture = num_kp < min_kp

    edges = cv2.Canny(gray, 80, 160)
    edge_ratio = edges.mean() / 255.0
    low_edge = edge_ratio < edge_ratio_thr

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h_std = np.std(hsv[..., 0])
    s_std = np.std(hsv[..., 1])

    v_mean = np.mean(hsv[..., 2])
    s_mean = np.mean(hsv[..., 1])

    low_color_div = (h_std < color_std_thr) and (s_std < color_std_thr)

    sky_like = (v_mean > v_mean_thr) and (s_mean < s_mean_thr)

    return low_texture and low_edge and (low_color_div or sky_like)


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not decode MatrixCity RGB: {path}")
    return image


def read_depth(path: Path) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise ValueError(f"Could not decode MatrixCity EXR: {path}")
    return depth[..., 0] if depth.ndim == 3 else depth



def read_raw_manifest(path: Path) -> dict:
    """Read raw meter-scale poses and retain their declared image indices.

    The official pose/ splits use normalized rotations and 100-meter positions;
    accepting them here would silently apply a second rotation-scale correction.
    """
    with path.open() as handle:
        metadata = json.load(handle)
    frames = metadata.get("frames")
    if not frames:
        raise ValueError(f"No camera frames in {path}")
    seen = set()
    for position, frame in enumerate(frames):
        if "rot_mat" not in frame or "frame_index" not in frame:
            raise ValueError(
                f"Expected raw MatrixCity frame_index/rot_mat at {path}, frame {position}; "
                "use train/test block transforms.json, not normalized pose/ transforms"
            )
        index = frame["frame_index"]
        if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index in seen:
            raise ValueError(f"Invalid or duplicate MatrixCity frame_index {index!r} in {path}")
        seen.add(index)
        pose = np.asarray(frame["rot_mat"], dtype=np.float32)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError(f"Expected finite 4x4 MatrixCity rot_mat in {path}, frame {index}")
        rotation = pose[:3, :3] * 100.0
        if not np.allclose(rotation.T @ rotation, np.eye(3), rtol=1e-2, atol=1e-3):
            raise ValueError(
                f"MatrixCity raw rotation must be scaled by 0.01: {path}, frame {index}; "
                "normalized or differently scaled pose exports are not supported"
            )
    return metadata


def find_frame_directory(candidates: list[Path], filename: str, label: str) -> Path:
    """Accept direct extraction or one extra archive-stem directory, without guessing units."""
    matches = list(dict.fromkeys(path for path in candidates if (path / filename).is_file()))
    if len(matches) != 1:
        locations = ", ".join(str(path / filename) for path in candidates)
        raise ValueError(f"Expected one MatrixCity {label} location, found {len(matches)}: {locations}")
    return matches[0]


def find_chunks(image_dir: Path, frames: list[dict]) -> list[tuple[int, list[tuple[int, np.ndarray]]]]:
    """Plan chunks using the original texture/motion filters, without writing files."""
    chunks = []
    current = []
    sequence_id = 0
    previous_pose = None
    for frame in frames:
        # Filtered raw manifests can omit image numbers; list position is not a filename.
        index = frame["frame_index"]
        image = read_rgb(image_dir / f"{index:04d}.png")
        if is_low_structure_rgb(image):
            continue
        pose = np.array(frame["rot_mat"], dtype=np.float32)
        # Restore the source rotation scale before motion filtering. Convert
        # camera axes only when exporting, so the chunk selection stays unchanged.
        pose[:3, :3] = pose[:3, :3] * 100.0
        if previous_pose is not None:
            split, _, _ = should_split(
                previous_pose, pose, DISTANCE_THRESHOLD, ANGLE_THRESHOLD_DEGREES
            )
            if split:
                if len(current) >= MIN_SEQUENCE_FRAMES:
                    chunks.append((sequence_id, current))
                sequence_id += 1
                current = []
        current.append((index, pose))
        previous_pose = pose
    if len(current) >= MIN_SEQUENCE_FRAMES:
        chunks.append((sequence_id, current))
    return chunks


def process_block(task: tuple[Path, Path, Path, Path, Path]) -> list[str]:
    transform_path, image_dir, depth_dir, output, relative_block = task
    transforms = read_raw_manifest(transform_path)
    frames = transforms["frames"]
    first = read_rgb(image_dir / f"{frames[0]['frame_index']:04d}.png")
    K0 = compute_K_from_fov(float(transforms["camera_angle_x"]), first.shape[1], first.shape[0])
    relative_sequences = []
    # Planning first avoids creating/deleting short output directories. Only
    # frame indices and 4x4 poses are buffered, not RGB or depth arrays.
    for sequence_id, chunk in find_chunks(image_dir, frames):
        relative_sequence = relative_block / f"seq_{sequence_id:04d}"
        sequence = output / relative_sequence
        for folder in ("img", "depth", "cam"):
            (sequence / folder).mkdir(parents=True)
        names = []
        for output_index, (input_index, pose) in enumerate(chunk):
            image = read_rgb(image_dir / f"{input_index:04d}.png")
            image, scale = resize_max_side(image, max_side=MAX_SIDE, interp=cv2.INTER_AREA)
            depth = read_depth(depth_dir / f"{input_index:04d}.exr")
            if scale != 1.0:
                depth = cv2.resize(depth, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
            K = K0.copy()
            K[0, 0] *= scale
            K[1, 1] *= scale
            K[0, 2] *= scale
            K[1, 2] *= scale
            name = f"{output_index:04d}"
            if not cv2.imwrite(str(sequence / "img" / f"{name}.png"), image):
                raise OSError(f"Could not save MatrixCity RGB: {sequence}/{name}")
            # Preserve source centimeter values; the loader divides PNG by 100.
            depth[depth > 65504] = 0.0
            encoded_depth = np.clip(depth, 0, 65535).astype(np.uint16)
            if not cv2.imwrite(str(sequence / "depth" / f"{name}.png"), encoded_depth):
                raise OSError(f"Could not save MatrixCity depth: {sequence}/{name}")
            extrinsics = nerfstudio_to_opencv_extrinsics(pose)
            np.savez(
                sequence / "cam" / f"{name}.npz",
                K=K.astype(np.float32),
                extrinsics=extrinsics,
            )
            names.append(name)
        (sequence / "scenes.json").write_text(json.dumps({"image_names": names, "num_images": len(names)}))
        relative_sequences.append(relative_sequence.as_posix())
    return relative_sequences


def find_blocks(root: Path, split: str) -> list[tuple[Path, Path, Path, Path]]:
    """Find paired input blocks and their relative output paths."""
    tasks = []
    for city in ("big_city", "small_city"):
        conditions = ("aerial", "street") if city == "big_city" else ("street",)
        for condition in conditions:
            source_split = "train_dense" if city == "small_city" and split == "train" else split
            split_dir = root / city / condition / source_split
            if not split_dir.is_dir():
                continue
            for block in sorted(path for path in split_dir.iterdir() if path.is_dir()):
                transform_path = block / "transforms.json"
                if not transform_path.is_file():
                    continue
                metadata = read_raw_manifest(transform_path)
                first_index = metadata["frames"][0]["frame_index"]
                image_dir = find_frame_directory(
                    [block, block / block.name], f"{first_index:04d}.png", "RGB"
                )
                depth_split = root / f"{city}_depth" / condition / source_split
                depth_block = depth_split / f"{block.name}_depth"
                depth_dir = find_frame_directory(
                    [depth_block, depth_block / depth_block.name,
                     depth_split / block.name, depth_split / block.name / block.name],
                    f"{first_index:04d}.exr", "depth",
                )
                relative_block = Path(city) / condition / source_split / block.name
                tasks.append((transform_path, image_dir, depth_dir, relative_block))
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, required=True,
        help="Root containing city and city_depth directories",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="New processed_matrixcity root")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--workers", type=int, default=1, help="Blocks processed concurrently (default: 1)")
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    blocks = find_blocks(args.input_dir, args.split)
    if not blocks:
        parser.error(f"No MatrixCity {args.split} blocks found in {args.input_dir}")
    output = prepare_output(args.input_dir, args.output_dir)
    tasks = [
        (transform, image, depth, output, relative)
        for transform, image, depth, relative in blocks
    ]
    if args.workers == 1:
        groups = [process_block(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            groups = list(pool.map(process_block, tasks))
    sequences = [name for group in groups for name in group]
    if not sequences:
        raise ValueError("No MatrixCity chunks passed the texture/motion/minimum-length filters")
    (output / "sequence_list.txt").write_text("\n".join(sequences) + "\n")
    print(f"Prepared {len(sequences)} MatrixCity sequences in {output}")


if __name__ == "__main__":
    main()
