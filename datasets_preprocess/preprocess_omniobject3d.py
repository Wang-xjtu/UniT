# Adapted from CUT3R dataset preparation code.
# See THIRD_PARTY_NOTICES.md for upstream licensing.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_omniobject3d.py

"""Prepare OmniObject3D rendered RGB/depth and preserve its scale calibration.

Input is category/object/render/{images,depths,transforms.json}. The training
loader converts stored render depths and translations with scale.json; this
converter deliberately does not apply that scale a second time.
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import shutil

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import imageio.v2 as imageio
import numpy as np

from datasets_preprocess.common import prepare_output


def prepare_scene_args(scene, input_root, output_root):
    """Read one object's render manifest and create its output directories."""
    seq_dir = osp.join(input_root, scene, "render")
    rgb_dir = osp.join(seq_dir, "images")
    depth_dir = osp.join(seq_dir, "depths")
    pose_file = osp.join(seq_dir, "transforms.json")
    out_seq_dir = osp.join(output_root, scene)

    if not osp.exists(pose_file):
        raise FileNotFoundError(f"Render metadata not found: {pose_file}")

    with open(pose_file, "r") as fp:
        meta = json.load(fp)

    camera_angle_x = float(meta["camera_angle_x"])

    if not meta.get("frames"):
        raise ValueError(f"OmniObject3D render manifest has no frames: {pose_file}")
    os.makedirs(osp.join(out_seq_dir, "rgb"), exist_ok=True)
    os.makedirs(osp.join(out_seq_dir, "depth"), exist_ok=True)
    os.makedirs(osp.join(out_seq_dir, "cam"), exist_ok=True)

    frame_args = [
        (frame, camera_angle_x, rgb_dir, depth_dir, out_seq_dir)
        for frame in meta.get("frames", [])
    ]

    return frame_args


def find_depth_file(depth_dir: str | Path, frame_name: str) -> str:
    """Find one released or Blender-compositor EXR without guessing among renders."""
    directory = Path(depth_dir)
    canonical = directory / f"{frame_name}_depth.exr"
    candidates = ([canonical] if canonical.is_file() else []) + sorted(
        directory.glob(f"{frame_name}_depth_*.exr")
    )
    if not candidates:
        raise FileNotFoundError(
            f"OmniObject3D depth missing: {canonical} or {frame_name}_depth_*.exr"
        )
    if len(candidates) != 1:
        raise ValueError(f"Multiple OmniObject3D depths match {frame_name!r}: {candidates}")
    return str(candidates[0])


def process_frame(args):
    """Export one RGB/depth pair, pixel intrinsics and OpenCV camera-to-world pose."""
    frame, camera_angle_x, rgb_dir, depth_dir, out_seq_dir = args

    frame_name = osp.basename(frame["file_path"])

    image_path = osp.join(rgb_dir, frame_name + ".png")
    depth_path = find_depth_file(depth_dir, frame_name)
    out_img_path = osp.join(out_seq_dir, "rgb", frame_name + ".png")
    out_depth_path = osp.join(out_seq_dir, "depth", frame_name + ".npy")
    out_cam_path = osp.join(out_seq_dir, "cam", frame_name + ".npz")

    try:
        img = imageio.imread(image_path)
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not decode OmniObject3D render image: {image_path}") from error

    # If image has an alpha channel, composite it over a white background
    if img.shape[-1] == 4:
        alpha_channel = img[..., 3]
        rgb_channels = img[..., :3]
        white_background = np.full_like(rgb_channels, 255)
        img = np.where(alpha_channel[..., None] == 0, white_background, rgb_channels)
    else:
        img = img[..., :3]

    H, W, _ = img.shape

    pose = np.array(frame["transform_matrix"], dtype=np.float32)
    pose[:, 1:3] *= -1  # OpenGL render camera axes to OpenCV camera axes.

    focal = 0.5 * W / np.tan(0.5 * camera_angle_x)
    intrinsics = np.array(
        [[focal, 0, W / 2], [0, focal, H / 2], [0, 0, 1]], dtype=np.float32
    )

    # Read depth data using OpenCV (which supports OpenEXR)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(f"OmniObject3D depth file is missing or unreadable: {depth_path}")

    # Multi-channel renders store depth in the last channel; grayscale EXR is already HxW.
    if depth.ndim == 3:
        depth = depth[..., -1]
    elif depth.ndim != 2:
        raise ValueError(f"Expected a 2D or multi-channel OmniObject3D EXR: {depth_path}")
    if depth.shape != (H, W):
        raise ValueError(f"OmniObject3D RGB/depth sizes disagree: {image_path}, {depth_path}")
    depth = depth.astype(np.float32)
    depth[depth >= 65504.0] = 0.0  # Set invalid depth values to 0

    imageio.imwrite(out_img_path, img.astype(np.uint8))
    np.save(out_depth_path, depth)
    np.savez_compressed(out_cam_path, intrinsics=intrinsics, pose=pose)


def process_scene(frame_args):
    """Process the frames belonging to one rendered object."""
    for args in frame_args:
        process_frame(args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Rendered OmniObject3D root, grouped by category")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--scale-file", required=True, help="Existing JSON mapping object names to their positive scale factors")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = Path(args.input_dir).expanduser().resolve()
    scale_file = Path(args.scale_file).expanduser().resolve()
    with scale_file.open() as stream:
        scales = json.load(stream)
    if not isinstance(scales, dict) or not scales or any(
        not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0
        for value in scales.values()
    ):
        raise ValueError("--scale-file must map object names to positive finite scale factors")
    destination = prepare_output(root, args.output_dir)
    shutil.copy2(scale_file, destination / "scale.json")
    sequences = []
    for category in sorted(path for path in root.iterdir() if path.is_dir()):
        scenes = sorted(path.name for path in category.iterdir() if path.is_dir() and path.name in scales)
        output_category = destination / category.name
        fn = partial(prepare_scene_args, input_root=str(category), output_root=str(output_category))
        if args.workers == 1:
            prepared = [fn(scene) for scene in scenes]
            for frames in prepared:
                process_scene(frames)
        else:
            with ProcessPoolExecutor(args.workers) as executor:
                prepared = list(executor.map(fn, scenes))
                list(executor.map(process_scene, prepared))
        sequences.extend(f"{category.name}/{scene}" for scene in scenes)
    if not sequences:
        raise ValueError("No rendered objects matched the supplied scale calibration")
    (destination / "sequence_list.txt").write_text("\n".join(sequences) + "\n")


if __name__ == "__main__":
    main()
