# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the Apache License, Version 2.0.
# See licenses/Apache-2.0.txt.
# Adapted from MapAnything:
# https://github.com/facebookresearch/map-anything/blob/5e215664594661d364afeb7b6157e4c6d281b1f2/data_processing/wai_processing/scripts/conversion/paralleldomain4d.py

"""Prepare Parallel Domain 4D scenes without changing the source tree.

Depth NPZ files are copied. Raw LFU poses are transformed into the convention
expected by the training loader; camera files contain intrinsics and pose.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm

from datasets_preprocess.common import prepare_output


def process_paralleldomain4d_scene(input_dir, output_dir, scene_name):
    """Copy RGB/depth and export calibrated OpenCV camera-to-world poses."""
    scene_root = Path(input_dir) / scene_name
    target_scene_root = Path(output_dir) / scene_name

    rgb_root = target_scene_root / "rgb"
    depth_root = target_scene_root / "depth"
    cam_root = target_scene_root / "cam"

    scene_meta_files = glob.glob(str(scene_root / "scene_*.json"))
    if not scene_meta_files:
        raise FileNotFoundError(f"Parallel Domain 4D scene metadata not found: {scene_root}/scene_*.json")
    scene_meta_file = scene_meta_files[0]
    with open(scene_meta_file, "r") as f:
        scene_meta = json.load(f)

    if not (scene_root / "calibration").is_dir():
        raise FileNotFoundError(f"Parallel Domain 4D calibration directory not found: {scene_root / 'calibration'}")

    calib_files = os.listdir(scene_root / "calibration")

    if not calib_files:
        raise ValueError(f"Parallel Domain 4D calibration directory is empty: {scene_root / 'calibration'}")
    scene_calib_file = calib_files[0]
    with open(scene_root / "calibration" / scene_calib_file, "r") as f:
        scene_calib = json.load(f)

    modality_intrinsics_list = scene_calib["intrinsics"]
    modality_list = scene_calib["names"]
    modality_to_intrinsics = {
        modality: intrinsics
        for modality, intrinsics in zip(modality_list, modality_intrinsics_list)
    }

    image_count = 0
    for data_entry in tqdm(scene_meta["data"], desc=scene_name, leave=False):
        if "image" not in data_entry["datum"]:
            continue

        rgb_path = data_entry["datum"]["image"]["filename"]
        depth_path = data_entry["datum"]["image"]["annotations"]["6"]

        full_rgb_path = scene_root / rgb_path
        full_depth_path = scene_root / depth_path
        if not (full_rgb_path.is_file() and full_depth_path.is_file()):
            raise FileNotFoundError(
                f"Parallel Domain 4D RGB/depth pair missing in {scene_name!r}: "
                f"{full_rgb_path}, {full_depth_path}"
            )

        _, camera_name, file_name = rgb_path.split("/")
        file_name = os.path.splitext(file_name)[0]
        base_name = f"{file_name}"

        rgb_dir = rgb_root / camera_name
        depth_dir = depth_root / camera_name
        cam_dir = cam_root / camera_name

        rgb_dir.mkdir(parents=True, exist_ok=True)
        depth_dir.mkdir(parents=True, exist_ok=True)
        cam_dir.mkdir(parents=True, exist_ok=True)

        rgb_target_path = rgb_dir / f"{base_name}.png"
        shutil.copy2(full_rgb_path, rgb_target_path)

        depth_target_path = depth_dir / f"{base_name}.npz"
        shutil.copy2(full_depth_path, depth_target_path)

        # intrinsics: dict with keys cx, cy, fx, fy
        intrinsics = modality_to_intrinsics[camera_name]
        fx = intrinsics["fx"]
        fy = intrinsics["fy"]
        cx = intrinsics["cx"]
        cy = intrinsics["cy"]

        K = np.array(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

        translation_lfu = data_entry["datum"]["image"]["pose"]["translation"]
        rotation_lfu = data_entry["datum"]["image"]["pose"]["rotation"]

        pose_lfu = np.eye(4, dtype=np.float32)
        pose_lfu[:3, :3] = Rotation.from_quat(
            [
                rotation_lfu["qx"],
                rotation_lfu["qy"],
                rotation_lfu["qz"],
                rotation_lfu["qw"],
            ],
            scalar_first=False,
        ).as_matrix()
        pose_lfu[:3, 3] = np.array(
            [translation_lfu["x"], translation_lfu["y"], translation_lfu["z"]],
            dtype=np.float32,
        )

        lfu_to_rdf = np.array(
            [
                [0, 0, 1, 0],
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )
        pose_rdf = lfu_to_rdf @ pose_lfu  # [4, 4]

        cam_target_path = cam_dir / f"{base_name}.npz"
        np.savez_compressed(
            cam_target_path,
            intrinsics=K,
            pose=pose_rdf,
        )
        image_count += 1
    if image_count == 0:
        raise ValueError(f"Parallel Domain 4D scene has no image records: {scene_meta_file}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Extracted Parallel Domain 4D collection of scenes")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    root = Path(args.input_dir).expanduser().resolve()
    scenes = sorted(path.name for path in root.iterdir() if path.is_dir())
    if not scenes:
        raise ValueError(f"No Parallel Domain 4D scene directories found: {root}")
    destination = prepare_output(root, args.output_dir)
    for scene in tqdm(scenes, desc="Parallel Domain 4D"):
        process_paralleldomain4d_scene(root, destination, scene)
    sequences = sorted(
        str(path.relative_to(destination))
        for path in destination.glob("*/rgb/*") if path.is_dir()
    )
    # The loader indexes scene/rgb/<camera>; depth and cam are sibling trees.
    if not sequences:
        raise ValueError("No Parallel Domain 4D camera sequences were produced")
    (destination / "sequence_list.txt").write_text("\n".join(sequences) + "\n")


if __name__ == "__main__":
    main()
