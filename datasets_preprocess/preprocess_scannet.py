# Adapted from CUT3R dataset preparation code.
# See THIRD_PARTY_NOTICES.md for upstream licensing.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_scannet.py

"""Prepare exported ScanNet sensor frames for the training loader.

Input scans_train/<scene> contains color/, depth/, pose/, and intrinsic/.
Depth PNGs remain in millimeters; NPZ camera poses are camera-to-world.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import os.path as osp
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from datasets_preprocess.common import prepare_output


def process_scene(args):
    rootdir, outdir, split, scene = args
    frame_dir = osp.join(rootdir, split, scene)
    rgb_dir = osp.join(frame_dir, "color")
    depth_dir = osp.join(frame_dir, "depth")
    pose_dir = osp.join(frame_dir, "pose")
    depth_intrinsic = np.loadtxt(
        osp.join(frame_dir, "intrinsic", "intrinsic_depth.txt")
    )[:3, :3].astype(np.float32)
    color_intrinsic = np.loadtxt(
        osp.join(frame_dir, "intrinsic", "intrinsic_color.txt")
    )[:3, :3].astype(np.float32)
    if not np.isfinite(depth_intrinsic).all() or not np.isfinite(color_intrinsic).all():
        # Invalid source calibration cannot supervise a training sequence.
        return
    os.makedirs(osp.join(outdir, split, scene), exist_ok=True)
    frame_num = len(os.listdir(rgb_dir))
    if frame_num == 0:
        raise ValueError(f"ScanNet scene has no exported RGB frames: {rgb_dir}")
    if frame_num != len(os.listdir(depth_dir)) or frame_num != len(os.listdir(pose_dir)):
        raise ValueError(f"ScanNet RGB/depth/pose counts disagree in {frame_dir}")
    out_rgb_dir = osp.join(outdir, split, scene, "color")
    out_depth_dir = osp.join(outdir, split, scene, "depth")
    out_cam_dir = osp.join(outdir, split, scene, "cam")

    os.makedirs(out_rgb_dir, exist_ok=True)
    os.makedirs(out_depth_dir, exist_ok=True)
    os.makedirs(out_cam_dir, exist_ok=True)
    for i in tqdm(range(frame_num)):
        out_rgb_path = osp.join(out_rgb_dir, f"{i:05d}.jpg")
        out_depth_path = osp.join(out_depth_dir, f"{i:05d}.png")
        out_cam_path = osp.join(out_cam_dir, f"{i:05d}.npz")

        rgb_path = osp.join(rgb_dir, f"{i}.jpg")
        depth_path = osp.join(depth_dir, f"{i}.png")
        pose_path = osp.join(pose_dir, f"{i}.txt")

        try:
            with Image.open(rgb_path) as image:
                rgb = image.copy()
        except OSError as error:
            raise OSError(f"Could not decode ScanNet RGB in {scene!r}: {rgb_path}") from error
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f"Could not read ScanNet depth image: {depth_path}")
        rgb = rgb.resize(depth.shape[::-1], resample=Image.Resampling.LANCZOS)
        pose = np.loadtxt(pose_path).reshape(4, 4).astype(np.float32)
        if not np.isfinite(pose).all():
            continue  # Official sensor exports can contain untracked camera poses.

        np.savez(out_cam_path, intrinsics=depth_intrinsic, pose=pose)
        rgb.save(out_rgb_path)
        if not cv2.imwrite(out_depth_path, depth):
            raise OSError(f"Could not write depth image: {out_depth_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Exported ScanNet root containing scans_train")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--split", choices=["scans_train", "scans_test"], default="scans_train")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = Path(args.input_dir).expanduser().resolve()
    split_root = root / args.split
    if not split_root.is_dir():
        raise FileNotFoundError(f"Exported ScanNet split not found: {split_root}")
    scenes = sorted(path.name for path in split_root.iterdir() if path.is_dir())
    if not scenes:
        raise ValueError(f"No exported ScanNet scenes found: {split_root}")
    destination = prepare_output(root, args.output_dir)
    tasks = [(str(root), str(destination), args.split, scene) for scene in scenes]
    if args.workers == 1:
        for task in tasks:
            process_scene(task)
    else:
        with multiprocessing.Pool(args.workers) as pool:
            pool.map(process_scene, tasks)
    valid = [scene for scene in scenes if any((destination / args.split / scene / "cam").glob("*.npz"))]
    if not valid:
        raise ValueError("No valid ScanNet frames were produced")
    (destination / args.split / "sequence_list.txt").write_text("\n".join(valid) + "\n")


if __name__ == "__main__":
    main()
