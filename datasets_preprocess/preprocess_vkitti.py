# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the license in the root directory of this source tree.

"""Assemble extracted Virtual KITTI 2 RGB, depth and calibration trees.

Output is <scene>/<weather>/frames/{rgb,depth}/<camera> plus calibration text.
Raw depth remains in centimeters and extrinsics remain world-to-camera.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

from datasets_preprocess.common import prepare_output


def copy_scene(task: tuple[Path, Path, Path, Path, Path]) -> list[str]:
    rgb, depth, calibration, output, relative = task
    cameras = sorted(path.name for path in (rgb / "frames" / "rgb").iterdir() if path.is_dir())
    if not cameras:
        raise ValueError(f"No Virtual KITTI RGB camera directories in {rgb}")
    for camera in cameras:
        if not (depth / "frames" / "depth" / camera).is_dir():
            raise FileNotFoundError(f"Virtual KITTI depth camera missing: {depth}/frames/depth/{camera}")
        if not any((rgb / "frames" / "rgb" / camera).glob("*.jpg")):
            raise ValueError(f"No Virtual KITTI RGB frames in {rgb}/frames/rgb/{camera}")
        if not any((depth / "frames" / "depth" / camera).glob("*.png")):
            raise ValueError(f"No Virtual KITTI depth frames in {depth}/frames/depth/{camera}")
    scene = output / relative
    # Files are independent copies. Calibration and centimeter depth stay raw.
    shutil.copytree(rgb / "frames" / "rgb", scene / "frames" / "rgb")
    shutil.copytree(depth / "frames" / "depth", scene / "frames" / "depth")
    for filename in ("intrinsic.txt", "extrinsic.txt"):
        shutil.copy2(calibration / filename, scene / filename)
    return [(relative / "frames" / "rgb" / camera).as_posix() for camera in cameras]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, required=True,
        help="Root of the three extracted vkitti_2.0.3_* directories",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="New vkitti root used by training")
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Scene/weather pairs copied concurrently (default: 1)",
    )
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    rgb_root = args.input_dir / "vkitti_2.0.3_rgb"
    depth_root = args.input_dir / "vkitti_2.0.3_depth"
    text_root = args.input_dir / "vkitti_2.0.3_textgt"
    for directory in (rgb_root, depth_root, text_root):
        if not directory.is_dir():
            parser.error(f"Extracted Virtual KITTI directory not found: {directory}")
    pairs = []
    for rgb in sorted(path for path in rgb_root.glob("Scene*/*") if path.is_dir()):
        relative = rgb.relative_to(rgb_root)
        depth, calibration = depth_root / relative, text_root / relative
        required = [
            rgb / "frames" / "rgb", depth / "frames" / "depth",
            calibration / "intrinsic.txt", calibration / "extrinsic.txt",
        ]
        if not all(path.exists() for path in required):
            parser.error(f"Incomplete Virtual KITTI RGB/depth/calibration pair: {relative}")
        pairs.append((rgb, depth, calibration, relative))
    if not pairs:
        parser.error(f"No Virtual KITTI scene/weather pairs found in {rgb_root}")
    output = prepare_output(args.input_dir, args.output_dir)
    tasks = [(rgb, depth, calibration, output, relative) for rgb, depth, calibration, relative in pairs]
    if args.workers == 1:
        groups = [copy_scene(task) for task in tasks]
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            groups = list(pool.map(copy_scene, tasks))
    sequences = [name for group in groups for name in group]
    (output / "sequence_list.txt").write_text("\n".join(sequences) + "\n")
    print(f"Copied {len(sequences)} Virtual KITTI camera sequences to {output}")


if __name__ == "__main__":
    main()
