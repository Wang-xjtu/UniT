# Adapted from CUT3R dataset preprocessing; see licenses/CUT3R.txt.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_spring.py

"""Prepare Spring left-camera frames from an extracted train/ directory.

Output is <sequence>/{rgb,depth,cam}, with camera-z depth in meters and
OpenCV camera-to-world poses.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
from tqdm import tqdm

from datasets_preprocess.common import prepare_output
from datasets_preprocess.utils import cropping


def get_depth(disparity, fx_baseline):
    """Convert disparity to camera-z depth, leaving zero disparity invalid."""
    depth = np.zeros_like(disparity, dtype=np.float32)
    valid_mask = disparity != 0
    depth[valid_mask] = fx_baseline / disparity[valid_mask]
    return depth


def process_sequence(sequence, root, output, baseline, output_size):
    source = root / sequence
    image_dir = source / "frame_left"
    disparity_dir = source / "disp1_left"
    intrinsics_path = source / "cam_data/intrinsics.txt"
    extrinsics_path = source / "cam_data/extrinsics.txt"
    for required in [image_dir, disparity_dir, intrinsics_path, extrinsics_path]:
        if not required.exists():
            raise FileNotFoundError(f"Spring input not found: {required}")
    all_intrinsics = np.atleast_2d(np.loadtxt(intrinsics_path))
    all_extrinsics = np.atleast_2d(np.loadtxt(extrinsics_path))
    images = sorted(image_dir.glob("*.png"))
    disparities = sorted(disparity_dir.glob("*.dsp5"))
    if not images:
        raise ValueError(f"No Spring RGB frames in {image_dir}")
    if not (len(all_intrinsics) == len(all_extrinsics) == len(images) == len(disparities)):
        raise ValueError(f"Inconsistent Spring frame/calibration counts: {source}")
    rgb_out, depth_out, camera_out = (output / sequence / name for name in ["rgb", "depth", "cam"])
    for folder in [rgb_out, depth_out, camera_out]:
        folder.mkdir(parents=True)

    for i in tqdm(range(len(all_intrinsics)), desc=sequence, leave=False):
        # Raw names are one-based; prepared names follow the loader's zero-based index.
        frame = i + 1
        image_path = image_dir / f"frame_left_{frame:04d}.png"
        disparity_path = disparity_dir / f"disp1_left_{frame:04d}.dsp5"
        with Image.open(image_path) as original:
            image = original.convert("RGB")
        K = np.eye(3, dtype=np.float32)
        K[0, 0], K[1, 1], K[0, 2], K[1, 2] = all_intrinsics[i]
        pose = np.linalg.inv(all_extrinsics[i].reshape(4, 4)).astype(np.float32)
        if not np.isfinite(pose).all():
            raise ValueError(f"Invalid Spring camera pose: {source}, frame {frame}")
        with h5py.File(disparity_path, "r") as stream:
            if "disparity" not in stream:
                raise ValueError(f"Spring disparity key missing: {disparity_path}")
            disparity = stream["disparity"][()]
        # Spring stores a 2x grid, but disparity values already use RGB pixels.
        # Subsample the grid without dividing the disparity values by two.
        disparity = disparity[::2, ::2]
        depth = get_depth(disparity, all_intrinsics[i][0] * baseline)
        depth[np.isinf(depth)] = 0.0
        depth[np.isnan(depth)] = 0.0
        image, depth, scaled_K = cropping.rescale_image_depthmap(image, depth, K, output_size)
        basename = f"{i:04d}"
        image.save(rgb_out / f"{basename}.png")
        np.save(depth_out / f"{basename}.npy", depth)
        np.savez(camera_out / f"{basename}.npz", intrinsics=scaled_K, pose=pose)
    return len(images)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Spring train/ directory containing sequence folders.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=float, default=0.065, help="Stereo baseline in meters.")
    parser.add_argument("--output-size", type=int, nargs=2, default=[960, 540], metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    if args.workers < 1 or not np.isfinite(args.baseline) or args.baseline <= 0 or min(args.output_size) < 1:
        parser.error("--workers, --baseline and --output-size must be positive")
    sequences = sorted(p.name for p in args.input_dir.iterdir() if p.is_dir())
    if not sequences:
        raise ValueError("No Spring sequences selected")
    output = prepare_output(args.input_dir, args.output_dir)
    frame_count = 0
    if args.workers == 1:
        for sequence in sequences:
            frame_count += process_sequence(sequence, args.input_dir, output, args.baseline, args.output_size)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(process_sequence, sequence, args.input_dir, output, args.baseline, args.output_size) for sequence in sequences]
            for future in tqdm(futures, desc="Sequences"):
                frame_count += future.result()
    print(f"Prepared {len(sequences)} Spring sequences ({frame_count} frames) in {output}")


if __name__ == "__main__":
    main()
