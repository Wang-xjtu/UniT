# Adapted from CUT3R dataset preprocessing; see licenses/CUT3R.txt.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_mvs_synth.py

"""Prepare one extracted MVS-Synth resolution, such as GTAV_720.

Output is <sequence>/{rgb,depth,cam}. Depth and camera translations retain
the source values; camera poses use the training coordinate convention.
"""

import argparse
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import numpy as np
from tqdm import tqdm

from datasets_preprocess.common import prepare_output

# Official W2C rotations have determinant -1; exchanging world X/Y
# restores right-handed camera-to-world poses without changing translation scale.
R_conv = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32)

def process_basename(seq, basename, root_dir, out_dir):
    """Convert one RGB/EXR/JSON frame without rescaling depth or translation."""
    seq_dir = os.path.join(root_dir, seq)
    img_dir = os.path.join(seq_dir, "images")
    depth_dir = os.path.join(seq_dir, "depths")
    cam_dir = os.path.join(seq_dir, "poses")
    img_path = os.path.join(img_dir, basename + ".png")
    depth_path = os.path.join(depth_dir, basename + ".exr")
    cam_path = os.path.join(cam_dir, basename + ".json")
    out_seq_dir = os.path.join(out_dir, seq)
    out_img_dir = os.path.join(out_seq_dir, "rgb")
    out_depth_dir = os.path.join(out_seq_dir, "depth")
    out_cam_dir = os.path.join(out_seq_dir, "cam")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_depth_dir, exist_ok=True)
    os.makedirs(out_cam_dir, exist_ok=True)
    out_img_path = os.path.join(out_img_dir, basename + ".jpg")
    out_depth_path = os.path.join(out_depth_dir, basename + ".npy")
    out_cam_path = os.path.join(out_cam_dir, basename + ".npz")
    with open(cam_path, "r") as f:
        cam_data = json.load(f)
    c_x = cam_data["c_x"]
    c_y = cam_data["c_y"]
    f_x = cam_data["f_x"]
    f_y = cam_data["f_y"]
    extrinsic = np.array(cam_data["extrinsic"])
    pose = np.linalg.inv(extrinsic)
    pose = R_conv @ pose
    intrinsics = np.array(
        [[f_x, 0, c_x], [0, f_y, c_y], [0, 0, 1]], dtype=np.float32
    )
    if np.any(np.isinf(pose)) or np.any(np.isnan(pose)):
        raise ValueError(f"Invalid MVS-Synth camera pose: {cam_path}")
    depth = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise ValueError(f"Cannot decode MVS-Synth depth: {depth_path}")
    depth = depth.astype(np.float32)
    depth[np.isinf(depth)] = 0.0
    # Keep original image bytes; the training loader uses .jpg filenames.
    shutil.copyfile(img_path, out_img_path)
    np.save(out_depth_path, depth)
    np.savez(out_cam_path, intrinsics=intrinsics, pose=pose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Extracted MVS-Synth resolution directory, for example GTAV_720.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    sequences = sorted(p.name for p in args.input_dir.iterdir() if p.is_dir())
    frames = []
    for sequence in sequences:
        source = args.input_dir / sequence
        for folder in ["images", "depths", "poses"]:
            if not (source / folder).is_dir():
                raise FileNotFoundError(f"MVS-Synth input directory not found: {source / folder}")
        basenames = sorted(p.stem for p in (source / "images").iterdir() if p.suffix == ".png")
        if not basenames:
            raise ValueError(f"No MVS-Synth RGB frames in {source / 'images'}")
        frames.extend((sequence, name) for name in basenames)
    if not frames:
        raise ValueError(f"No MVS-Synth sequences in {args.input_dir}")
    output = prepare_output(args.input_dir, args.output_dir)
    tasks = [(sequence, name, str(args.input_dir), str(output)) for sequence, name in frames]
    if args.workers == 1:
        for task in tqdm(tasks, desc="Frames"):
            process_basename(*task)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            list(tqdm(executor.map(process_basename, *zip(*tasks)), total=len(tasks), desc="Frames"))
    print(f"Prepared {len(sequences)} MVS-Synth sequences ({len(tasks)} frames) in {output}")


if __name__ == "__main__":
    main()
