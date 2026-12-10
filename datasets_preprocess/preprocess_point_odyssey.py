# Adapted from CUT3R dataset preprocessing; see licenses/CUT3R.txt.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_point_odyssey.py

"""Prepare PointOdyssey RGB and metric camera-z depth.

Output is <split>/<sequence>/{rgb,depth,cam}; camera files store intrinsics
and camera-to-world poses.
"""

import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from datasets_preprocess.common import prepare_output

def process_sequence(seq_dir, out_seq_dir):
    """Convert one sequence; PNG depth maps linearly encode 0–1000 meters."""
    img_dir = os.path.join(seq_dir, "rgbs")
    depth_dir = os.path.join(seq_dir, "depths")
    cam_file = os.path.join(seq_dir, "anno.npz")

    if not (
        os.path.exists(img_dir)
        and os.path.exists(depth_dir)
        and os.path.exists(cam_file)
    ):
        raise FileNotFoundError(f"Missing required data in {seq_dir}")

    out_img_dir = os.path.join(out_seq_dir, "rgb")
    out_depth_dir = os.path.join(out_seq_dir, "depth")
    out_cam_dir = os.path.join(out_seq_dir, "cam")
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_depth_dir, exist_ok=True)
    os.makedirs(out_cam_dir, exist_ok=True)

    with np.load(cam_file) as annotations:
        cam_ints = annotations["intrinsics"].astype(np.float32)
        cam_exts = annotations["extrinsics"].astype(np.float32)

    rgbs = sorted([f for f in os.listdir(img_dir) if f.endswith(".jpg")])
    depths = sorted([f for f in os.listdir(depth_dir) if f.endswith(".png")])

    if not rgbs:
        raise ValueError(f"No PointOdyssey RGB frames in {img_dir}")
    if not (len(cam_ints) == len(cam_exts) == len(rgbs) == len(depths)):
        raise ValueError(
            f"Mismatch in sequence {seq_dir}: "
            f"{len(cam_ints)} intrinsics, {len(cam_exts)} extrinsics, {len(rgbs)} images, {len(depths)} depths."
        )


    for i in tqdm(range(len(cam_exts)), desc="Processing frames", leave=False):
        basename_img = rgbs[i].split(".")[0].split("_")[-1]
        basename_depth = depths[i].split(".")[0].split("_")[-1]
        if int(basename_img) != i or int(basename_depth) != i:
            raise ValueError(
                f"Frame index mismatch in sequence {seq_dir} for frame {i}"
            )

        img_path = os.path.join(img_dir, rgbs[i])
        depth_path = os.path.join(depth_dir, depths[i])

        intrins = cam_ints[i]
        cam_extrinsic = cam_exts[i]
        pose = np.linalg.inv(cam_extrinsic)
        if np.any(np.isinf(pose)) or np.any(np.isnan(pose)):
            raise ValueError(
                f"Invalid pose computed from extrinsics for frame {i} in {seq_dir}"
            )

        depth_16bit = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        if depth_16bit is None:
            raise ValueError(f"Cannot decode PointOdyssey depth: {depth_path}")
        depth = depth_16bit.astype(np.float32) / 65535.0 * 1000.0

        basename = basename_img
        out_img_path = os.path.join(out_img_dir, basename + ".jpg")
        shutil.copyfile(img_path, out_img_path)
        np.save(os.path.join(out_depth_dir, basename + ".npy"), depth)
        np.savez(
            os.path.join(out_cam_dir, basename + ".npz"), intrinsics=intrins, pose=pose
        )
    return len(rgbs)


def process_split(split_dir, out_split_dir, sequences):
    """Process the selected sequences in filename order."""
    frame_count = 0
    for seq in tqdm(
        sequences, desc=f"Processing sequences in {os.path.basename(split_dir)}"
    ):
        seq_dir = os.path.join(split_dir, seq)
        out_seq_dir = os.path.join(out_split_dir, seq)
        frame_count += process_sequence(seq_dir, out_seq_dir)
    return frame_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="PointOdyssey root containing train/.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="train")
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    split = args.input_dir / args.split
    if not split.is_dir():
        raise FileNotFoundError(f"PointOdyssey split not found: {split}")
    sequences = sorted(path.name for path in split.iterdir() if path.is_dir())
    if not sequences:
        raise ValueError(f"No PointOdyssey sequences in {split}")
    output = prepare_output(args.input_dir, args.output_dir)
    frame_count = process_split(str(split), str(output / args.split), sequences)
    print(f"Prepared {len(sequences)} PointOdyssey sequences ({frame_count} frames) in {output}")


if __name__ == "__main__":
    main()
