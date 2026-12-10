# Adapted from CUT3R dataset preprocessing; see licenses/CUT3R.txt.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_tartanair.py

"""Prepare the left cameras of unpacked TartanAir training environments.

Output is <environment>/<difficulty>/<sequence>/*_{rgb.png,depth.npy,cam.npz}.
Depth stays in meters; camera poses are converted to OpenCV camera-to-world.
"""

import argparse
import os
import os.path as osp
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

from datasets_preprocess.common import prepare_output

def find_sequences(root):
    """Keep the original environment/difficulty order when discovering sequences."""
    sequences = []
    for environment in sorted(path for path in root.iterdir() if path.is_dir()):
        for difficulty in ["Easy", "Hard"]:
            folder = environment / difficulty
            if not folder.is_dir():
                continue
            sequences.extend(
                (environment.name, difficulty, sequence.name)
                for sequence in folder.iterdir() if sequence.is_dir()
            )
    return sequences


def process_dataset(rootdir, outdir, sequences):
    frame_count = 0
    for env, difficulty, subscene in tqdm(sequences, desc="TartanAir sequences"):
        frame_dir = osp.join(rootdir, env, difficulty, subscene)
        rgb_dir = osp.join(frame_dir, "image_left")
        depth_dir = osp.join(frame_dir, "depth_left")
        pose_txt = osp.join(frame_dir, "pose_left.txt")

        if not (
            osp.isdir(rgb_dir) and osp.isdir(depth_dir) and osp.isfile(pose_txt)
        ):
            raise FileNotFoundError(f"Incomplete TartanAir sequence: {frame_dir}")

        intrinsics = np.array(
            [[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

        poses = np.loadtxt(pose_txt)
        if poses.ndim == 1:
            poses = poses[None, :]
        frame_num = len(poses)
        if poses.size == 0:
            raise ValueError(f"No TartanAir camera poses in {pose_txt}")
        if poses.ndim != 2 or poses.shape[1] != 7:
            raise ValueError(f"Expected seven pose values per TartanAir frame: {pose_txt}")

        if not (
            len(os.listdir(rgb_dir)) == len(os.listdir(depth_dir)) == frame_num
        ):
            raise ValueError(f"Inconsistent TartanAir RGB/depth/pose counts: {frame_dir}")

        out_scene = osp.join(outdir, env, difficulty, subscene)
        os.makedirs(out_scene, exist_ok=True)

        for i in range(frame_num):
            rgb_path = osp.join(rgb_dir, f"{i:06d}_left.png")
            out_rgb_path = osp.join(out_scene, f"{i:06d}_rgb.png")
            depth_path = osp.join(depth_dir, f"{i:06d}_left_depth.npy")
            out_depth_path = osp.join(out_scene, f"{i:06d}_depth.npy")

            if not (osp.isfile(rgb_path) and osp.isfile(depth_path)):
                raise FileNotFoundError(f"Missing TartanAir frame: {rgb_path}, {depth_path}")

            x, y, z, qx, qy, qz, qw = poses[i]
            rotation = R.from_quat([qx, qy, qz, qw]).as_matrix()
            c2w = np.eye(4, dtype=np.float32)
            c2w[:3, :3] = rotation.astype(np.float32)
            c2w[:3, 3] = [x, y, z]
            w2c = np.linalg.inv(c2w)
            # Map source camera axes to OpenCV before saving camera-to-world.
            w2c = w2c[[1, 2, 0, 3]]
            c2w = np.linalg.inv(w2c).astype(np.float32)

            shutil.copy(rgb_path, out_rgb_path)
            shutil.copy(depth_path, out_depth_path)

            np.savez(
                osp.join(out_scene, f"{i:06d}_cam.npz"),
                camera_pose=c2w,
                camera_intrinsics=intrinsics,
            )
            frame_count += 1
    return frame_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Training environments with Easy/Hard sequences.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    sequences = find_sequences(args.input_dir)
    if not sequences:
        raise ValueError(f"No TartanAir Easy/Hard sequences in {args.input_dir}")
    output = prepare_output(args.input_dir, args.output_dir)
    frame_count = process_dataset(str(args.input_dir), str(output), sequences)
    print(f"Prepared {len(sequences)} TartanAir sequences ({frame_count} frames) in {output}")


if __name__ == "__main__":
    main()
