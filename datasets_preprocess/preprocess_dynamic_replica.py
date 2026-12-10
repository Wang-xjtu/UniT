# Adapted from CUT3R dataset preprocessing; see licenses/CUT3R.txt.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_dynamic_replica.py

"""Prepare Dynamic Replica from its compressed frame annotations.

Output is <split>/<sequence>/<camera>/{rgb,depth,cam}; depth is metric
camera-z and camera NPZ files contain intrinsics and camera-to-world poses.
"""

import argparse
from collections import defaultdict
import gzip
import json
from multiprocessing import Pool
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm

from datasets_preprocess.common import prepare_output


def load_depth(path):
    """Decode the float16 bit pattern stored in a 16-bit depth PNG."""
    with Image.open(path) as depth_image:
        return (
            np.frombuffer(np.array(depth_image, dtype=np.uint16), dtype=np.float16)
            .astype(np.float32)
            .reshape((depth_image.size[1], depth_image.size[0]))
        )


def camera_parameters(viewpoint, image_size):
    """Convert annotation NDC intrinsics and camera axes to the prepared format."""
    principal_point = torch.tensor(viewpoint["principal_point"], dtype=torch.float)
    focal_length = torch.tensor(viewpoint["focal_length"], dtype=torch.float)
    half_image_size_wh = torch.tensor(list(reversed(image_size)), dtype=torch.float) / 2.0
    format_name = viewpoint["intrinsics_format"].lower()
    if format_name == "ndc_norm_image_bounds":
        rescale = half_image_size_wh
    elif format_name == "ndc_isotropic":
        rescale = half_image_size_wh.min()
    else:
        raise ValueError(f"Unknown Dynamic Replica intrinsics format: {format_name}")
    principal_point_px = half_image_size_wh - principal_point * rescale
    focal_length_px = focal_length * rescale
    R = torch.tensor(viewpoint["R"], dtype=torch.float)
    T = torch.tensor(viewpoint["T"], dtype=torch.float)
    R = R.clone()
    T = T.clone()
    T[..., :2] *= -1
    R[..., :, :2] *= -1
    return R.T, T, focal_length_px, principal_point_px


def process_camera(task):
    split_dir, output, sequence, camera, annotations = task
    if not annotations:
        raise ValueError(f"No Dynamic Replica frames for {sequence}/{camera}")
    destination = output / split_dir.name / sequence / camera
    image_out, depth_out, camera_out = (destination / name for name in ["rgb", "depth", "cam"])
    for folder in [image_out, depth_out, camera_out]:
        folder.mkdir(parents=True)
    for frame in annotations:
        image_path = split_dir / frame["image"]["path"]
        depth_path = split_dir / frame["depth"]["path"]
        if not image_path.is_file() or not depth_path.is_file():
            raise FileNotFoundError(f"Dynamic Replica frame missing: {image_path}, {depth_path}")
        depth = load_depth(depth_path)
        R, t, focal, principal = camera_parameters(frame["viewpoint"], frame["image"]["size"])
        K = np.eye(3)
        K[0, 0], K[1, 1] = focal[0].item(), focal[1].item()
        K[0, 2], K[1, 2] = principal[0].item(), principal[1].item()
        pose = np.eye(4)
        pose[:3, :3] = R.numpy().T
        pose[:3, 3] = -R.numpy().T @ t.numpy()
        timestamp = frame["frame_timestamp"]
        shutil.copy(image_path, image_out / f"{timestamp}.png")
        np.save(depth_out / f"{timestamp}.npy", depth)
        np.savez(camera_out / f"{timestamp}.npz", intrinsics=K, pose=pose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Dataset root containing train/.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "valid", "test"], default="train")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    split_dir = args.input_dir / args.split
    annotation_path = split_dir / f"frame_annotations_{args.split}.jgz"
    with gzip.open(annotation_path, "rt", encoding="utf8") as stream:
        annotations = json.load(stream)
    sequences = defaultdict(lambda: defaultdict(list))
    for frame in annotations:
        sequences[frame["sequence_name"]][frame["camera_name"]].append(frame)
    if not sequences:
        raise ValueError(f"No Dynamic Replica sequences in {annotation_path}")
    for sequence, cameras in sequences.items():
        for camera in ["left", "right"]:
            if not cameras[camera]:
                raise ValueError(f"No frames for Dynamic Replica {sequence}/{camera} in {annotation_path}")
    output = prepare_output(args.input_dir, args.output_dir)
    tasks = [(split_dir, output, sequence, camera, cameras[camera])
             for sequence, cameras in sequences.items() for camera in ["left", "right"]]
    if args.workers == 1:
        for task in tqdm(tasks, desc="Sequence cameras"):
            process_camera(task)
    else:
        with Pool(processes=args.workers) as pool:
            list(tqdm(pool.imap(process_camera, tasks), total=len(tasks), desc="Sequence cameras"))
    frame_count = sum(len(task[-1]) for task in tasks)
    print(f"Prepared {len(tasks)} Dynamic Replica camera sequences ({frame_count} frames) in {output}")


if __name__ == "__main__":
    main()
