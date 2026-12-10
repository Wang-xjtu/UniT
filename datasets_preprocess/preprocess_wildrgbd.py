#!/usr/bin/env python3
# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_wildrgbd.py

"""Prepare official WildRGB-D training sequences and synchronized geometry.

Output category/sequence contains rgb, depth, masks and per-frame metadata.
Depth PNGs keep the source millimeter units; camera poses are camera-to-world.
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
from pathlib import Path
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
from tqdm import tqdm

from datasets_preprocess.common import prepare_output
from datasets_preprocess.utils import cropping


def get_set_list(category_dir, split):
    listfiles = ["camera_eval_list.json", "nvs_list.json"]

    sequences_all = {s: {k: set() for k in listfiles} for s in ["train", "val"]}
    for listfile in listfiles:
        with open(osp.join(category_dir, listfile)) as f:
            subset_lists_data = json.load(f)
            for s in ["train", "val"]:
                sequences_all[s][listfile].update(subset_lists_data[s])
    train_intersection = set.intersection(*list(sequences_all["train"].values()))
    if split == "train":
        return train_intersection
    else:
        all_seqs = set.union(
            *list(sequences_all["train"].values()), *list(sequences_all["val"].values())
        )
        return all_seqs.difference(train_intersection)


def prepare_sequences(
    category,
    wildrgbd_dir,
    output_dir,
    img_size,
    split,
    max_num_sequences_per_object,
    output_num_frames,
    seed,
):
    random.seed(seed)
    category_dir = osp.join(wildrgbd_dir, category)
    category_output_dir = osp.join(output_dir, category)
    sequences_all = get_set_list(category_dir, split)
    sequences_all = sorted(sequences_all)

    for seq_name in sequences_all:
        scene_dir = osp.join(category_dir, seq_name)
        if not os.path.isdir(scene_dir):
            raise FileNotFoundError(f"WildRGB-D split lists a missing sequence: {scene_dir}")
    if len(sequences_all) <= max_num_sequences_per_object:
        selected_sequences = sequences_all
    else:
        selected_sequences = random.sample(sequences_all, max_num_sequences_per_object)

    selected_sequences_numbers_dict = {}
    for seq_name in tqdm(selected_sequences, leave=False):
        scene_dir = osp.join(category_dir, seq_name)
        scene_output_dir = osp.join(category_output_dir, seq_name)
        with open(osp.join(scene_dir, "metadata"), "r") as f:
            metadata = json.load(f)

        K = np.array(metadata["K"]).reshape(3, 3).T
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        w, h = metadata["w"], metadata["h"]

        camera_intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        camera_to_world_path = os.path.join(scene_dir, "cam_poses.txt")
        camera_to_world_content = np.atleast_2d(np.genfromtxt(camera_to_world_path))
        if camera_to_world_content.shape[1] != 17 or not np.isfinite(camera_to_world_content).all():
            raise ValueError(f"WildRGB-D poses require a frame index and finite 4x4 matrix: {camera_to_world_path}")
        camera_to_world = camera_to_world_content[:, 1:].reshape(-1, 4, 4)

        frame_idx = camera_to_world_content[:, 0]
        num_frames = frame_idx.shape[0]
        if num_frames < output_num_frames:
            raise ValueError(
                f"WildRGB-D sequence {scene_dir} has {num_frames} poses, "
                f"but --frames requests {output_num_frames}"
            )
        if not np.all(frame_idx == np.arange(num_frames)):
            raise ValueError(f"WildRGB-D poses must have contiguous frame indices: {camera_to_world_path}")


        selected_frames = (
            np.round(np.linspace(0, num_frames - 1, output_num_frames))
            .astype(int)
            .tolist()
        )
        selected_sequences_numbers_dict[seq_name] = selected_frames

        for frame_id in tqdm(selected_frames):
            depth_path = os.path.join(scene_dir, "depth", f"{frame_id:0>5d}.png")
            masks_path = os.path.join(scene_dir, "masks", f"{frame_id:0>5d}.png")
            rgb_path = os.path.join(scene_dir, "rgb", f"{frame_id:0>5d}.png")

            for required in (rgb_path, masks_path, depth_path):
                if not osp.isfile(required):
                    raise FileNotFoundError(f"WildRGB-D required frame asset not found: {required}")
            with PIL.Image.open(rgb_path) as image:
                input_rgb_image = image.convert("RGB")
            input_mask = plt.imread(masks_path)
            input_depthmap = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
            if input_depthmap is None:
                raise ValueError(f"Could not decode WildRGB-D depth: {depth_path}")
            input_depthmap = input_depthmap.astype(np.float64)
            if (input_depthmap.ndim != 2 or input_mask.shape != input_depthmap.shape
                    or input_rgb_image.size != input_depthmap.shape[::-1]):
                raise ValueError(f"WildRGB-D RGB/depth/mask sizes disagree in {scene_dir!r}, frame {frame_id}")
            depth_mask = np.stack((input_depthmap, input_mask), axis=-1)
            H, W = input_depthmap.shape

            min_margin_x = min(cx, W - cx)
            min_margin_y = min(cy, H - cy)

            # Center the crop on the principal point and transform RGB/depth/mask together.
            l, t = int(cx - min_margin_x), int(cy - min_margin_y)
            r, b = int(cx + min_margin_x), int(cy + min_margin_y)
            crop_bbox = (l, t, r, b)
            input_rgb_image, depth_mask, input_camera_intrinsics = (
                cropping.crop_image_depthmap(
                    input_rgb_image, depth_mask, camera_intrinsics, crop_bbox
                )
            )

            # Preserve the source resize rule: short side >= 3/4 target, long side >= target.
            scale_final = ((img_size * 3 // 4) / min(H, W)) + 1e-8
            output_resolution = np.floor(np.array([W, H]) * scale_final).astype(int)
            if max(output_resolution) < img_size:
                # let's put the max dimension to img_size
                scale_final = (img_size / max(H, W)) + 1e-8
                output_resolution = np.floor(np.array([W, H]) * scale_final).astype(int)

            input_rgb_image, depth_mask, input_camera_intrinsics = (
                cropping.rescale_image_depthmap(
                    input_rgb_image,
                    depth_mask,
                    input_camera_intrinsics,
                    output_resolution,
                )
            )
            input_depthmap = depth_mask[:, :, 0]
            input_mask = depth_mask[:, :, 1]

            camera_pose = camera_to_world[frame_id]

            # save crop images and depth, metadata
            save_img_path = os.path.join(
                scene_output_dir, "rgb", f"{frame_id:0>5d}.jpg"
            )
            save_depth_path = os.path.join(
                scene_output_dir, "depth", f"{frame_id:0>5d}.png"
            )
            save_mask_path = os.path.join(
                scene_output_dir, "masks", f"{frame_id:0>5d}.png"
            )
            os.makedirs(os.path.split(save_img_path)[0], exist_ok=True)
            os.makedirs(os.path.split(save_depth_path)[0], exist_ok=True)
            os.makedirs(os.path.split(save_mask_path)[0], exist_ok=True)

            input_rgb_image.save(save_img_path)
            if not cv2.imwrite(save_depth_path, input_depthmap.astype(np.uint16)):
                raise OSError(f"Could not write depth image: {save_depth_path}")
            if not cv2.imwrite(save_mask_path, (input_mask * 255).astype(np.uint8)):
                raise OSError(f"Could not write mask image: {save_mask_path}")

            save_meta_path = os.path.join(
                scene_output_dir, "metadata", f"{frame_id:0>5d}.npz"
            )
            os.makedirs(os.path.split(save_meta_path)[0], exist_ok=True)
            np.savez(
                save_meta_path,
                camera_intrinsics=input_camera_intrinsics,
                camera_pose=camera_pose,
            )

    return selected_sequences_numbers_dict


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Official WildRGB-D category directories")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sequences-per-object", type=int, default=50)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--target-size", type=int, default=518)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if min(args.sequences_per_object, args.frames, args.target_size) < 1:
        parser.error("Sequence count, frame count and target size must be positive")
    root = Path(args.input_dir).expanduser().resolve()
    categories = sorted(path.name for path in root.iterdir() if (path / "scenes").is_dir())
    if not categories:
        raise ValueError(f"No WildRGB-D categories containing scenes/ found: {root}")
    destination = prepare_output(root, args.output_dir)
    selected = {}
    sequences = []
    # The two official split lists must both classify a training sequence as train.
    for category in categories:
        chosen = prepare_sequences(
            category, str(root), str(destination), args.target_size, "train",
            args.sequences_per_object, args.frames,
            args.seed + int("category".encode("ascii").hex(), 16),
        )
        selected[category] = chosen
        sequences.extend(f"{category}/{name}" for name in chosen)
    if not sequences:
        raise ValueError("No eligible WildRGB-D training sequences were produced")
    (destination / "selected_seqs_train.json").write_text(json.dumps(selected, indent=2))
    (destination / "sequence_list.txt").write_text("\n".join(sequences) + "\n")


if __name__ == "__main__":
    main()
