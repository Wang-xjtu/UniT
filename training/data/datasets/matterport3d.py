# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE.txt file in the root directory of this source tree.

import os
import os.path as osp
import logging
import random
import json

import cv2
import numpy as np

from training.data.dataset_util import read_image_cv2, threshold_depth_map
from unit.utils.geometry import closed_form_inverse_se3
from training.data.base_dataset import BaseDataset


class Matterport3DDataset(BaseDataset):
    """Load prepared Matterport3D sequences for grouped geometry training."""

    def __init__(
        self,
        common_conf,
        split: str = "train",
        root_dir: str | None = None,
        len_train: int = 100000,
        len_test: int = 10000,
        expand_ratio: float = 8.0,
    ):
        """Prepared rgb/*.png, depth/*.npy and cam/*.npz sequences.

        Depth is camera-z in meters; camera files store camera-to-world poses.
        """
        super().__init__(common_conf=common_conf)
        if root_dir is None:
            raise ValueError("root_dir must point to the prepared Matterport3D dataset")

        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.inside_random = common_conf.inside_random
        self.allow_duplicate_img = common_conf.allow_duplicate_img

        self.expand_ratio = expand_ratio
        self.root_dir = root_dir

        if split == "train":
            self.len_train = len_train
        elif split == "test":
            self.len_train = len_test
        else:
            raise ValueError(f"Invalid split: {split}")

        # Read a prepared index, or enumerate existing sequences.
        txt_path = osp.join(self.root_dir, "sequence_list.txt")
        if osp.exists(txt_path):
            with open(txt_path, "r") as f:
                sequence_list = [line.strip() for line in f.readlines()]
        else:
            # Enumerate prepared sequences without modifying the dataset.
            sequence_list = [
                d
                for d in os.listdir(self.root_dir)
                if osp.isdir(osp.join(self.root_dir, d))
            ]
            sequence_list = sorted(sequence_list)

        if not sequence_list or not any(sequence_list):
            raise ValueError(
                f"{type(self).__name__}: no prepared sequences found in {self.root_dir}"
            )

        self.sequence_list = sequence_list
        self.sequence_list_len = len(self.sequence_list)

        status = "Training" if self.training else "Testing"
        logging.info(
            f"{status}: Matterport3D: Real size = {self.sequence_list_len}, Selected size: {len(self)}"
        )

    def get_data(
        self,
        seq_index: int = None,
        img_per_seq: int = None,
        seq_name: str = None,
        ids: list = None,
        aspect_ratio: float = 1.0,
    ) -> dict:
        """Read sampled RGB frames, point-map supervision and world-to-camera poses."""
        if self.inside_random:
            seq_index = random.randint(0, self.sequence_list_len - 1)

        if seq_name is None:
            seq_name = self.sequence_list[seq_index]

        # get metadata
        seq_dir = osp.join(self.root_dir, seq_name)
        image_names, num_images, overlap = get_metadata(seq_dir)

        # Sample frame indices before drawing their causal group size.
        if num_images < 1:
            raise ValueError(
                f"{type(self).__name__}: no prepared frames in sequence "
                f"{seq_name!r} under {self.root_dir}"
            )

        if ids is None:
            ids = np.random.choice(
                num_images, img_per_seq, replace=self.allow_duplicate_img
            )

        group_num = np.random.randint(1, img_per_seq + 1)  # [1, S]

        if self.get_nearby:
            ids = get_nearby_ids_mp3d(ids, overlap, group_num)

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        cam_points = []
        extrinsics = []
        wor_points = []
        point_masks = []
        ray2depth1s = []

        for image_idx in ids:
            basename = image_names[image_idx]
            image_filepath = osp.join(seq_dir, "rgb", basename + ".png")
            depth_filepath = osp.join(seq_dir, "depth", basename + ".npy")

            image = read_image_cv2(image_filepath)
            depth_map = np.load(depth_filepath).astype(np.float32)
            depth_map = np.nan_to_num(depth_map, nan=0, posinf=0, neginf=0)
            depth_map = threshold_depth_map(depth_map, max_percentile=98)

            # median filter
            depth_filter = cv2.medianBlur(depth_map.astype(np.float32), ksize=3)
            depth_map = np.where(depth_map > 0, depth_filter, 0.0)
            if image.shape[:2] != depth_map.shape:
                raise ValueError(
                    f"{type(self).__name__}: RGB/depth shape mismatch in "
                    f"sequence {seq_name!r}, frame {image_idx}: "
                    f"{image.shape[:2]} vs {depth_map.shape} ({image_filepath})"
                )

            original_size = np.array(image.shape[:2])

            # Process camera matrices
            camera_filepath = osp.join(seq_dir, "cam", basename + ".npz")
            camera_params = np.load(camera_filepath)
            pose = camera_params["pose"].astype(np.float32)
            # Convert the prepared camera-to-world pose to OpenCV world-to-camera.
            extri_opencv = closed_form_inverse_se3(pose[None])[0]
            extri_opencv = extri_opencv[:3]

            intri_opencv = camera_params["intrinsics"].astype(np.float32)

            (
                image,
                cam_coords_points,
                extri_opencv,
                wor_coords_points,
                point_mask,
                ray2depth1,
            ) = self.process_one_image(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                original_size,
                target_image_shape,
            )

            if (image.shape[:2] != target_image_shape).any():
                raise ValueError(
                    f"{type(self).__name__}: processed frame shape mismatch in "
                    f"sequence {seq_name!r}, frame {image_idx}: expected "
                    f"{tuple(target_image_shape)}, got {image.shape[:2]} "
                    f"({image_filepath})"
                )

            images.append(image)
            cam_points.append(cam_coords_points)
            extrinsics.append(extri_opencv)
            wor_points.append(wor_coords_points)
            point_masks.append(point_mask)
            ray2depth1s.append(ray2depth1)

        set_name = "matterport3d"
        batch = {
            "seq_name": set_name + "_" + seq_name,
            "ids": ids,
            "group_num": group_num,
            "images": images,
            "extrinsics": extrinsics,
            "cam_points": cam_points,
            "wor_points": wor_points,
            "point_masks": point_masks,
            "ray2depth1s": ray2depth1s,
            "is_synthetic": False,
        }
        return batch


def get_metadata(seq_dir):
    meta_path = osp.join(seq_dir, "scenes.json")
    overlap = np.load(osp.join(seq_dir, "overlap.npy"))

    if osp.exists(meta_path):
        with open(meta_path, "r") as f:
            metadata = json.load(f)
    else:
        image_names = sorted(
            [f[:-4] for f in os.listdir(osp.join(seq_dir, "rgb")) if f.endswith(".png")]
        )

        metadata = {
            "image_names": image_names,
            "num_images": len(image_names),
        }

    return metadata["image_names"], metadata["num_images"], overlap


def get_nearby_ids_mp3d(
    ids,
    overlap,
    group_num,
):
    """
    Sample a sequence of nearby image ids based on overlap statistics.

    Args:
        ids (array-like): Candidate image ids (only length is used here).
        overlap (ndarray): Array of shape (M, 3), each row is [src_id, dst_id, score].
        group_num (int): Group size for intra-group random shuffling.

    Returns:
        np.ndarray: Array of length len(ids), where the first element is a
                    starting id that has valid overlaps, followed by its
                    nearby ids (possibly with repetition).
    """
    if len(ids) == 0:
        raise ValueError("No IDs provided.")

    ids = np.asarray(ids)
    total_ids = len(ids)

    # Find a starting id within `ids` that has valid overlaps.
    start_idx_idx = 0
    start_idx = ids[start_idx_idx]

    overlap_sel = np.array([])
    while len(overlap_sel) <= 0:
        sel_img_idx = np.where(overlap[:, 0] == start_idx)[0]
        overlap_sel = overlap[sel_img_idx]
        # Keep overlaps with a score in (0.01, 1)
        overlap_sel = overlap_sel[(overlap_sel[:, 2] > 0.01) & (overlap_sel[:, 2] < 1)]
        if len(overlap_sel) <= 0:
            start_idx_idx += 1
            if start_idx_idx < total_ids:
                start_idx = ids[start_idx_idx]
            else:
                # If no valid starting id found, just use the first id
                overlap_sel = np.array(
                    [[start_idx, start_idx, 1.0]], dtype=overlap.dtype
                )
                break

    # Initial sampling from the neighbors of the starting id
    result_ids = np.random.choice(
        overlap_sel[:, 1],
        size=min(len(overlap_sel), total_ids - 1),
        replace=True,
    )

    # Try to expand the set by recursively exploring neighbors
    max_trials = 10 * total_ids
    trials = 0
    while len(result_ids) < total_ids - 1 and trials < max_trials:
        trials += 1
        # Randomly pick a current id from the result set
        current_idx = np.random.choice(result_ids, size=1)[0]
        # Get neighbors of the current id
        sel_img_idx = np.where(overlap[:, 0] == current_idx)[0]
        overlap_sel = overlap[sel_img_idx]
        overlap_sel = overlap_sel[(overlap_sel[:, 2] > 0.01) & (overlap_sel[:, 2] < 1)]
        current_overlap_ids = overlap_sel[:, 1]

        if len(current_overlap_ids) == 0:
            # If the current id has no valid overlaps, skip it
            continue

        # Number of additional ids required
        need = total_ids - 1 - len(result_ids)
        # Randomly sample neighbors and append to the result set
        current_result = np.random.choice(
            current_overlap_ids,
            size=min(len(current_overlap_ids), need),
            replace=True,
        )
        result_ids = np.concatenate([result_ids, current_result])

    # If still not enough, pad by re-sampling from the current result set
    if len(result_ids) < total_ids - 1:
        current_result = np.random.choice(
            result_ids,
            size=total_ids - 1 - len(result_ids),
            replace=True,
        )
        result_ids = np.concatenate([result_ids, current_result])

    # Insert the starting id at the beginning
    result_ids = np.insert(result_ids, 0, start_idx)

    result_ids = result_ids.astype(int)

    # Random shuffle inside each group of size `group_num`
    for i in range(0, total_ids, group_num):
        end = min(i + group_num, total_ids)
        np.random.shuffle(result_ids[i:end])

    return result_ids.copy()
