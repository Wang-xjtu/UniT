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
from training.data.base_dataset import BaseDataset

CAMERA_TYPES = [
    "kinect_000",
    "kinect_001",
    "kinect_002",
    "kinect_003",
    "kinect_004",
    "kinect_005",
    "kinect_005",
    "kinect_006",
    "kinect_007",
    "kinect_008",
    "kinect_009",
]


class HuMManDataset(BaseDataset):
    """Load prepared HuMMan sequences for grouped geometry training."""

    def __init__(
        self,
        common_conf,
        split: str = "train",
        root_dir: str | None = None,
        min_num_images: int = 24,
        len_train: int = 100000,
        len_test: int = 10000,
        expand_ratio: float = 8.0,
    ):
        """
        Args:
            common_conf: Configuration object with common settings.
            split (str): Dataset split, either 'train' or 'test'.
            root_dir (str): Root of the prepared dataset.
            min_num_images (int): Minimum number of images per sequence.
            len_train (int): Sampling weight in the training mixture.
            len_test (int): Length of the test dataset.
            expand_ratio (float): Temporal sampling window relative to sequence length.
        """
        super().__init__(common_conf=common_conf)
        if root_dir is None:
            raise ValueError("root_dir must point to the prepared HuMMan dataset")

        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.inside_random = common_conf.inside_random
        self.allow_duplicate_img = common_conf.allow_duplicate_img

        self.expand_ratio = expand_ratio
        self.root_dir = root_dir
        self.min_num_images = min_num_images

        if split == "train":
            self.len_train = len_train
        elif split == "test":
            self.len_train = len_test
        else:
            raise ValueError(f"Invalid split: {split}")

        # Load or generate sequence list
        txt_path = osp.join(self.root_dir, "sequence_list.txt")
        if osp.exists(txt_path):
            with open(txt_path, "r") as f:
                sequence_list = [line.strip() for line in f.readlines()]
        else:
            # Enumerate prepared sequences without modifying the dataset.
            sequence_list = [
                scene
                for scene in os.listdir(self.root_dir)
                if osp.isdir(osp.join(self.root_dir, scene))
            ]
            sequence_list = sorted(sequence_list)

        self.sequence_list = sequence_list
        self.sequence_list_len = len(self.sequence_list)

        status = "Training" if self.training else "Testing"
        logging.info(
            f"{status}: HuMMan: Real size = {self.sequence_list_len}, Selected size: {len(self)}"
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
        image_names, num_images = get_metadata(seq_dir)

        # data sampling
        if ids is None:
            ids = np.random.choice(
                num_images, img_per_seq, replace=self.allow_duplicate_img
            )

        group_num = np.random.randint(1, img_per_seq + 1)  # [1, S]

        if self.get_nearby:
            ids = self.get_nearby_ids(ids, num_images, group_num, self.expand_ratio)

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        cam_points = []
        extrinsics = []
        wor_points = []
        point_masks = []
        ray2depth1s = []
        original_sizes = []

        mask_bg = np.random.uniform(0.0, 1.0) < 0.5
        for image_idx in ids:
            basename = image_names[image_idx]
            camera_type = np.random.choice(CAMERA_TYPES)
            image_filepath = osp.join(seq_dir, camera_type, "img", basename + ".png")
            depth_filepath = osp.join(seq_dir, camera_type, "depth", basename + ".png")
            mask_filepath = osp.join(seq_dir, camera_type, "mask", basename + ".png")

            image = read_image_cv2(image_filepath)
            depth_map = (
                cv2.imread(depth_filepath, cv2.IMREAD_UNCHANGED).astype(np.float32)
                / 1000.0
            )  # convert mm to m
            depth_map = np.nan_to_num(depth_map, nan=0, posinf=0, neginf=0)

            depth_map = threshold_depth_map(depth_map, max_percentile=98)

            # median filter
            depth_filter = cv2.medianBlur(depth_map.astype(np.float32), ksize=3)
            depth_map = np.where(depth_map > 0, depth_filter, 0.0)

            depth_raw = depth_map.copy()  # Retain unmasked depth for the foreground-empty fallback.

            if mask_bg:
                mask_map = cv2.imread(mask_filepath, cv2.IMREAD_GRAYSCALE) > 128
                if mask_map.mean() > 0.001:  # Use the foreground only when it covers at least 0.1%.
                    depth_map[~mask_map] = 0.0

            assert (
                image.shape[:2] == depth_map.shape
            ), f"Image and depth shape mismatch: {image.shape[:2]} vs {depth_map.shape}"

            original_size = np.array(image.shape[:2])

            # load camera parameters
            with open(osp.join(seq_dir, camera_type, "camera.json"), "r") as f:
                cam = json.load(f)
            intri_opencv = np.array(cam["K"], dtype=np.float32).reshape(3, 3)
            extri_opencv = np.eye(4, dtype=np.float32)
            extri_opencv[:3, :3] = np.array(cam["R"], dtype=np.float32).reshape(3, 3)
            extri_opencv[:3, 3] = np.array(cam["T"], dtype=np.float32)
            extri_opencv = extri_opencv[:3]

            out = self.process_one_image(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                original_size,
                target_image_shape,
            )
            if float(out[4].mean()) < 0.001:  # use all depth when invalid < 0.1%
                out = self.process_one_image(
                    image,
                    depth_raw,
                    extri_opencv,
                    intri_opencv,
                    original_size,
                    target_image_shape,
                )
            (
                image,
                cam_coords_points,
                extri_opencv,
                wor_coords_points,
                point_mask,
                ray2depth1,
            ) = out

            if (image.shape[:2] != target_image_shape).any():
                logging.error(
                    f"Wrong shape for {seq_name}: expected {target_image_shape}, got {image.shape[:2]}"
                )
                continue

            images.append(image)
            cam_points.append(cam_coords_points)
            extrinsics.append(extri_opencv)
            wor_points.append(wor_coords_points)
            point_masks.append(point_mask)
            ray2depth1s.append(ray2depth1)
            original_sizes.append(original_size)

        set_name = "Humman"
        batch = {
            "seq_name": set_name + "_" + seq_name,
            "ids": ids,
            "group_num": group_num,
            "frame_num": len(extrinsics),
            "images": images,
            "extrinsics": extrinsics,
            "cam_points": cam_points,
            "wor_points": wor_points,
            "point_masks": point_masks,
            "ray2depth1s": ray2depth1s,
            "original_sizes": original_sizes,
            "is_synthetic": False,
        }
        return batch


def get_metadata(seq_dir):
    meta_path = osp.join(seq_dir, "scenes.json")

    if osp.exists(meta_path):
        with open(meta_path, "r") as f:
            metadata = json.load(f)
    else:
        image_names = sorted(
            [
                f[:-4]
                for f in os.listdir(osp.join(seq_dir, "kinect_000", "img"))
                if f.endswith(".png")
            ]
        )
        metadata = {
            "image_names": image_names,
            "num_images": len(image_names),
        }

    return metadata["image_names"], metadata["num_images"]
