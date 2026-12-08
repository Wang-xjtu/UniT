# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE.txt file in the root directory of this source tree.

import os.path as osp
import logging
import random
import json

import cv2
import numpy as np

from training.data.dataset_util import read_image_cv2
from training.data.base_dataset import BaseDataset


class ScanNetPPDataset(BaseDataset):
    """Load prepared ScanNet++ sequences for grouped geometry training."""

    def __init__(
        self,
        common_conf,
        split: str = "train",
        root_dir: str | None = None,
        len_train: int = 100000,
        len_test: int = 10000,
        expand_ratio: float = 8.0,
    ):
        """Prepared undistorted DSLR images/depths and Nerfstudio metadata.

        Depth PNGs store millimeters; prepared poses require axis conversion.
        """
        super().__init__(common_conf=common_conf)
        if root_dir is None:
            raise ValueError("root_dir must point to the prepared ScanNet++ dataset")

        self.training = common_conf.training
        self.get_nearby = common_conf.get_nearby
        self.inside_random = common_conf.inside_random
        self.allow_duplicate_img = common_conf.allow_duplicate_img

        self.expand_ratio = expand_ratio
        self.root_dir = root_dir

        if split == "train":
            self.split = "train"
            self.len_train = len_train
        elif split == "valid":
            self.split = "val"
            self.len_train = len_test
        elif split == "test":
            self.split = "test"
            self.len_train = len_test
        else:
            raise ValueError(f"Invalid split: {split}")

        # Read a prepared index, or enumerate existing sequences.
        if self.split in ["train", "val"]:
            txt_path = osp.join(self.root_dir, "splits", f"nvs_sem_{self.split}.txt")
        else:
            txt_path = osp.join(self.root_dir, "splits", f"nvs_{self.split}.txt")

        if osp.exists(txt_path):
            with open(txt_path, "r") as f:
                sequence_list = [line.strip() for line in f.readlines()]
        else:
            raise ValueError(f"Sequence list not exist in {txt_path}")

        if not sequence_list or not any(sequence_list):
            raise ValueError(
                f"{type(self).__name__}: no prepared sequences found in {self.root_dir}"
            )

        self.sequence_list = sequence_list
        self.sequence_list_len = len(self.sequence_list)

        status = "Training" if self.training else "Testing"
        logging.info(
            f"{status}: Scannet++: Real size = {self.sequence_list_len}, Selected size: {len(self)}"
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
        seq_dir = osp.join(self.root_dir, "data", seq_name, "dslr")
        with open(
            osp.join(seq_dir, "nerfstudio", "transforms_undistorted.json"), "r"
        ) as f:
            data = json.load(f)
            frames = data["frames"]
            image_names = [fr["file_path"][:-4] for fr in frames]
            trajectories = [fr["transform_matrix"] for fr in frames]
            K = np.array(
                [
                    [float(data["fl_x"]), 0.0, float(data["cx"])],
                    [0.0, float(data["fl_y"]), float(data["cy"])],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            num_images = len(image_names)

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
            ids = self.get_nearby_ids(ids, num_images, group_num, self.expand_ratio)

        target_image_shape = self.get_target_shape(aspect_ratio)

        images = []
        cam_points = []
        extrinsics = []
        wor_points = []
        point_masks = []
        ray2depth1s = []

        for image_idx in ids:
            intri_opencv = np.copy(K)
            basename = image_names[image_idx]
            image_filepath = osp.join(
                seq_dir, "resized_undistorted_images", basename + ".JPG"
            )
            depth_filepath = osp.join(
                seq_dir, "resized_undistorted_depths", basename + ".png"
            )

            image = read_image_cv2(image_filepath)
            raw_depth = cv2.imread(depth_filepath, cv2.IMREAD_UNCHANGED)
            if raw_depth is None:
                raise ValueError(
                    f"{type(self).__name__}: could not read depth image for "
                    f"sequence {seq_name!r}, frame {image_idx} ({depth_filepath})"
                )
            depth_map = raw_depth.astype(np.float32)
            depth_map = depth_map / 1000.0
            depth_map = np.nan_to_num(depth_map, nan=0, posinf=0, neginf=0)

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
            pose = np.array(trajectories[image_idx], dtype=np.float32)
            # Convert the prepared camera-to-world pose to OpenCV world-to-camera.
            extri_opencv = c2w_ns_to_w2c_colmap(pose)
            extri_opencv = extri_opencv[:3]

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

        set_name = "scannetpp"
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


def c2w_ns_to_w2c_colmap(c2w_ns: np.ndarray) -> np.ndarray:
    """Convert prepared Nerfstudio camera-to-world poses to COLMAP world-to-camera."""
    M = c2w_ns.copy()
    # Undo the axis changes used when preparing the camera poses.
    M[2, :] *= -1
    M = M[np.array([1, 0, 2, 3]), :]
    M[0:3, 1:3] *= -1
    # Invert the restored camera-to-world pose.
    w2c = np.linalg.inv(M)
    return w2c
