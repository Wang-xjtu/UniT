# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE.txt file in the root directory of this source tree.

import numpy as np
from PIL import Image, ImageFile

from training.data.augmentation import mask_sampling
from torch.utils.data import Dataset
from training.data.dataset_util import (
    crop_image_depth_and_intrinsic_by_pp,
    resize_image_depth_and_intrinsic,
    rotate_90_degrees,
)
from training.data.geometry import depth_to_world_coords_points_ray2depth1

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True


class BaseDataset(Dataset):
    """Shared spatial augmentation, supervision geometry and grouped frame sampling."""

    def __init__(
        self,
        common_conf,
    ):
        """Read resize/crop settings shared by all prepared datasets."""
        super().__init__()
        self.img_size = common_conf.img_size
        self.patch_size = common_conf.patch_size
        self.aug_scale = common_conf.augs.scales
        self.rescale = common_conf.rescale
        self.rescale_aug = common_conf.rescale_aug
        self.landscape_check = common_conf.landscape_check

    def __len__(self) -> int:
        return self.len_train

    def __getitem__(self, sample_index: tuple[int, int, float]) -> dict:
        """Load the sequence length and aspect ratio chosen by the batch sampler."""
        seq_index, img_per_seq, aspect_ratio = sample_index
        return self.get_data(
            seq_index=seq_index, img_per_seq=img_per_seq, aspect_ratio=aspect_ratio
        )

    def get_data(self, seq_index=None, img_per_seq=None, seq_name=None, ids=None, aspect_ratio=1.0):
        """Dataset loaders implement file reading and dataset-specific camera conventions."""
        raise NotImplementedError("Dataset loaders must implement get_data()")

    def get_target_shape(self, aspect_ratio: float) -> np.ndarray:
        """Return [height, width], rounded down to a multiple of the patch size."""
        short_size = int(self.img_size * aspect_ratio)
        small_size = self.patch_size

        # ensure the input shape is friendly to vision transformer
        if short_size % small_size != 0:
            short_size = (short_size // small_size) * small_size

        image_shape = np.array([short_size, self.img_size])
        return image_shape

    def process_one_image(
        self,
        image,
        depth_map,
        extri_opencv,
        intri_opencv,
        original_size,
        target_image_shape,
        safe_bound=4,
    ):
        """Prepare one frame and its dense geometry supervision.

        Returns RGB [H, W, 3], local points [H, W, 3], world-to-camera pose
        [3, 4], world points [H, W, 3], validity [H, W], and ray-depth
        observations [H, W, 3]. Only the observation depth is sparsified;
        dense ground truth remains available to the losses.
        """
        # Make copies to avoid in-place operations affecting original data
        image = np.copy(image)
        depth_map = np.copy(depth_map)
        extri_opencv = np.copy(extri_opencv)
        intri_opencv = np.copy(intri_opencv)

        # Apply random scale augmentation during training if enabled
        if self.training and self.aug_scale:
            random_h_scale, random_w_scale = np.random.uniform(
                self.aug_scale[0], self.aug_scale[1], 2
            )
            # Avoid random padding by capping at 1.0
            random_h_scale = min(random_h_scale, 1.0)
            random_w_scale = min(random_w_scale, 1.0)
            aug_size = original_size * np.array([random_h_scale, random_w_scale])
            aug_size = aug_size.astype(np.int32)
        else:
            aug_size = original_size

        # Move principal point to the image center and crop if necessary
        image, depth_map, intri_opencv = crop_image_depth_and_intrinsic_by_pp(
            image,
            depth_map,
            intri_opencv,
            aug_size,
        )

        original_size = np.array(image.shape[:2])  # update original_size
        target_shape = target_image_shape

        # Handle landscape vs. portrait orientation
        rotate_to_portrait = False
        if self.landscape_check:
            # Switch between landscape and portrait if necessary
            if original_size[0] > 1.25 * original_size[1]:
                if (target_image_shape[0] != target_image_shape[1]) and (
                    np.random.rand() > 0.5
                ):
                    target_shape = np.array(
                        [target_image_shape[1], target_image_shape[0]]
                    )
                    rotate_to_portrait = True

        # Resize images and update intrinsics
        if self.rescale:
            image, depth_map, intri_opencv = resize_image_depth_and_intrinsic(
                image,
                depth_map,
                intri_opencv,
                target_shape,
                original_size,
                safe_bound=safe_bound,
                rescale_aug=self.rescale_aug,
            )

        # Ensure final crop to target shape
        image, depth_map, intri_opencv = crop_image_depth_and_intrinsic_by_pp(
            image,
            depth_map,
            intri_opencv,
            target_shape,
            strict=True,
        )

        # Apply 90-degree rotation if needed
        if rotate_to_portrait:
            assert self.landscape_check
            clockwise = np.random.rand() > 0.5
            image, depth_map, extri_opencv, intri_opencv = rotate_90_degrees(
                image,
                depth_map,
                extri_opencv,
                intri_opencv,
                clockwise=clockwise,
            )

        # Convert depth map to world coordinates (without noise for ground truth)
        world_coords_points, cam_coords_points, point_mask, ray2depth1 = (
            depth_to_world_coords_points_ray2depth1(
                depth_map, extri_opencv, intri_opencv
            )
        )
        sampled_mask = mask_sampling(image, intri_opencv)
        ray2depth1[..., -1] = ray2depth1[..., -1] * sampled_mask

        return (
            image,
            cam_coords_points,
            extri_opencv,
            world_coords_points,
            point_mask,
            ray2depth1,
        )

    def get_nearby_ids(
        self,
        ids,
        full_seq_num,
        group_num,
        expand_ratio=None,
        expand_range=None,
    ):
        """Sample a temporal window, then shuffle within causal groups.

        The sequence is sorted (or reversed) before each group is shuffled.
        group_num therefore affects frame order as well as attention masking.
        The temporal window is len(ids) * expand_ratio, unless expand_range
        is explicitly provided.
        """
        if len(ids) == 0:
            raise ValueError("No IDs provided.")

        if expand_range is None and expand_ratio is None:
            expand_ratio = 2.0  # Default behavior

        total_ids = len(ids)
        start_idx = ids[0]

        # Determine the actual expand_range
        if expand_range is None:
            # Use ratio to determine range
            expand_range = int(total_ids * expand_ratio)

        # Calculate valid boundaries
        low_bound = max(0, start_idx - expand_range)
        high_bound = min(full_seq_num, start_idx + expand_range)

        # Create the valid range of indices
        valid_range = np.arange(low_bound, high_bound)

        # Sample 'total_ids - 1' items, because we already have the start_idx
        sampled_ids = np.random.choice(
            valid_range,
            size=(total_ids - 1),
            replace=True,  # we accept the situation that some sampled ids are the same
        )

        # Insert the start_idx at the beginning
        result_ids = np.insert(sampled_ids, 0, start_idx)

        # order across groups
        result_ids = np.sort(result_ids)
        if np.random.rand() < 0.5:
            result_ids = result_ids[::-1]

        # random inside group
        for i in range(0, total_ids, group_num):
            end = min(i + group_num, total_ids)
            np.random.shuffle(result_ids[i:end])

        return result_ids.copy()
