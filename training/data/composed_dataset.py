# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE.txt file in the root directory of this source tree.

from abc import ABC

from hydra.utils import instantiate
import torch
import random
import numpy as np
from torch.utils.data import Dataset
from torch.utils.data import ConcatDataset
import bisect
from training.data.augmentation import get_image_augmentation


class ComposedDataset(Dataset, ABC):
    """Mix prepared sequences by their configured lengths and augment their RGB frames."""

    def __init__(self, dataset_configs: list, common_config):
        """Instantiate prepared datasets with shared spatial/color augmentation settings."""
        base_dataset_list = []

        # Instantiate each base dataset with common configuration
        for baseset_dict in dataset_configs:
            baseset = instantiate(baseset_dict, common_conf=common_config)
            base_dataset_list.append(baseset)

        # Use custom concatenation class that supports tuple indexing
        self.base_dataset = TupleConcatDataset(base_dataset_list, common_config)

        # --- Augmentation Settings ---
        # Controls whether to apply identical color jittering across all frames in a sequence
        self.cojitter = common_config.augs.cojitter
        # Frame-specific jitter probability (when shared jitter is enabled).
        self.cojitter_ratio = common_config.augs.cojitter_ratio
        # Initialize image augmentations (color jitter, grayscale, gaussian blur)
        self.image_aug = get_image_augmentation(
            color_jitter=common_config.augs.color_jitter,
            gray_scale=common_config.augs.gray_scale,
            gau_blur=common_config.augs.gau_blur,
        )

        # A positive fixed frame count overrides the dynamic sampler.
        # Force each sequence to have exactly this many images (if > 0)
        self.fixed_num_images = common_config.fix_img_num
        # Force a specific aspect ratio for all images
        self.fixed_aspect_ratio = common_config.fix_aspect_ratio

        # --- Mode Settings ---
        # Whether the dataset is being used for training (affects augmentations)
        self.training = common_config.training
        self.common_config = common_config

        self.total_samples = len(self.base_dataset)

    def __len__(self):
        """Returns the total number of sequences in the dataset."""
        return self.total_samples

    def __getitem__(self, idx_tuple):
        """Load a (sequence_index, frame_count, aspect_ratio) sample.

        The returned geometry is float32. Images are [S, 3, H, W] in [0, 1];
        poses are world-to-camera. group_num controls the causal frame groups.
        """
        # If fixed settings are provided, override the tuple values
        if self.fixed_num_images > 0:
            seq_idx = idx_tuple[0] if isinstance(idx_tuple, tuple) else idx_tuple
            idx_tuple = (seq_idx, self.fixed_num_images, self.fixed_aspect_ratio)

        # Retrieve the raw data batch from the appropriate base dataset
        batch = self.base_dataset[idx_tuple]
        seq_name = batch["seq_name"]

        # --- Data Conversion and Preparation ---
        # Convert numpy arrays to tensors
        images = torch.from_numpy(
            np.stack(batch["images"]).astype(np.float32)
        ).contiguous()
        # Normalize images from [0, 255] to [0, 1]
        images = images.permute(0, 3, 1, 2).to(torch.get_default_dtype()).div(255)

        # Convert other data to tensors with appropriate types
        extrinsics = torch.from_numpy(np.stack(batch["extrinsics"]).astype(np.float32))
        cam_points = torch.from_numpy(np.stack(batch["cam_points"]).astype(np.float32))
        wor_points = torch.from_numpy(np.stack(batch["wor_points"]).astype(np.float32))
        ray2depth1s = torch.from_numpy(
            np.stack(batch["ray2depth1s"]).astype(np.float32)
        )
        point_masks = torch.from_numpy(
            np.stack(batch["point_masks"])
        )  # Mask indicating valid depths / world points / cam points per frame
        ids = torch.from_numpy(
            batch["ids"]
        )  # Frame indices sampled from the original sequence
        group_num = torch.tensor(
            batch["group_num"]
        )  # Sampled causal group size.
        is_synthetic = torch.tensor(
            batch["is_synthetic"]
        )  # Whether the sequence is synthetic or not

        # --- Apply Color Augmentation (training mode only) ---
        if self.training and self.image_aug is not None:
            if self.cojitter and random.random() > self.cojitter_ratio:
                # Apply the same color jittering transformation to all frames
                images = self.image_aug(images)
            else:
                # Apply different color jittering to each frame individually
                for aug_img_idx in range(len(images)):
                    images[aug_img_idx] = self.image_aug(images[aug_img_idx])

        # --- Prepare Final Sample Dictionary ---
        sample = {
            "seq_name": seq_name,
            "ids": ids,
            "group_num": group_num,
            "images": images,
            "extrinsics": extrinsics,
            "cam_points": cam_points,
            "wor_points": wor_points,
            "point_masks": point_masks,
            "ray2depth1s": ray2depth1s,
            "is_synthetic": is_synthetic,
        }
        return sample


class TupleConcatDataset(ConcatDataset):
    """Choose a dataset by its configured length and forward the full sampling tuple."""

    def __init__(self, datasets, common_config):
        """Use dataset lengths as mixture weights when inside_random is enabled."""
        super().__init__(datasets)
        # If True, ignores the input index and samples randomly across all datasets
        # This provides an alternative to dataloader shuffling for large datasets
        self.inside_random = common_config.inside_random

    def __getitem__(self, idx):
        """Select a source dataset and preserve the sampler's frame count/aspect ratio."""
        if not isinstance(idx, tuple) or len(idx) != 3:
            raise ValueError("Sample index must be (sequence_index, frame_count, aspect_ratio)")
        idx_tuple = idx
        idx = idx_tuple[0]

        # Override index with random value if inside_random is enabled
        if self.inside_random:
            total_len = self.cumulative_sizes[-1]
            idx = random.randint(0, total_len - 1)

        # Handle negative indices
        if idx < 0:
            if -idx > len(self):
                raise ValueError(
                    "absolute value of index should not exceed dataset length"
                )
            idx = len(self) + idx

        # Find which dataset the index belongs to
        dataset_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        if dataset_idx == 0:
            sample_idx = idx
        else:
            sample_idx = idx - self.cumulative_sizes[dataset_idx - 1]

        # Create the tuple to pass to the underlying dataset
        idx_tuple = (sample_idx,) + idx_tuple[1:]

        # Pass the modified tuple to the appropriate dataset
        return self.datasets[dataset_idx][idx_tuple]
