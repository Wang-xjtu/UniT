# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE.txt file in the root directory of this source tree.

import torch
import logging
from typing import Optional, Tuple
from unit.utils.geometry import closed_form_inverse_se3


def check_valid_tensor(
    input_tensor: Optional[torch.Tensor], name: str = "tensor"
) -> None:
    """
    Check if a tensor contains NaN or Inf values and log a warning if found.

    Args:
        input_tensor: The tensor to check
        name: Name of the tensor for logging purposes
    """
    if input_tensor is not None:
        if torch.isnan(input_tensor).any() or torch.isinf(input_tensor).any():
            logging.warning(f"NaN or Inf found in tensor: {name}")


def transform_extrinsics_and_points_batch(
    extrinsics: torch.Tensor,
    world_points: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Express target poses and points in the first camera's coordinates.

    Inputs are CPU tensors shaped [B, S, 3, 4] and [B, S, H, W, 3].
    This changes the common reference frame without rescaling metric geometry.
    """
    check_valid_tensor(extrinsics, "extrinsics")
    check_valid_tensor(world_points, "world_points")
    if extrinsics.device.type != "cpu":
        raise ValueError("Target coordinate normalization expects CPU tensors")
    batch_size, frames = extrinsics.shape[:2]
    extrinsics_homog = torch.cat(
        [extrinsics, torch.zeros((batch_size, frames, 1, 4), device=extrinsics.device)],
        dim=-2,
    )
    extrinsics_homog[:, :, -1, -1] = 1.0
    first_camera_inverse = closed_form_inverse_se3(extrinsics_homog[:, 0])
    transformed_extrinsics = torch.matmul(
        extrinsics_homog, first_camera_inverse.unsqueeze(1)
    )[:, :, :3]
    rotation = extrinsics[:, 0, :3, :3]
    translation = extrinsics[:, 0, :3, 3]
    transformed_points = (
        world_points @ rotation.transpose(-1, -2).unsqueeze(1).unsqueeze(2)
    ) + translation.unsqueeze(1).unsqueeze(2).unsqueeze(3)
    return transformed_extrinsics, transformed_points
