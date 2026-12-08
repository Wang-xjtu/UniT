# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE.txt file in the root directory of this source tree.

"""Depth supervision and ray-depth observations in OpenCV camera coordinates."""

import numpy as np

from unit.utils.geometry import closed_form_inverse_se3


def depth_to_world_coords_points_ray2depth1(
    depth_map: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    eps=1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unproject camera-z depth to world/local point maps and ray-depth observations.

    extrinsic is a world-to-camera [3, 4] matrix. Outputs are world/local
    points [H, W, 3], valid-depth mask [H, W], and [x/z, y/z, z] [H, W, 3].
    """
    if depth_map is None:
        return None, None, None, None

    # Valid depth mask
    point_mask = depth_map > eps

    # Convert depth map to camera coordinates
    cam_coords_points, ray2depth1 = depth_to_cam_coords_points_ray2depth1(
        depth_map, intrinsic
    )

    # Supervision uses the dataset's common coordinates, not a per-frame origin.
    cam_to_world_extrinsic = closed_form_inverse_se3(extrinsic[None])[0]

    R_cam_to_world = cam_to_world_extrinsic[:3, :3]
    t_cam_to_world = cam_to_world_extrinsic[:3, 3]

    # Apply the rotation and translation to the camera coordinates
    world_coords_points = (
        np.dot(cam_coords_points, R_cam_to_world.T) + t_cam_to_world
    )  # HxWx3, 3x3 -> HxWx3

    return world_coords_points, cam_coords_points, point_mask, ray2depth1


def depth_to_cam_coords_points_ray2depth1(
    depth_map: np.ndarray, intrinsic: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return local points and [x/z, y/z, z] from depth [H, W] and K [3, 3]."""
    H, W = depth_map.shape
    assert intrinsic.shape == (3, 3), "Intrinsic matrix must be 3x3"
    assert (
        intrinsic[0, 1] == 0 and intrinsic[1, 0] == 0
    ), "Intrinsic matrix must have zero skew"

    # Intrinsic parameters
    fu, fv = intrinsic[0, 0], intrinsic[1, 1]
    cu, cv = intrinsic[0, 2], intrinsic[1, 2]

    # Generate grid of pixel coordinates
    u, v = np.meshgrid(np.arange(W), np.arange(H))

    normalized_x = (u - cu) / fu
    normalized_y = (v - cv) / fv
    ray2depth1 = np.stack((normalized_x, normalized_y, depth_map), axis=-1).astype(
        np.float32
    )

    # Unproject to camera coordinates
    x_cam = normalized_x * depth_map
    y_cam = normalized_y * depth_map
    z_cam = depth_map

    # Stack to form camera coordinates
    cam_coords = np.stack((x_cam, y_cam, z_cam), axis=-1).astype(np.float32)

    return cam_coords, ray2depth1
