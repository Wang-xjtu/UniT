# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the license in LICENSE.txt in the repository root.

"""Dataset-specific camera conventions, resolved before training data is saved."""

import numpy as np


def nerfstudio_to_opencv_extrinsics(camera_to_world: np.ndarray) -> np.ndarray:
    """Convert the prepared Nerfstudio axes to OpenCV world-to-camera [3, 4]."""
    pose = np.asarray(camera_to_world, dtype=np.float32).copy()
    # Restore world axes, then the OpenCV camera axes (right, down, forward).
    pose[2, :] *= -1
    pose = pose[np.array([1, 0, 2, 3]), :]
    pose[:3, 1:3] *= -1
    return np.linalg.inv(pose)[:3]


def unreal_to_opencv_extrinsics(camera_to_world: np.ndarray) -> np.ndarray:
    """Align UnrealStereo4K world axes and return world-to-camera [3, 4].

    Pose products use float32; the NumPy inverse is stored in float64, matching
    the precision used when these camera files are read for training.
    """
    swap_world_axes = np.array(
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )
    pose = swap_world_axes @ np.asarray(camera_to_world, dtype=np.float32)
    rotation_transposed = np.transpose(pose[None, :3, :3], (0, 2, 1))
    translation = -np.matmul(rotation_transposed, pose[None, :3, 3:])
    extrinsics = np.empty((3, 4), dtype=np.float64)
    extrinsics[:, :3] = rotation_transposed[0]
    extrinsics[:, 3:] = translation[0]
    return extrinsics
