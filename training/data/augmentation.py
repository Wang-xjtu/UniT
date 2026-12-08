# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE.txt file in the root directory of this source tree.

from typing import Optional, Dict
import numpy as np
import cv2

import torchvision.transforms.v2 as transforms


def get_image_augmentation(
    color_jitter: Optional[Dict[str, float]] = None,
    gray_scale: bool = True,
    gau_blur: bool = False,
) -> Optional[transforms.Compose]:
    """Create a composition of image augmentations.

    Args:
        color_jitter: Dictionary containing color jitter parameters:
            - brightness: float (default: 0.5)
            - contrast: float (default: 0.5)
            - saturation: float (default: 0.5)
            - hue: float (default: 0.1)
            - p: probability of applying (default: 0.9)
            If None, uses default values
        gray_scale: Whether to apply random grayscale (default: True)
        gau_blur: Whether to apply gaussian blur (default: False)

    Returns:
        A Compose object of transforms or None if no transforms are added
    """
    transform_list = []
    default_jitter = {
        "brightness": 0.5,
        "contrast": 0.5,
        "saturation": 0.5,
        "hue": 0.1,
        "p": 0.9,
    }

    # Handle color jitter
    if color_jitter is not None:
        # Merge with defaults for missing keys
        effective_jitter = {**default_jitter, **color_jitter}
    else:
        effective_jitter = default_jitter

    transform_list.append(
        transforms.RandomApply(
            [
                transforms.ColorJitter(
                    brightness=effective_jitter["brightness"],
                    contrast=effective_jitter["contrast"],
                    saturation=effective_jitter["saturation"],
                    hue=effective_jitter["hue"],
                )
            ],
            p=effective_jitter["p"],
        )
    )

    if gray_scale:
        transform_list.append(transforms.RandomGrayscale(p=0.05))

    if gau_blur:
        transform_list.append(
            transforms.RandomApply(
                [transforms.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.05
            )
        )

    return transforms.Compose(transform_list) if transform_list else None


def sample_lidar(
    shape: tuple,
    intrinsics: np.ndarray,
    num_lines: list = [1, 128],
) -> np.ndarray:
    """Sample a projected lidar-like pattern with random beam density and orientation."""
    height, width = shape

    # ---------------------------
    # Randomize vertical beams and horizontal sampling density.
    # ---------------------------
    pitch_max = np.random.uniform(0.32, 0.38)
    pitch_min = np.random.uniform(-0.28, -0.22)
    L = np.random.randint(num_lines[0], num_lines[1])
    Nh = np.random.randint(int(0.8 * width), int(1.8 * width) + 1)

    pitch = np.linspace(pitch_min, pitch_max, L)

    # Perturb individual beams rather than using exactly uniform spacing.
    pitch += np.random.normal(scale=0.003, size=L)

    # Shift the yaw range so patterns are not always centered.
    yaw_center_shift = np.random.uniform(-0.2, 0.2)
    yaw = np.linspace(-np.pi / 2.1, np.pi / 2.1, Nh) + yaw_center_shift

    pitch_grid, yaw_grid = np.meshgrid(pitch, yaw)

    # ---------------------------
    # Construct spherical ray directions.
    # ---------------------------
    y = np.sin(pitch_grid)
    x = np.cos(pitch_grid) * np.sin(yaw_grid)
    z = np.sqrt(np.clip(1.0 - x**2 - y**2, 1e-6, 1.0))

    points_3D = np.stack([x, y, z], axis=0).reshape(3, -1)

    # ---------------------------
    # Apply small sensor-orientation perturbations.
    # ---------------------------
    roll = np.random.normal(scale=0.02)
    tilt = np.random.normal(scale=0.02)

    Rx = np.array(
        [[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]]
    )

    Rz = np.array(
        [[np.cos(tilt), -np.sin(tilt), 0], [np.sin(tilt), np.cos(tilt), 0], [0, 0, 1]]
    )

    R = Rz @ Rx
    points_3D = R @ points_3D

    # ---------------------------
    # Project the sampled directions into the image.
    # ---------------------------
    pts_2D = intrinsics @ points_3D
    pts_2D[:2] /= pts_2D[2:] + 1e-8
    pts_2D = np.round(pts_2D[:2]).astype(int)

    u, v = pts_2D
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v = u[valid], v[valid]

    sample_mask = np.zeros((height, width))
    sample_mask[v, u] = 1.0

    return sample_mask


def sample_uniform(
    shape: tuple,  # Depth-map shape (H, W).
    keep_ratio: list = [0.0, 1.0],  # Sampling range.
):
    """Sample independent observed pixels, retaining at least two observations."""
    zero_rate = np.random.uniform(keep_ratio[0], keep_ratio[1])
    sample_mask = (np.random.rand(*shape) > zero_rate).astype(np.float32)
    while np.sum(sample_mask) < 2:
        zero_rate = np.random.uniform(keep_ratio[0], keep_ratio[1])
        sample_mask = (np.random.rand(*shape) > zero_rate).astype(np.float32)
    return sample_mask


def sample_sfm(
    rgb: np.ndarray,  # RGB [H, W, 3] in [0, 255].
    pattern: str = "sift",  # Feature detector used for sparse observations.
):
    """Use image feature locations as sparse depth observations."""
    height, width, _ = rgb.shape
    gray = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY)

    if pattern == "sift":
        detector = cv2.SIFT.create()
    elif pattern == "orb":
        detector = cv2.ORB.create(nfeatures=10000, scoreType=cv2.ORB_FAST_SCORE)
    else:
        raise NotImplementedError

    keypoints = detector.detect(gray)
    sample_mask = np.zeros((height, width))

    if len(keypoints) < 20:
        return sample_uniform((height, width))

    for keypoint in keypoints:
        row = int(round(keypoint.pt[1]))
        col = int(round(keypoint.pt[0]))
        if 0 <= row < height and 0 <= col < width:
            sample_mask[row, col] = 1.0

    return sample_mask


def sample_grid(
    shape: tuple,  # Depth-map shape (H, W).
    scale: list = [1.0, 16.0],  # Downsampling-factor range.
) -> np.ndarray:
    """Sample a sparse grid mask [H, W], allowing non-integer grid spacing."""
    H, W = shape
    scale = np.random.uniform(scale[0], scale[1])
    h, w = round(H / scale), round(W / scale)

    # Build the lower-resolution grid.
    i_coords, j_coords = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    # Map grid locations back to the original resolution.
    y_coords = np.clip(np.round(i_coords * scale).astype(int), 0, H - 1)
    x_coords = np.clip(np.round(j_coords * scale).astype(int), 0, W - 1)

    # Initialize the observation mask.
    sample_mask = np.zeros((H, W), dtype=np.uint8)

    # Mark the mapped pixels as observed.
    sample_mask[y_coords, x_coords] = 1.0

    return sample_mask.astype(np.float32)


def mask_sampling(
    rgb,
    intrinsics,
):
    """Choose a sparse/dense observation pattern independently for each frame."""
    height, width = rgb.shape[:2]
    # Observation patterns: uniform 30%, lidar 20%, grid 20%, SfM 10%, dense 20%.
    p_pattern = np.random.uniform(0.0, 1.0)
    if p_pattern < 0.3:
        sample_mask = sample_uniform((height, width))
    elif p_pattern < 0.5:
        sample_mask = sample_lidar((height, width), intrinsics)
    elif p_pattern < 0.7:
        sample_mask = sample_grid((height, width))
    elif p_pattern < 0.8:
        sample_mask = sample_sfm(rgb)
    else:
        sample_mask = np.ones((height, width))

    return sample_mask
