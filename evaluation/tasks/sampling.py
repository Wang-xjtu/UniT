"""Sparse observations for single-image depth completion."""

import hashlib

import cv2
import numpy as np


def _uniform(shape, rng):
    if np.prod(shape) < 2:
        raise ValueError("Uniform sampling requires at least two pixels")
    while True:
        drop = rng.uniform()
        keep = rng.rand(*shape) > drop
        if keep.sum() >= 2:
            return keep


def _lidar(shape, intrinsic, rng):
    """Project jittered scan lines through the camera calibration."""
    height, width = shape
    for _ in range(10):
        high = rng.uniform(0.32, 0.38)
        low = rng.uniform(-0.28, -0.22)
        lines = rng.randint(1, 128)
        samples = rng.randint(int(0.8 * width), int(1.8 * width) + 1)
        pitch = np.linspace(low, high, lines) + rng.normal(scale=0.003, size=lines)
        yaw = np.linspace(-np.pi / 2.1, np.pi / 2.1, samples) + rng.uniform(-0.2, 0.2)
        pitch, yaw = np.meshgrid(pitch, yaw)
        x, y = np.cos(pitch) * np.sin(yaw), np.sin(pitch)
        z = np.sqrt(np.clip(1.0 - x**2 - y**2, 1e-6, 1.0))
        rays = np.stack((x, y, z)).reshape(3, -1)

        roll, tilt = rng.normal(scale=0.02, size=2)
        cr, sr = np.cos(roll), np.sin(roll)
        ct, st = np.cos(tilt), np.sin(tilt)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        rz = np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1]])
        pixels = intrinsic @ ((rz @ rx) @ rays)
        u, v = np.rint(pixels[:2] / (pixels[2:] + 1e-8)).astype(int)
        valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        if valid.any():
            mask = np.zeros(shape, dtype=bool)
            mask[v[valid], u[valid]] = True
            return mask

    mask = np.zeros(shape, dtype=bool)
    mask[height // 2, width // 2] = True
    return mask


def sample_mask(rgb, intrinsic, dataset, sequence, stem, pattern):
    """Reproduce each image's mask independently of iteration order and workers."""
    # NYUv2 has a single validation split and no sequence identifier.
    key = "||".join((dataset, "None" if dataset == "nyu-v2" else sequence, stem, pattern))
    seed = int(hashlib.md5(key.encode(), usedforsecurity=False).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed)
    shape = rgb.shape[:2]
    if pattern == "uniform":
        return _uniform(shape, rng)
    if pattern == "lidar":
        return _lidar(shape, intrinsic, rng)
    if pattern == "grid":
        scale = rng.uniform(1, 16)
        y, x = [np.rint(np.arange(round(n / scale)) * scale).astype(int).clip(0, n - 1)
                for n in shape]
        mask = np.zeros(shape, dtype=bool)
        mask[np.ix_(y, x)] = True
        return mask
    if pattern == "sfm":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        features = cv2.SIFT_create().detect(gray, None)
        if len(features) < 20:
            return _uniform(shape, rng)
        mask = np.zeros(shape, dtype=bool)
        for feature in features:
            x, y = map(round, feature.pt)
            if 0 <= y < shape[0] and 0 <= x < shape[1]:
                mask[y, x] = True
        return mask
    raise ValueError(f"Unknown sampling pattern: {pattern}")
