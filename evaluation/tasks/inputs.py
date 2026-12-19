"""Prepare evaluation images once, keeping annotations separate from model inputs.

The multi-view resize follows Pi3's evaluation protocol (licenses/Pi3.txt).
"""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image
import torch

from evaluation.configs import WIDTH
from evaluation.tasks.sampling import sample_mask


def _size(width: int, height: int) -> tuple[int, int]:
    return WIDTH, round(height * (WIDTH / width) / 14) * 14


def _pixels(image: Image.Image, size, resample) -> torch.Tensor:
    pixels = np.array(image.resize(size, resample), copy=True)
    return torch.from_numpy(pixels).permute(2, 0, 1).float().div_(255)


def single_image(frame, dataset, sequence, pattern=None):
    """Return one input batch and the original, full-resolution scoring target."""
    item = frame.load()
    size = _size(*item.rgb.size)
    image = _pixels(item.rgb, size, Image.Resampling.LANCZOS)
    inputs = {"images": image[None, None]}
    if pattern is not None:
        # Sample on the original pixel grid. LiDAR uses calibration to place
        # the samples, but the model receives only RGB and sparse depth.
        mask = sample_mask(
            np.asarray(item.rgb), item.intrinsic, dataset, sequence, frame.name, pattern
        )
        sparse = np.where(mask, item.depth, 0).astype(np.float32)
        depth = cv2.resize(sparse, size, interpolation=cv2.INTER_NEAREST)
        inputs["depth"] = torch.from_numpy(depth)[None, None]
    return inputs, item.depth


@dataclass
class Views:
    images: torch.Tensor
    depth: np.ndarray | None
    intrinsic: np.ndarray
    extrinsic: np.ndarray

    def inputs(self, observations=()):
        """Only explicitly requested measurements can reach the model."""
        batch = {"images": self.images[None]}
        for name in observations:
            value = torch.from_numpy(getattr(self, name))[None]
            batch[name] = value.double() if name == "extrinsic" else value
        return batch

    def poses(self) -> np.ndarray:
        """Convert world-to-camera matrices to camera-to-world poses."""
        poses = np.tile(np.eye(4), (len(self.extrinsic), 1, 1))
        rotation = self.extrinsic[:, :, :3].transpose(0, 2, 1)
        poses[:, :3, :3] = rotation
        poses[:, :3, 3:] = -rotation @ self.extrinsic[:, :, 3:]
        return poses

    def points(self) -> np.ndarray:
        """Back-project camera-z depths into a common world frame."""
        y, x = np.indices(self.depth.shape[1:])
        points = []
        for depth, k, pose in zip(self.depth, self.intrinsic, self.poses()):
            local = np.stack(((x - k[0, 2]) * depth / k[0, 0],
                              (y - k[1, 2]) * depth / k[1, 1], depth), axis=-1)
            points.append(np.dot(local.astype(np.float32), pose[:3, :3].T) + pose[:3, 3])
        return np.stack(points)


def prepare_views(frames) -> Views:
    """Register RGB, depth and intrinsics on the evaluation grid."""
    images, depths, intrinsics, extrinsics = [], [], [], []
    for frame in frames:
        item = frame.load()
        width, height = item.rgb.size
        size = _size(width, height)
        scale = max(size[0] / width, size[1] / height)
        method = Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC
        images.append(_pixels(item.rgb, size, method))
        if item.depth is not None:
            depths.append(cv2.resize(item.depth, size, interpolation=cv2.INTER_NEAREST))

        # The benchmark scales both focal lengths by the larger resize factor
        # and maps integer pixel centers through the same half-pixel shift.
        k = item.intrinsic.copy()
        k[:2, 2] += 0.5
        k[:2] = k[:2] * np.float64(scale)
        k[:2, 2] -= 0.5
        intrinsics.append(k)
        extrinsics.append(item.extrinsic)

    return Views(
        images=torch.stack(images),
        depth=np.stack(depths) if depths else None,
        intrinsic=np.stack(intrinsics),
        extrinsic=np.stack(extrinsics),
    )
