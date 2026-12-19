"""Read image-aligned observations without applying a model-specific resize.

Frame selection and calibration conventions follow Pi3's evaluation protocol.
Copyright (c) 2025 the authors of Pi3. See licenses/Pi3.txt.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Observation:
    """RGB, camera-z depth in meters and OpenCV cameras at the depth resolution."""

    rgb: Image.Image
    depth: np.ndarray | None
    intrinsic: np.ndarray | None
    extrinsic: np.ndarray | None  # 3 x 4 world-to-camera


def _world_to_camera(matrix: np.ndarray) -> np.ndarray:
    """Invert a rigid transform, preserving the precision of its source values."""
    result = np.empty((3, 4))
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -matrix[:3, :3].T @ matrix[:3, 3]
    return result


def _sintel_array(path: Path) -> np.ndarray:
    """The Sintel header identifies byte order for both .dpt and .cam files."""
    with path.open("rb") as stream:
        if stream.read(4) != b"PIEH":
            raise ValueError(f"Invalid Sintel header in {path}")
        if path.suffix == ".cam":
            return np.fromfile(stream, dtype="<f8")
        width, height = np.fromfile(stream, dtype="<i4", count=2)
        if min(width, height) <= 0:
            raise ValueError(f"Invalid depth size in {path}")
        return np.fromfile(stream, dtype="<f4").reshape(height, width)


def _read_depth(path: Path, dataset: str, rgb_size: tuple[int, int]) -> np.ndarray:
    if dataset == "eth3d":
        # These files have a .JPG suffix but store one float per pixel.
        depth = np.fromfile(path, dtype=np.float32).reshape(rgb_size[::-1])
        depth[~np.isfinite(depth)] = -1
        return depth
    if dataset == "dtu":
        depth = np.load(path, allow_pickle=False) / 1000
        return np.nan_to_num(depth.astype(np.float32), nan=0)
    if dataset == "sintel":
        depth = _sintel_array(path)
    elif dataset == "nyu-v2":
        depth = np.load(path, allow_pickle=False).astype(np.float32)
    else:
        with Image.open(path) as image:
            pixels = np.asarray(image)
        if pixels.dtype.itemsize < 2:
            raise ValueError(f"Expected a 16-bit depth map at {path}")
        divisor = {"bonn": 5000, "kitti": 256}.get(dataset, 1000)
        depth = pixels.astype(np.float32) / divisor

    limit = {"nrgbd": 10, "7scenes": 10, "kitti": 80}.get(dataset, 70)
    depth[(depth < 1e-3) | (depth > limit) | ~np.isfinite(depth)] = 0
    return depth


def _dtu_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    import cv2

    with Image.open(path) as image:
        mask = np.asarray(image.convert("L")) > 127
    mask = cv2.resize(mask.astype(np.uint8), shape[::-1], interpolation=cv2.INTER_NEAREST)
    # Exclude uncertain object boundaries. The model still sees the full RGB image.
    return cv2.erode(mask, np.ones((10, 10), np.uint8)).astype(bool)


@dataclass(frozen=True)
class Frame:
    """A frame's paths and shared calibration. Pixel data is loaded on demand."""

    dataset: str
    image: Path
    depth_path: Path | None = None
    camera_path: Path | None = None
    mask_path: Path | None = None
    intrinsic: np.ndarray | None = None
    pose: np.ndarray | None = None

    @property
    def name(self) -> str:
        return self.image.stem

    def _camera(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        path = self.camera_path
        intrinsic, pose, extrinsic = self.intrinsic, self.pose, None
        if path is not None:
            if self.dataset == "7scenes":
                pose = np.loadtxt(path)
            elif self.dataset == "eth3d":
                with np.load(path, allow_pickle=False) as camera:
                    intrinsic = camera["intrinsics"]
                    extrinsic = camera["extrinsics"][:3]
            elif self.dataset == "dtu":
                # MVSNet camera files store translations and depth in millimeters.
                words = path.read_text().split()
                extrinsic = np.asarray(words[1:17], dtype=np.float32).reshape(4, 4)[:3]
                extrinsic[:, 3] /= 1000
                intrinsic = np.asarray(words[18:27], dtype=np.float32).reshape(3, 3)
            elif self.dataset == "sintel":
                camera = _sintel_array(path)
                intrinsic = camera[:9].reshape(3, 3)
                extrinsic = camera[9:].reshape(3, 4)

        if pose is not None:
            extrinsic = _world_to_camera(pose)
        return intrinsic, extrinsic

    def load(self) -> Observation:
        intrinsic, extrinsic = self._camera()
        with Image.open(self.image) as image:
            rgb = image.convert("RGB")
        if self.depth_path is None:
            return Observation(rgb, None, intrinsic, extrinsic)

        depth = _read_depth(self.depth_path, self.dataset, rgb.size)
        if depth.ndim != 2:
            raise ValueError(f"Expected 2D depth at {self.depth_path}, got {depth.shape}")
        if self.dataset in {"7scenes", "nrgbd"} and depth.shape != (480, 640):
            raise ValueError(f"Expected 640 x 480 depth at {self.depth_path}")
        if self.mask_path is not None:
            depth[~_dtu_mask(self.mask_path, depth.shape)] = 0
        if rgb.size != depth.shape[::-1]:
            if self.dataset not in {"scannetv2", "dtu", "nrgbd", "7scenes"}:
                raise ValueError(f"RGB/depth size mismatch: {self.image} and {self.depth_path}")
            # Intrinsics in these datasets refer to the depth grid.
            downsample = rgb.width > depth.shape[1] and rgb.height > depth.shape[0]
            method = Image.Resampling.LANCZOS if downsample else Image.Resampling.BICUBIC
            rgb = rgb.resize(depth.shape[::-1], method)
        return Observation(rgb, depth, intrinsic, extrinsic)
