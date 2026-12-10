# Adapted from CUT3R dataset preparation code.
# See THIRD_PARTY_NOTICES.md for upstream licensing.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_mapfree2.py

"""Export MapFree COLMAP cameras and RGB with released depth/sky-mask assets.

Accept official per-sequence COLMAP models with the matching training RGB, or
existing dense0/dense1 workspaces. Cameras must be pinhole, with no nonzero lens
distortion. CUT3R depth and sky-mask assets are required in the same pixel grid.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from tqdm import tqdm

from datasets_preprocess.common import prepare_output
from datasets_preprocess.utils.read_write_model import (
    qvec2rotmat,
    read_cameras_binary,
    read_cameras_text,
    read_images_binary,
    read_images_text,
)


def read_sparse_model(sparse_dir: Path):
    """Read camera and image records without writing COLMAP text conversions."""
    if (sparse_dir / "cameras.bin").is_file() and (sparse_dir / "images.bin").is_file():
        cameras = read_cameras_binary(sparse_dir / "cameras.bin")
        images = read_images_binary(sparse_dir / "images.bin")
    elif (sparse_dir / "cameras.txt").is_file() and (sparse_dir / "images.txt").is_file():
        cameras = read_cameras_text(sparse_dir / "cameras.txt")
        images = read_images_text(sparse_dir / "images.txt")
    else:
        raise FileNotFoundError(f"No complete COLMAP camera/image model in {sparse_dir}")
    if not images:
        raise ValueError(f"COLMAP model contains no registered images: {sparse_dir}")
    return cameras, images


def pinhole_intrinsics(camera) -> np.ndarray:
    """Use perspective intrinsics only when no lens distortion is present."""
    if camera.model == "PINHOLE":
        fx, fy, cx, cy = camera.params
    elif camera.model == "SIMPLE_PINHOLE":
        focal, cx, cy = camera.params
        fx = fy = focal
    elif camera.model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = camera.params
        if any(value != 0.0 for value in (k1, k2, p1, p2)):
            raise ValueError(
                f"Camera {camera.id} has nonzero distortion; provide pinhole RGB, "
                "cameras, depth and sky masks in the same undistorted pixel grid"
            )
    else:
        raise ValueError(
            f"Camera {camera.id} uses {camera.model}; expected PINHOLE, "
            "SIMPLE_PINHOLE or OPENCV with exactly zero distortion"
        )
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])


def process_sequence(sparse_dir: Path, images_dir: Path, assets: Path, destination: Path) -> None:
    """Copy matched RGB/supervision and export the supplied COLMAP cameras."""
    cameras, images = read_sparse_model(sparse_dir)
    for folder in ("rgb", "cam", "depth", "sky_mask"):
        (destination / folder).mkdir(parents=True, exist_ok=True)

    seen = set()
    for record in tqdm(sorted(images.values(), key=lambda image: image.name), leave=False):
        basename = Path(record.name).stem
        if basename in seen:
            raise ValueError(f"Duplicate flattened image basename {basename!r} in {sparse_dir}")
        seen.add(basename)
        # COLMAP names are relative to the scene RGB root, including seq0/seq1
        # in the official release. Preserve that mapping rather than guess paths.
        image_path = images_dir / record.name
        depth_path = assets / "depth" / f"{basename}.npy"
        mask_path = assets / "sky_mask" / f"{basename}.jpg"
        for required in (image_path, depth_path, mask_path):
            if not required.is_file():
                raise FileNotFoundError(f"Required MapFree frame asset not found: {required}")

        camera = cameras[record.camera_id]
        intrinsic = pinhole_intrinsics(camera)
        # Released depth is already metric camera-z. No image, depth or mask is
        # resized or undistorted here: all three must match the supplied camera.
        depth = np.load(depth_path, allow_pickle=False, mmap_mode="r")
        with Image.open(image_path) as rgb, Image.open(mask_path) as mask:
            shape = (rgb.height, rgb.width)
            if rgb.size != (camera.width, camera.height):
                raise ValueError(
                    f"MapFree RGB size {rgb.size} differs from COLMAP camera "
                    f"{camera.id} size {(camera.width, camera.height)}: {image_path}"
                )
            if depth.ndim != 2 or depth.shape != shape or mask.size != rgb.size:
                raise ValueError(
                    f"RGB/depth/sky-mask sizes disagree for {image_path}: "
                    f"RGB {shape}, depth {depth.shape}, mask {mask.size[::-1]}"
                )
            rgb.save(destination / "rgb" / f"{basename}.jpg")
        del depth

        world_to_camera = np.eye(4)
        world_to_camera[:3, :3] = qvec2rotmat(record.qvec)
        world_to_camera[:3, 3] = record.tvec
        # COLMAP stores world-to-camera; prepared cam files use camera-to-world.
        pose = np.linalg.inv(world_to_camera)
        np.savez(destination / "cam" / f"{basename}.npz", intrinsic=intrinsic, pose=pose)
        shutil.copy2(depth_path, destination / "depth" / depth_path.name)
        shutil.copy2(mask_path, destination / "sky_mask" / mask_path.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="COLMAP root with <scene>/seq{0,1}, or <scene>/dense{0,1}/{images,sparse}")
    parser.add_argument("--images-dir", help="Official training RGB root with <scene>/seq{0,1}; required for per-sequence COLMAP models")
    parser.add_argument("--output-dir", required=True, help="New prepared MapFree directory")
    parser.add_argument("--depth-mask-dir", required=True, help="Extracted CUT3R release root with <scene>/dense{0,1}/{depth,sky_mask}")
    args = parser.parse_args(argv)
    source = Path(args.input_dir).expanduser().resolve()
    assets = Path(args.depth_mask_dir).expanduser().resolve()
    images_root = Path(args.images_dir).expanduser().resolve() if args.images_dir else None
    if not source.is_dir():
        raise FileNotFoundError(f"COLMAP root not found: {source}")
    if not assets.is_dir():
        raise FileNotFoundError(f"Released depth/sky-mask root not found: {assets}")
    if images_root is not None and not images_root.is_dir():
        raise FileNotFoundError(f"MapFree training RGB root not found: {images_root}")
    destination_path = Path(args.output_dir).expanduser().resolve()
    for protected_root in (assets, images_root):
        if protected_root is not None and (
            destination_path == protected_root
            or destination_path in protected_root.parents
            or protected_root in destination_path.parents
        ):
            raise ValueError("--output-dir must be separate from the RGB and depth/sky-mask roots")

    sequences = []
    for scene in sorted(path for path in source.iterdir() if path.is_dir()):
        for index in range(2):
            relative = Path(scene.name) / f"dense{index}"
            if images_root is not None:
                sparse_dir = scene / f"seq{index}"
                images_dir = images_root / scene.name
            else:
                sparse_dir = scene / f"dense{index}" / "sparse"
                images_dir = scene / f"dense{index}" / "images"
            if sparse_dir.is_dir():
                sequences.append((relative, sparse_dir, images_dir))
    if not sequences:
        raise ValueError(
            f"No COLMAP sequence models found in {source}; use --images-dir for "
            "official <scene>/seq0 and seq1 models, or provide dense0/dense1 workspaces"
        )
    destination = prepare_output(source, args.output_dir)
    for relative, sparse_dir, images_dir in tqdm(sequences, desc="MapFree"):
        process_sequence(sparse_dir, images_dir, assets / relative, destination / relative)
    (destination / "sequence_list.txt").write_text(
        "\n".join(relative.as_posix() for relative, _, _ in sequences) + "\n"
    )


if __name__ == "__main__":
    main()
