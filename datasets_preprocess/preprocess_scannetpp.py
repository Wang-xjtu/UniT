"""Render ScanNet++ DSLR depth into a separate prepared dataset tree.

Input follows the official ScanNet++ layout with undistorted DSLR RGB/masks,
Nerfstudio transforms and an aligned mesh. The source images and meshes are
never changed. Output keeps native transforms, adds OpenCV world-to-camera
extrinsics for training, and stores masked camera-z depth in millimeters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from tqdm import tqdm

from datasets_preprocess.common import prepare_output
from datasets_preprocess.utils.geometry import nerfstudio_to_opencv_extrinsics


def validate_undistorted_camera(metadata: dict, transform_path: Path) -> None:
    """Accept equivalent pinhole labels, but never ignore lens distortion."""
    camera_model = str(metadata.get("camera_model", "PINHOLE")).upper()
    if camera_model not in {"PINHOLE", "SIMPLE_PINHOLE", "OPENCV"}:
        raise ValueError(f"ScanNet++ requires undistorted pinhole images: {transform_path} ({camera_model})")
    coefficients = ("k1", "k2", "k3", "k4", "k5", "k6", "p1", "p2")
    if any(float(metadata.get(name, 0.0)) != 0.0 for name in coefficients):
        raise ValueError(f"ScanNet++ input still has nonzero distortion: {transform_path}")


def render_depth_raycast(scene, W, H, K, world_to_cam, znear=0.05, zfar=20.0):
    """
    Raycast z-depth in meters using Open3D's tensor RaycastingScene.

    scene       : o3d.t.geometry.RaycastingScene containing the scene mesh
    W, H        : image width/height
    K           : 3x3 intrinsics
    world_to_cam: 4x4 world-to-camera (W2C) matrix
    Returns     : (H, W) float32 depth in meters (invalid/occluded -> 0)
    """
    import open3d as o3d

    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        intrinsic_matrix=o3d.core.Tensor(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=o3d.core.Dtype.Float32,
        ),
        extrinsic_matrix=o3d.core.Tensor(
            world_to_cam, dtype=o3d.core.Dtype.Float32
        ),  # expects W2C
        width_px=int(W),
        height_px=int(H),
    )
    ans = scene.cast_rays(rays)
    depth = ans["t_hit"].numpy().reshape(H, W).astype(np.float32)

    # Invalidate misses and out-of-range
    invalid = np.isinf(depth) | (depth < znear) | (depth > zfar)
    depth[invalid] = 0.0
    return depth


def process_scene(root: Path, destination: Path, scene_name: str, mesh_relative: str, znear: float, zfar: float):
    """Render depth and prepare OpenCV extrinsics while keeping native DSLR transforms."""
    import open3d as o3d

    scene_root = root / "data" / scene_name
    dslr = scene_root / "dslr"
    transform_path = dslr / "nerfstudio/transforms_undistorted.json"
    mesh_path = scene_root / mesh_relative
    if not mesh_path.is_file():
        raise FileNotFoundError(f"ScanNet++ aligned mesh not found: {mesh_path}")
    if not transform_path.is_file():
        raise FileNotFoundError(f"ScanNet++ DSLR transforms not found: {transform_path}")
    with transform_path.open() as stream:
        metadata = json.load(stream)
    validate_undistorted_camera(metadata, transform_path)
    if not metadata.get("frames"):
        raise ValueError(f"ScanNet++ DSLR transforms contain no frames: {transform_path}")
    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    if mesh.is_empty():
        raise ValueError(f"ScanNet++ mesh is empty: {mesh_path}")
    # Reuse the mesh acceleration structure across all camera views of this scene.
    tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    raycast_scene = o3d.t.geometry.RaycastingScene()
    raycast_scene.add_triangles(tensor_mesh)
    K = np.array([
        [metadata["fl_x"], 0, metadata["cx"]],
        [0, metadata["fl_y"], metadata["cy"]], [0, 0, 1],
    ], dtype=np.float32)
    height, width = int(metadata["h"]), int(metadata["w"])
    output = destination / "data" / scene_name / "dslr"
    for directory in ["resized_undistorted_images", "resized_undistorted_masks", "resized_undistorted_depths", "nerfstudio"]:
        (output / directory).mkdir(parents=True, exist_ok=True)
    output_frames = []
    names = set()
    for frame in tqdm(metadata["frames"], desc=scene_name, leave=False):
        rgb_source = dslr / "resized_undistorted_images" / frame["file_path"]
        mask_source = dslr / "resized_undistorted_masks" / frame["mask_path"]
        basename = Path(frame["file_path"]).stem
        if basename in names:
            raise ValueError(f"Duplicate ScanNet++ frame basename in {transform_path}: {basename}")
        names.add(basename)
        if not rgb_source.is_file() or not mask_source.is_file():
            raise FileNotFoundError(f"ScanNet++ RGB/mask pair missing: {rgb_source}, {mask_source}")
        with Image.open(rgb_source) as image:
            if image.size != (width, height):
                raise ValueError(f"ScanNet++ RGB size disagrees with camera metadata: {rgb_source}")
        with Image.open(mask_source) as image:
            mask = np.asarray(image)
        if mask.shape != (height, width):
            raise ValueError(f"ScanNet++ mask size disagrees with camera metadata: {mask_source}")
        extrinsics = nerfstudio_to_opencv_extrinsics(
            np.asarray(frame["transform_matrix"], dtype=np.float32)
        )
        # Open3D takes a homogeneous matrix; training stores only its 3x4 camera rows.
        world_to_camera = np.eye(4, dtype=np.float32)
        world_to_camera[:3] = extrinsics
        depth_m = render_depth_raycast(raycast_scene, width, height, K, world_to_camera, znear, zfar)
        depth_mm = (depth_m * 1000.0).astype(np.uint16)
        depth_mm[mask < 255] = 0
        # The loader pairs JPG/PNG files by the transform's RGB basename.
        rgb_name, depth_name = basename + ".JPG", basename + ".png"
        shutil.copy2(rgb_source, output / "resized_undistorted_images" / rgb_name)
        shutil.copy2(mask_source, output / "resized_undistorted_masks" / depth_name)
        Image.fromarray(depth_mm).save(output / "resized_undistorted_depths" / depth_name)
        output_frame = dict(frame)
        # Preserve transform_matrix for Nerfstudio consumers; training uses extrinsics.
        output_frame["extrinsics"] = extrinsics.tolist()
        output_frame["file_path"] = rgb_name
        output_frame["mask_path"] = depth_name
        output_frames.append(output_frame)
    metadata["frames"] = output_frames
    (output / "nerfstudio/transforms_undistorted.json").write_text(json.dumps(metadata, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Native ScanNet++ root with data/ and splits/")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=["nvs_sem_train", "nvs_sem_val", "nvs_test"], default="nvs_sem_train")
    parser.add_argument("--mesh-path", default="scans/mesh_aligned_0.05.ply", help="Mesh path relative to data/<scene>")
    parser.add_argument("--znear", type=float, default=0.05)
    parser.add_argument("--zfar", type=float, default=20.0)
    args = parser.parse_args(argv)
    if not 0 < args.znear < args.zfar <= 65.535:
        parser.error("Require 0 < znear < zfar <= 65.535 meters for uint16 millimeter depth")
    root = Path(args.input_dir).expanduser().resolve()
    split_file = root / "splits" / (args.split + ".txt")
    scenes = list(dict.fromkeys(line.strip() for line in split_file.read_text().splitlines() if line.strip()))
    if not scenes:
        raise ValueError(f"ScanNet++ split is empty: {split_file}")
    destination = prepare_output(root, args.output_dir)
    for scene in tqdm(scenes, desc="ScanNet++ scenes"):
        process_scene(root, destination, scene, args.mesh_path, args.znear, args.zfar)
    (destination / "splits").mkdir()
    (destination / "splits" / split_file.name).write_text("\n".join(scenes) + "\n")


if __name__ == "__main__":
    main()
