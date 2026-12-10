# Adapted from CUT3R dataset preprocessing; see licenses/CUT3R.txt.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_mp3d.py

"""Prepare Matterport3D scans with their image-overlap sampling metadata.

Output is <scan>/{rgb,depth,cam} plus overlap.npy; depth is camera-z
in meters and camera files contain OpenCV camera-to-world poses.
"""

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from datasets_preprocess.common import prepare_output

def process_image(args):
    """Convert one frame; depth units are 1/4000 meter and poses are camera-to-world."""
    (
        i,
        paths,
        K,
        pose,
        img_dir,
        depth_dir,
        out_rgb_dir,
        out_depth_dir,
        out_cam_dir,
        R_conv,
    ) = args
    depth_path, img_path = paths
    img_path_full = os.path.join(img_dir, img_path)
    depth_path_full = os.path.join(depth_dir, depth_path)
    depth = cv2.imread(depth_path_full, cv2.IMREAD_ANYDEPTH)
    if depth is None:
        raise ValueError(f"Cannot decode Matterport3D depth: {depth_path_full}")
    depth = depth.astype(np.float32)
    depth = depth / 4000.0
    pose_adjusted = pose @ R_conv
    basename = f"{i:06d}"
    out_img_path = os.path.join(out_rgb_dir, basename + ".png")
    out_depth_path = os.path.join(out_depth_dir, basename + ".npy")
    out_cam_path = os.path.join(out_cam_dir, basename + ".npz")
    # Copy encoded RGB bytes unchanged; prepared names match the training loader.
    shutil.copyfile(img_path_full, out_img_path)
    np.save(out_depth_path, depth)
    np.savez(out_cam_path, intrinsics=K, pose=pose_adjusted)


def process_scene(root, output, scene, workers):
    scene_dir = root / scene
    image_dir = scene_dir / "undistorted_color_images"
    depth_dir = scene_dir / "undistorted_depth_images"
    camera_file = scene_dir / "undistorted_camera_parameters" / f"{scene}.conf"
    overlap_file = scene_dir / "image_overlap_data" / f"{scene}_iis.txt"
    # The training loader uses these image-index overlap edges for frame sampling.
    overlap = []
    with overlap_file.open() as stream:
        for line in stream:
            parts = line.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed Matterport3D overlap row in {overlap_file}: {line.strip()!r}")
            overlap.append([int(parts[1]), int(parts[2]), float(parts[3])])
    intrinsics, camera_poses, image_files = [], [], []
    current_intrinsics = None
    with camera_file.open() as stream:
        for line in stream:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "intrinsics_matrix":
                fx, cx, fy, cy = float(parts[1]), float(parts[3]), float(parts[5]), float(parts[6])
                current_intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
            elif parts[0] == "scan":
                image_files.append((parts[1], parts[2]))
                camera_poses.append(np.array(list(map(float, parts[3:]))).reshape(4, 4))
                if current_intrinsics is not None:
                    intrinsics.append(current_intrinsics.copy())
    if not image_files:
        raise ValueError(f"No Matterport3D camera frames in {camera_file}")
    if not overlap:
        raise ValueError(f"No Matterport3D image-overlap pairs in {overlap_file}")
    if not (len(image_files) == len(intrinsics) == len(camera_poses)):
        raise ValueError(f"Inconsistent Matterport3D calibration: {camera_file}")

    destination = output / scene
    destination.mkdir()
    np.save(destination / "overlap.npy", np.array(overlap))
    rgb_out, depth_out, camera_out = (destination / name for name in ["rgb", "depth", "cam"])
    for folder in [rgb_out, depth_out, camera_out]:
        folder.mkdir()
    # Convert source OpenGL camera axes while preserving world-space translations.
    conversion = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]], dtype=np.float32)
    tasks = [
        (i, paths, K, pose, str(image_dir), str(depth_dir), str(rgb_out), str(depth_out), str(camera_out), conversion)
        for i, (paths, K, pose) in enumerate(zip(image_files, intrinsics, camera_poses))
    ]
    if workers == 1:
        for task in tqdm(tasks, desc=scene, leave=False):
            process_image(task)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            list(tqdm(executor.map(process_image, tasks), total=len(tasks), desc=scene))
    return len(tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Extracted v1/scans directory.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-list", type=Path, help="Optional official training scan IDs, one per line.")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    scenes = sorted(p.name for p in args.input_dir.iterdir() if p.is_dir())
    if args.scene_list is not None:
        scene_list = args.scene_list.expanduser().resolve()
        selected = {line.strip() for line in scene_list.read_text().splitlines() if line.strip()}
        missing = selected - set(scenes)
        if missing:
            raise ValueError(f"Training scans not found: {sorted(missing)}")
        scenes = [scene for scene in scenes if scene in selected]
    if not scenes:
        raise ValueError("No Matterport3D scans selected")
    output = prepare_output(args.input_dir, args.output_dir)
    frame_count = 0
    for scene in tqdm(scenes, desc="Scenes"):
        frame_count += process_scene(args.input_dir, output, scene, args.workers)
    print(f"Prepared {len(scenes)} Matterport3D scans ({frame_count} frames) in {output}")


if __name__ == "__main__":
    main()
