# Adapted from CUT3R dataset preparation code.
# See THIRD_PARTY_NOTICES.md for upstream licensing.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_arkitscenes_highres.py

"""Prepare ARKitScenes high-resolution depth with paired VGA RGB and cameras.

Input: Training/<scene>/{vga_wide,highres_depth,vga_wide_intrinsics,lowres_wide.traj}.
Output keeps Training/<scene> with paired images and scene_metadata.npz.
Depth PNGs store millimeters; trajectories are OpenCV camera-to-world poses.
"""

from __future__ import annotations

import argparse
import decimal
import math
import os
import os.path as osp
from bisect import bisect_left
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import quaternion
from scipy import interpolate
from tqdm import tqdm

from datasets_preprocess.common import prepare_output


def value_to_decimal(value, decimal_places):
    decimal.getcontext().rounding = decimal.ROUND_HALF_UP
    return decimal.Decimal(str(float(value))).quantize(
        decimal.Decimal("1e-{}".format(decimal_places))
    )


def closest(value, sorted_list):
    index = bisect_left(sorted_list, value)
    if index == 0:
        return sorted_list[0]
    elif index == len(sorted_list):
        return sorted_list[-1]
    else:
        value_before = sorted_list[index - 1]
        value_after = sorted_list[index]
        if value_after - value < value - value_before:
            return value_after
        else:
            return value_before


def get_up_vectors(pose_device_to_world):
    return np.matmul(pose_device_to_world, np.array([[0.0], [-1.0], [0.0], [0.0]]))


def get_right_vectors(pose_device_to_world):
    return np.matmul(pose_device_to_world, np.array([[1.0], [0.0], [0.0], [0.0]]))


def read_traj(traj_path):
    quaternions = []
    poses = []
    timestamps = []
    poses_p_to_w = []
    with open(traj_path) as f:
        traj_lines = f.readlines()
        for line_number, line in enumerate(traj_lines, start=1):
            tokens = line.split()
            if len(tokens) != 7:
                raise ValueError(f"Expected 7 trajectory values at {traj_path}:{line_number}")
            traj_timestamp = float(tokens[0])

            timestamps_decimal_value = value_to_decimal(traj_timestamp, 3)
            timestamps.append(
                float(timestamps_decimal_value)
            )  # for spline interpolation

            angle_axis = [float(tokens[1]), float(tokens[2]), float(tokens[3])]
            r_w_to_p, _ = cv2.Rodrigues(np.asarray(angle_axis))
            t_w_to_p = np.asarray(
                [float(tokens[4]), float(tokens[5]), float(tokens[6])]
            )

            pose_w_to_p = np.eye(4)
            pose_w_to_p[:3, :3] = r_w_to_p
            pose_w_to_p[:3, 3] = t_w_to_p

            pose_p_to_w = np.linalg.inv(pose_w_to_p)

            r_p_to_w_as_quat = quaternion.from_rotation_matrix(pose_p_to_w[:3, :3])
            t_p_to_w = pose_p_to_w[:3, 3]
            poses_p_to_w.append(pose_p_to_w)
            poses.append(t_p_to_w)
            quaternions.append(r_p_to_w_as_quat)
    return timestamps, poses, quaternions, poses_p_to_w


def rotate_intrinsics(calibration, orientation: str) -> list[float]:
    """Rotate [width, height, fx, fy, cx, cy] with the RGB pixel grid.

    RIGHT/LEFT describe the source sky direction, so the image is rotated
    counterclockwise/clockwise, respectively. Pixel indices end at W-1 and H-1.
    """
    width, height, fx, fy, cx, cy = calibration
    if orientation == "UP":
        return [width, height, fx, fy, cx, cy]
    if orientation == "RIGHT":
        return [height, width, fy, fx, cy, width - 1 - cx]
    if orientation == "LEFT":
        return [height, width, fy, fx, height - 1 - cy, cx]
    if orientation == "DOWN":
        return [width, height, fx, fy, width - 1 - cx, height - 1 - cy]
    raise ValueError(f"Unknown ARKitScenes orientation: {orientation!r}")


def process_scene(args):
    """Synchronize one high-resolution scene and write paired frames and metadata."""
    rootdir, outdir, split, scene = args
    scene_dir = osp.join(rootdir, split, scene)
    output_dir = osp.join(outdir, split, scene)
    depth_dir = osp.join(scene_dir, "highres_depth")
    rgb_dir = osp.join(scene_dir, "vga_wide")
    intrinsics_dir = osp.join(scene_dir, "vga_wide_intrinsics")
    traj_path = osp.join(scene_dir, "lowres_wide.traj")

    # Only a subset of ARKitScenes provides the high-resolution depth stream.
    if not all(osp.exists(path) for path in (depth_dir, rgb_dir, intrinsics_dir, traj_path)):
        return None

    depth_files = sorted(os.listdir(depth_dir))
    image_files = sorted(os.listdir(rgb_dir))
    timestamps, positions, quaternions, camera_poses = read_traj(traj_path)
    if len(timestamps) < 2:
        raise ValueError(f"At least two trajectory samples are required: {traj_path}")
    positions = np.array(positions)
    quaternions = np.array(quaternions, dtype=np.quaternion)
    quaternions = quaternion.unflip_rotors(quaternions)
    timestamps = np.array(timestamps)

    # Interpolate poses at depth timestamps, retaining the original matching window.
    all_depths = sorted(
        [(name, name.split(".png")[0].split("_")[1]) for name in depth_files],
        key=lambda item: float(item[1]),
    )
    selected_depths = []
    timestamps_selected = []
    timestamp_min, timestamp_max = timestamps.min(), timestamps.max()
    for basename, timestamp in all_depths:
        timestamp = float(timestamp)
        if timestamp < timestamp_min or timestamp > timestamp_max:
            continue
        selected_depths.append((basename, timestamp))
        timestamps_selected.append(timestamp)
    if not selected_depths:
        print(f"Skipping {scene}: no depth frames within the trajectory")
        return None

    orientation, trajectories, intrinsics, images, depths, source_images = (
        convert_scene_metadata(
            scene, intrinsics_dir, timestamps, quaternions, positions,
            camera_poses, image_files, selected_depths, timestamps_selected,
        )
    )
    if not images:
        print(f"Skipping {scene}: no timestamp-aligned frames")
        return None

    os.makedirs(osp.join(output_dir, "vga_wide"), exist_ok=True)
    os.makedirs(osp.join(output_dir, "highres_depth"), exist_ok=True)
    for image_name, depth_name, source_image in zip(images, depths, source_images):
        rgb_path = osp.join(rgb_dir, source_image)
        depth_path = osp.join(depth_dir, depth_name)
        if not osp.isfile(rgb_path) or not osp.isfile(depth_path):
            raise FileNotFoundError(
                f"ARKitScenes RGB/depth pair is missing: {rgb_path}, {depth_path}"
            )
        with Image.open(rgb_path) as original:
            image = original.copy()
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise ValueError(f"Could not read ARKitScenes depth image: {depth_path}")

        # RGB, depth, pose axes and intrinsics must describe the same rotated camera.
        if orientation == "RIGHT":
            image = image.transpose(Image.Transpose.ROTATE_90)
            depth = cv2.rotate(depth, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif orientation == "LEFT":
            image = image.transpose(Image.Transpose.ROTATE_270)
            depth = cv2.rotate(depth, cv2.ROTATE_90_CLOCKWISE)
        elif orientation == "DOWN":
            image = image.transpose(Image.Transpose.ROTATE_180)
            depth = cv2.rotate(depth, cv2.ROTATE_180)

        image.save(osp.join(output_dir, "vga_wide", image_name.replace(".png", ".jpg")))
        depth = cv2.resize(depth, image.size, interpolation=cv2.INTER_NEAREST)
        depth_output = osp.join(output_dir, "highres_depth", depth_name)
        if not cv2.imwrite(depth_output, depth):
            raise OSError(f"Could not write ARKitScenes depth image: {depth_output}")

    # Index a scene only after every paired file has been written successfully.
    np.savez(
        osp.join(output_dir, "scene_metadata.npz"),
        trajectories=trajectories, intrinsics=intrinsics, images=images,
    )
    return osp.join(split, scene)


def convert_scene_metadata(
    scene_subdir,
    intrinsics_dir,
    timestamps,
    quaternions,
    poses,
    poses_cam_to_world,
    all_images,
    selected_depths,
    timestamps_selected,
):
    # Rotate the camera axes to match the scene's upright RGB orientation.
    sky_direction_scene, rotated_to_cam = find_scene_orientation(poses_cam_to_world)

    # Interpolate translation and rotation at the same selected depth timestamps.
    timestamps_selected = np.array(timestamps_selected)
    spline = interpolate.interp1d(timestamps, poses, kind="linear", axis=0)
    interpolated_rotations = quaternion.squad(
        quaternions, timestamps, timestamps_selected
    )
    interpolated_positions = spline(timestamps_selected)

    trajectories = []
    intrinsics = []
    images = []
    depths = []
    source_images = []
    for i, (basename, frame_id) in enumerate(selected_depths):
        intrinsic_fn = osp.join(intrinsics_dir, f"{scene_subdir}_{frame_id}.pincam")
        search_interval = int(0.1 / 0.001)
        for timestamp in range(-search_interval, search_interval + 1):
            if osp.exists(intrinsic_fn):
                break
            intrinsic_fn = osp.join(
                intrinsics_dir,
                f"{scene_subdir}_{float(frame_id) + timestamp * 0.001:.3f}.pincam",
            )
        if not osp.exists(intrinsic_fn):
            print(f"No intrinsics near timestamp {frame_id}: {intrinsic_fn}")
            continue

        image_path = "{}_{}.png".format(scene_subdir, frame_id)
        search_interval = int(0.001 / 0.001)
        for timestamp in range(-search_interval, search_interval + 1):
            if image_path in all_images:
                break
            image_path = "{}_{}.png".format(
                scene_subdir, float(frame_id) + timestamp * 0.001
            )
        if image_path not in all_images:
            print(f"No RGB frame near timestamp {frame_id} in {scene_subdir}")
            continue

        calibration = np.loadtxt(intrinsic_fn)  # [width, height, fx, fy, cx, cy]

        pose = np.eye(4)
        pose[:3, :3] = quaternion.as_rotation_matrix(interpolated_rotations[i])
        pose[:3, 3] = interpolated_positions[i]

        # A nearby RGB timestamp can differ from the depth timestamp. Keep its
        # source name, but export both files under the depth basename for pairing.
        images.append(basename)
        depths.append(basename)
        source_images.append(image_path)
        intrinsics.append(rotate_intrinsics(calibration, sky_direction_scene))
        trajectories.append(
            pose @ rotated_to_cam
        )  # pose_cam_to_world @ rotated_to_cam = rotated(cam) to world

    return sky_direction_scene, trajectories, intrinsics, images, depths, source_images


def find_scene_orientation(poses_cam_to_world):
    if len(poses_cam_to_world) > 0:
        up_vector = sum(get_up_vectors(p) for p in poses_cam_to_world) / len(
            poses_cam_to_world
        )
        right_vector = sum(get_right_vectors(p) for p in poses_cam_to_world) / len(
            poses_cam_to_world
        )
        up_world = np.array([[0.0], [0.0], [1.0], [0.0]])
    else:
        up_vector = np.array([[0.0], [-1.0], [0.0], [0.0]])
        right_vector = np.array([[1.0], [0.0], [0.0], [0.0]])
        up_world = np.array([[0.0], [0.0], [1.0], [0.0]])

    # value between 0, 180
    device_up_to_world_up_angle = (
        np.arccos(np.clip(np.dot(np.transpose(up_world), up_vector), -1.0, 1.0)).item()
        * 180.0
        / np.pi
    )
    device_right_to_world_up_angle = (
        np.arccos(
            np.clip(np.dot(np.transpose(up_world), right_vector), -1.0, 1.0)
        ).item()
        * 180.0
        / np.pi
    )

    up_closest_to_90 = abs(device_up_to_world_up_angle - 90.0) < abs(
        device_right_to_world_up_angle - 90.0
    )
    if up_closest_to_90:
        if not (abs(device_up_to_world_up_angle - 90.0) < 45.0):
            raise ValueError("ARKitScenes camera poses do not define an upright scene orientation")
        if device_right_to_world_up_angle > 90.0:
            sky_direction_scene = "LEFT"
            cam_to_rotated_q = quaternion.from_rotation_vector(
                [0.0, 0.0, math.pi / 2.0]
            )
        else:
            sky_direction_scene = "RIGHT"
            cam_to_rotated_q = quaternion.from_rotation_vector(
                [0.0, 0.0, -math.pi / 2.0]
            )
    else:
        if not (abs(device_right_to_world_up_angle - 90.0) < 45.0):
            raise ValueError("ARKitScenes camera poses do not define an upright scene orientation")
        if device_up_to_world_up_angle > 90.0:
            sky_direction_scene = "DOWN"
            cam_to_rotated_q = quaternion.from_rotation_vector([0.0, 0.0, math.pi])
        else:
            sky_direction_scene = "UP"
            cam_to_rotated_q = quaternion.quaternion(1, 0, 0, 0)
    cam_to_rotated = np.eye(4)
    cam_to_rotated[:3, :3] = quaternion.as_rotation_matrix(cam_to_rotated_q)
    rotated_to_cam = np.linalg.inv(cam_to_rotated)
    return sky_direction_scene, rotated_to_cam


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="ARKitScenes root containing Training/<scene>")
    parser.add_argument("--output-dir", required=True, help="New highres_raw output directory")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--split", choices=["Training", "Validation"], default="Training")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = Path(args.input_dir).expanduser().resolve()
    split_root = root / args.split
    if not split_root.is_dir():
        raise FileNotFoundError(f"ARKitScenes split not found: {split_root}")
    scenes = sorted(path.name for path in split_root.iterdir() if path.is_dir())
    if not scenes:
        raise ValueError(f"No ARKitScenes scenes found in {split_root}")
    destination = prepare_output(root, args.output_dir)
    tasks = [(str(root), str(destination), args.split, scene) for scene in scenes]
    if args.workers == 1:
        results = [process_scene(task) for task in tqdm(tasks, desc="ARKitScenes")]
    else:
        with Pool(args.workers) as pool:
            results = list(tqdm(pool.imap(process_scene, tasks), total=len(tasks), desc="ARKitScenes"))
    valid = [name for name in results if name is not None]
    if not valid:
        raise ValueError("No eligible high-resolution ARKitScenes scenes were produced")
    (destination / "sequence_list.txt").write_text("\n".join(valid) + "\n")
    print(f"Prepared {len(valid)} ARKitScenes scenes in {destination}; skipped {len(scenes) - len(valid)}")


if __name__ == "__main__":
    main()
