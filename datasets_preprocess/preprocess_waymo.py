#!/usr/bin/env python3
# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_waymo.py

"""Export Waymo Perception TFRecords and supplied invalid-frame filtering.

Uses the Waymo TensorFlow SDK environment. Output is train/<sequence> with
flat JPG/EXR/NPZ frames plus the per-camera metadata used by the training loader.
"""

from __future__ import annotations

import argparse
import json
import os
import os.path as osp
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
import cv2
import h5py
import numpy as np
import PIL.Image
from tqdm import tqdm

from datasets_preprocess.common import prepare_output
from datasets_preprocess.utils import cropping


def inv(matrix):
    return np.linalg.inv(matrix)


def geotrf(transform, points):
    """Apply the affine homogeneous transforms used for camera and pixel coordinates."""
    points = np.asarray(points)
    shape = points.shape[:-1]
    columns = points.shape[-1]
    transform = transform.swapaxes(-1, -2)
    transformed = points @ transform[..., :-1, :] + transform[..., -1:, :]
    return transformed[..., :columns].reshape(*shape, columns)


def _list_sequences(db_root):
    print(">> Looking for sequences in", db_root)
    res = sorted(f for f in os.listdir(db_root) if f.endswith(".tfrecord"))
    print(f"    found {len(res)} sequences")
    return res


def process_one_seq(db_root, output_dir, seq):
    out_dir = osp.join(output_dir, seq)
    os.makedirs(out_dir)
    calib_path = osp.join(out_dir, "calib.json")

    import tensorflow.compat.v1 as tf

    try:
        with tf.device("/CPU:0"):
            calib, frames = extract_frames_one_seq(osp.join(db_root, seq))
    except RuntimeError as error:
        raise RuntimeError(f"Waymo extraction failed: {osp.join(db_root, seq)}") from error
    if not frames or not calib:
        raise ValueError(f"Waymo sequence has no frames or camera calibration: {seq!r}")

    for f, (frame_name, views) in enumerate(tqdm(frames, leave=False)):
        for cam_idx, view in views.items():
            img = PIL.Image.fromarray(view.pop("img"))
            img.save(osp.join(out_dir, f"{f:05d}_{cam_idx}.jpg"))
            np.savez(osp.join(out_dir, f"{f:05d}_{cam_idx}.npz"), **view)

    with open(calib_path, "w") as f:
        json.dump(calib, f)


def extract_frames_one_seq(filename):
    import tensorflow.compat.v1 as tf

    if not tf.executing_eagerly():
        tf.enable_eager_execution()
    from waymo_open_dataset import dataset_pb2 as open_dataset
    from waymo_open_dataset.utils import frame_utils

    print(">> Opening", filename)
    dataset = tf.data.TFRecordDataset(filename, compression_type="")

    calib = None
    frames = []

    for data in tqdm(dataset, leave=False):
        frame = open_dataset.Frame()
        frame.ParseFromString(bytearray(data.numpy()))

        content = frame_utils.parse_range_image_and_camera_projection(frame)
        range_images, camera_projections, _, range_image_top_pose = content

        views = {}
        frames.append((frame.context.name, views))

        # once in a sequence, read camera calibration info
        if calib is None:
            calib = []
            for cam in frame.context.camera_calibrations:
                calib.append(
                    (
                        cam.name,
                        dict(
                            width=cam.width,
                            height=cam.height,
                            intrinsics=list(cam.intrinsic),
                            extrinsics=list(cam.extrinsic.transform),
                        ),
                    )
                )

        # convert LIDAR to pointcloud
        points, cp_points = frame_utils.convert_range_image_to_point_cloud(
            frame, range_images, camera_projections, range_image_top_pose
        )

        # 3d points in vehicle frame.
        points_all = np.concatenate(points, axis=0)
        cp_points_all = np.concatenate(cp_points, axis=0)

        # The distance between lidar points and vehicle frame origin.
        cp_points_all_tensor = tf.constant(cp_points_all, dtype=tf.int32)

        for i, image in enumerate(frame.images):
            # select relevant 3D points for this view
            mask = tf.equal(cp_points_all_tensor[..., 0], image.name)
            cp_points_msk_tensor = tf.cast(
                tf.gather_nd(cp_points_all_tensor, tf.where(mask)), dtype=tf.float32
            )

            pose = np.asarray(image.pose.transform).reshape(4, 4)
            timestamp = image.pose_timestamp

            rgb = tf.image.decode_jpeg(image.image).numpy()

            pix = cp_points_msk_tensor[..., 1:3].numpy().round().astype(np.int16)
            pts3d = points_all[mask.numpy()]

            views[image.name] = dict(
                img=rgb, pose=pose, pixels=pix, pts3d=pts3d, timestamp=timestamp
            )


    return calib, frames


def crop_one_seq(input_dir, output_dir, seq, resolution=518):
    seq_dir = osp.join(input_dir, seq)
    out_dir = osp.join(output_dir, seq)
    os.makedirs(out_dir)

    # load calibration file
    try:
        with open(osp.join(seq_dir, "calib.json")) as f:
            calib = json.load(f)
    except OSError as error:
        raise OSError(f"Could not read Waymo calibration for sequence {seq!r}: {seq_dir}") from error
    if not calib:
        raise ValueError(f"Waymo camera calibration is empty: {seq_dir}")

    axes_transformation = np.array(
        [[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]
    )

    cam_K = {}
    cam_distortion = {}
    cam_res = {}
    cam_to_car = {}
    for cam_idx, cam_info in calib:
        cam_idx = str(cam_idx)
        cam_res[cam_idx] = (W, H) = (cam_info["width"], cam_info["height"])
        f1, f2, cx, cy, k1, k2, p1, p2, k3 = cam_info["intrinsics"]
        cam_K[cam_idx] = np.asarray([(f1, 0, cx), (0, f2, cy), (0, 0, 1)])
        cam_distortion[cam_idx] = np.asarray([k1, k2, p1, p2, k3])
        cam_to_car[cam_idx] = np.asarray(cam_info["extrinsics"]).reshape(
            4, 4
        )  # cam-to-vehicle

    frames = sorted(f[:-3] for f in os.listdir(seq_dir) if f.endswith(".jpg"))
    if not frames:
        raise ValueError(f"Waymo extraction produced no RGB frames: {seq_dir}")

    for frame in tqdm(frames, leave=False):
        cam_idx = frame[-2]
        if cam_idx not in "12345":
            raise ValueError(f"Invalid Waymo camera in sequence {seq!r}, frame {frame!r}")
        if cam_idx == "5":
            continue  # The formal training loader samples cameras 1–4.
        data = np.load(osp.join(seq_dir, frame + "npz"))
        car_to_world = data["pose"]
        W, H = cam_res[cam_idx]

        # load depthmap
        pos2d = data["pixels"].round().astype(np.uint16)
        x, y = pos2d.T
        pts3d = data["pts3d"]  # already in the car frame
        pts3d = geotrf(axes_transformation @ inv(cam_to_car[cam_idx]), pts3d)
        # OpenCV camera axes: right, down, forward; LiDAR coordinates are meters.

        # load image
        image_path = osp.join(seq_dir, frame + "jpg")
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not decode Waymo RGB in sequence {seq!r}: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # downscale image
        output_resolution = (resolution, 1) if W > H else (1, resolution)
        image, _, intrinsics2 = cropping.rescale_image_depthmap(
            image, None, cam_K[cam_idx], output_resolution
        )
        image.save(osp.join(out_dir, frame + "jpg"), quality=80)

        # Store projected camera-z in meters, matching the loader's EXR input.
        W, H = image.size
        depthmap = np.zeros((H, W), dtype=np.float32)
        pos2d = (
            geotrf(intrinsics2 @ inv(cam_K[cam_idx]), pos2d).round().astype(np.int16)
        )
        x, y = pos2d.T
        depthmap[y.clip(min=0, max=H - 1), x.clip(min=0, max=W - 1)] = pts3d[:, 2]
        depth_path = osp.join(out_dir, frame + "exr")
        if not cv2.imwrite(depth_path, depthmap):
            raise OSError(f"Could not write depth image: {depth_path}")

        # Camera-to-world includes the vehicle-to-OpenCV axis conversion.
        cam2world = car_to_world @ cam_to_car[cam_idx] @ inv(axes_transformation)
        np.savez(
            osp.join(out_dir, frame + "npz"),
            intrinsics=intrinsics2,
            cam2world=cam2world,
            distortion=cam_distortion[cam_idx],
        )


def _extract_task(task):
    process_one_seq(*task)


def _crop_task(task):
    crop_one_seq(*task)


def _map(function, tasks, workers, description):
    if workers == 1:
        for task in tqdm(tasks, desc=description):
            function(task)
    else:
        with ProcessPoolExecutor(workers) as pool:
            list(tqdm(pool.map(function, tasks), total=len(tasks), desc=description))


def read_invalid_pairs(path):
    """Read the supplied CUT3R exclusion pairs; never invent empty replacements."""
    result = {}
    with h5py.File(path, "r") as handle:
        for scene in handle:
            values = handle[scene]["invalid_pairs"][:]
            result[scene] = {tuple(value.decode("utf-8").split("_")) for value in values}
    return result


def write_indexes(output, invalid):
    sequence_list = []
    for scene in sorted(path for path in output.iterdir() if path.is_dir()):
        rejected = invalid.get(scene.name, set())
        for image in scene.glob("*.jpg"):
            for suffix in (".exr", ".npz"):
                required = image.with_suffix(suffix)
                if not required.is_file():
                    raise FileNotFoundError(f"Incomplete Waymo frame in {scene.name!r}: {required}")
        # The formal loader uses cameras 1–4; the fifth camera is not sampled.
        for camera in range(1, 5):
            names = sorted(
                path.stem for path in scene.glob(f"*_{camera}.jpg")
                if (path.stem.split("_")[1], path.stem.split("_")[0]) not in rejected
            )
            if not names:
                continue
            (scene / str(camera)).mkdir(exist_ok=True)
            (scene / f"scenes_{camera}.json").write_text(json.dumps({"image_names": names, "num_images": len(names)}))
            sequence_list.append(f"{scene.name}/{camera}")
    if not sequence_list:
        raise ValueError("No Waymo camera sequences remained after invalid-frame filtering")
    (output / "sequence_list.txt").write_text("\n".join(sequence_list) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Official training *.tfrecord files")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--invalid-file", required=True, help="Supplied CUT3R invalid_files.h5 exclusion asset")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    root = Path(args.input_dir).expanduser().resolve()
    invalid_file = Path(args.invalid_file).expanduser().resolve()
    invalid = read_invalid_pairs(invalid_file)
    sequences = _list_sequences(root)
    if not sequences:
        raise ValueError(f"No Waymo TFRecords found: {root}")
    # Decoding/range-image conversion uses the SDK's CPU path, not model GPUs.
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    destination = prepare_output(root, args.output_dir)
    output = destination / "train"
    output.mkdir()
    with TemporaryDirectory(prefix=".waymo-cache-", dir=destination) as temporary:
        _map(_extract_task, [(str(root), temporary, name) for name in sequences], args.workers, "Extract Waymo")
        _map(_crop_task, [(temporary, str(output), name) for name in sequences], args.workers, "Prepare Waymo")
    shutil.copy2(invalid_file, destination / "invalid_files.h5")
    write_indexes(output, invalid)


if __name__ == "__main__":
    main()
