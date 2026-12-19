"""Map each evaluation split to its RGB, depth and camera files.

The 7-Scenes, Neural RGB-D, DTU and ETH3D frame lists come from Pi3.
Copyright (c) 2025 the authors of Pi3. See licenses/Pi3.txt.
"""

import json
from pathlib import Path

import numpy as np

from .frames import Frame

_CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def frame_indices(dataset: str, task: str) -> dict[str, list[int]]:
    """Frame numbers in evaluation order, before dataset-specific filename formatting."""
    split = "nrgbd_long" if dataset == "nrgbd" and task == "long_seq" else dataset
    if split in {"7scenes", "nrgbd", "dtu", "eth3d", "nyu-v2"}:
        return json.loads((_CONFIGS / f"{split}.json").read_text())

    lengths = json.loads((_CONFIGS / "lengths.json").read_text())
    if split not in lengths:
        raise ValueError(f"Unknown evaluation dataset: {dataset}")
    # KITTI depth starts at frame 5 of each drive. Odometry starts at frame 0.
    start = 5 if split == "kitti" else 0
    # ScanNet subsamples the 90-frame pose split, whereas each NRGBD sequence
    # has 1,000 source frames from which every second frame is selected.
    stride = 1
    if split == "nrgbd_long":
        stride = 2
    elif dataset == "scannetv2" and task == "multi_modal":
        stride = 20
    return {
        name: list(range(start, start + count, stride))
        for name, count in lengths[split].items()
    }


def _intrinsic(fx: float, fy: float, cx: float, cy: float, dtype=np.float32) -> np.ndarray:
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=dtype)


def _trajectory(path: Path, count: int, columns: int) -> np.ndarray:
    rows = np.loadtxt(path, ndmin=2)
    if rows.shape != (count, columns) or not np.isfinite(rows).all():
        raise ValueError(f"{path}: expected {count} finite poses with {columns} columns")
    return rows


def _timestamped(scene: Path, dataset: str, ids: list[int]) -> list[Frame]:
    from scipy.spatial.transform import Rotation

    count = len(ids)
    images = sorted((scene / f"rgb_{count}").glob("*.png"))
    if len(images) != count:
        raise ValueError(f"{scene}: expected {count} RGB frames, found {len(images)}")
    # TUM is a pose benchmark. Bonn uses the corresponding slice of the sorted
    # depth stream, whose timestamps differ from those of the RGB camera.
    depths = [None] * count
    if dataset == "bonn":
        depths = sorted((scene / "depth_110").glob("*.png"))
        if len(depths) != count:
            raise ValueError(f"{scene}: expected {count} depths, found {len(depths)}")

    trajectory = _trajectory(scene / f"groundtruth_{count}.txt", count, 8)
    if dataset == "tum":
        stamps = np.array([float(p.stem) for p in images])
        if np.any(np.abs(stamps - trajectory[:, 0]) > 0.02):
            raise ValueError(f"{scene}: TUM RGB and pose timestamps differ by over 20 ms")
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, :3, :3] = Rotation.from_quat(trajectory[:, 4:]).as_matrix()
    poses[:, :3, 3] = trajectory[:, 1:4]
    intrinsic = _intrinsic(525, 525, 320, 240)
    return [
        Frame(dataset, images[i], depths[i], intrinsic=intrinsic, pose=poses[i])
        for i in ids
    ]


def _scannet(scene: Path, ids: list[int]) -> list[Frame]:
    from scipy.spatial.transform import Rotation

    if (scene / "cam").is_dir():
        color_dir, depth_dir = scene / "color", scene / "depth"
        # CUT3R omits untracked frames from all three streams. Sample every
        # third tracked ID so a missing file cannot renumber later views.
        streams = ((color_dir, "*.jpg"), (depth_dir, "*.png"), (scene / "cam", "*.npz"))
        tracked = sorted({p.stem for folder, pattern in streams for p in folder.glob(pattern)})
        stems = [tracked[3 * i] for i in ids]
        poses = []
        for stem in stems:
            with np.load(scene / "cam" / f"{stem}.npz") as camera:
                if not poses:
                    intrinsic = camera["intrinsics"].astype(np.float32)
                poses.append(camera["pose"])
        poses = np.asarray(poses, dtype=np.float64)
    else:
        # The same split can also be stored as 90 numbered RGB-D pairs.
        stems = [f"frame_{i:04d}" for i in ids]
        color_dir, depth_dir = scene / "color_90", scene / "depth_90"
        intrinsic = _intrinsic(*np.loadtxt(scene / "intrinsic_90.txt"))
        poses = _trajectory(scene / "pose_90.txt", 90, 16).reshape(-1, 4, 4)[ids]

    # Project the measured rotations back onto SO(3) before inverting poses.
    poses[:, :3, :3] = Rotation.from_matrix(poses[:, :3, :3]).as_matrix()
    return [
        Frame(
            "scannetv2",
            color_dir / f"{stem}.jpg",
            depth_dir / f"{stem}.png",
            intrinsic=intrinsic,
            pose=pose,
        )
        for stem, pose in zip(stems, poses)
    ]


def _nrgbd(scene: Path, ids: list[int]) -> list[Frame]:
    rows_needed = 4 * (ids[-1] + 1)
    rows = np.loadtxt(scene / "poses.txt", dtype=np.float32, max_rows=rows_needed)
    if rows.shape != (rows_needed, 4):
        raise ValueError(f"{scene}/poses.txt must contain one 4 x 4 pose per frame")
    poses = rows.reshape(-1, 4, 4)
    poses[:, :, 1:3] *= -1  # OpenGL to OpenCV camera axes
    focal = 554.2562584220408
    intrinsic = _intrinsic(focal, focal, 320, 240)
    return [
        Frame(
            "nrgbd",
            scene / "images" / f"img{i}.png",
            scene / "depth" / f"depth{i}.png",
            intrinsic=intrinsic,
            pose=poses[i],
        )
        for i in ids
    ]


def _odometry(root: Path, name: str, ids: list[int]) -> list[Frame]:
    folder = root / "dataset"
    source = _trajectory(folder / "poses" / f"{name}.txt", len(ids), 12)
    poses = np.tile(np.eye(4), (len(ids), 1, 1))
    poses[:, :3] = source.reshape(-1, 3, 4)
    # Match each left color frame with the same row of the official trajectory.
    images = folder / "sequences" / name / "image_2"
    return [Frame("kitti-odometry", images / f"{i:06d}.png", pose=poses[i]) for i in ids]


def _frames(root: Path, dataset: str, name: str, ids: list[int]) -> list[Frame]:
    scene = root / name
    if dataset == "kitti-odometry":
        return _odometry(root, name, ids)
    if dataset == "nrgbd":
        return _nrgbd(scene, ids)
    if dataset == "scannetv2":
        return _scannet(scene, ids)
    if dataset == "tum":
        return _timestamped(scene, dataset, ids)
    if dataset == "bonn":
        return _timestamped(root / "rgbd_bonn_dataset" / name, dataset, ids)
    if dataset == "7scenes":
        intrinsic = _intrinsic(525, 525, 320, 240)
        return [
            Frame(
                dataset,
                scene / f"frame-{i:06d}.color.png",
                scene / f"frame-{i:06d}.depth.proj.png",
                scene / f"frame-{i:06d}.pose.txt",
                intrinsic=intrinsic,
            )
            for i in ids
        ]
    if dataset == "dtu":
        return [
            Frame(
                dataset,
                scene / "images" / f"{i:08d}.jpg",
                scene / "depths" / f"{i:08d}.npy",
                scene / "cams" / f"{i:08d}_cam.txt",
                scene / "binary_masks" / f"{i:08d}.png",
            )
            for i in ids
        ]
    if dataset == "eth3d":
        # Use the original sorted filenames so a missing photo cannot shift the split.
        stems = json.loads((_CONFIGS / "eth3d_images.json").read_text())[name]
        return [
            Frame(
                dataset,
                scene / "images" / "custom_undistorted" / f"{stems[i]}.JPG",
                scene / "ground_truth_depth" / "custom_undistorted" / f"{stems[i]}.JPG",
                scene / "custom_undistorted_cam" / f"{stems[i]}.npz",
            )
            for i in ids
        ]
    if dataset == "sintel":
        folder = root / "training"
        return [
            Frame(
                dataset,
                folder / "final" / name / f"frame_{i + 1:04d}.png",
                folder / "depth" / name / f"frame_{i + 1:04d}.dpt",
                folder / "camdata_left" / name / f"frame_{i + 1:04d}.cam",
            )
            for i in ids
        ]
    if dataset == "nyu-v2":
        intrinsic = _intrinsic(518.8579, 519.4696, 325.5824, 253.7362, np.float64)
        return [
            Frame(
                dataset,
                scene / "nyu_images" / f"{i:05d}.png",
                scene / "nyu_depths" / f"{i:05d}.npy",
                intrinsic=intrinsic,
            )
            for i in ids
        ]
    if dataset == "kitti":
        folder = root / "depth_selection" / "val_selection_cropped"
        intrinsic = _intrinsic(721.5377, 721.5377, 609.5593, 172.8540, np.float64)
        return [
            Frame(
                dataset,
                folder / "image_gathered" / name / f"{i:010d}.png",
                folder / "groundtruth_depth_gathered" / name / f"{i:010d}.png",
                intrinsic=intrinsic,
            )
            for i in ids
        ]
    raise ValueError(f"Unknown evaluation dataset: {dataset}")


def sequences(
    root: Path, dataset: str, task: str, sequence: str | None = None, *, limit: int | None = None
) -> dict[str, list[Frame]]:
    """Resolve selected paths. A single sequence can be evaluated independently."""
    splits = frame_indices(dataset, task)
    if sequence is not None:
        if sequence not in splits:
            raise ValueError(f"{sequence!r} is not in the {dataset} split for {task}")
        splits = {sequence: splits[sequence]}
    root = Path(root)
    folder = root / dataset
    if dataset == "kitti-odometry" and not folder.exists() and (root / "kitti_odometry").is_dir():
        folder = root / "kitti_odometry"
    return {name: _frames(folder, dataset, name, ids[:limit]) for name, ids in splits.items()}
