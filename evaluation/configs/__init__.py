"""Supported datasets and inference settings for each evaluation task."""

WIDTH = 518
ODOMETRY_QUEUE = 500
CHUNK_SIZE = 60
OVERLAP = 30
INDOOR_LENGTHS = tuple(range(50, 501, 50))
INDOOR_QUEUE = 150
OFFLINE_LIMIT = 300

SINGLE_IMAGE = ("sintel", "kitti", "nyu-v2")
DATASETS = {
    "mv_recon": ("7scenes", "nrgbd", "dtu"),
    "relpose": ("sintel", "tum", "scannetv2"),
    "videodepth": ("sintel", "bonn", "eth3d"),
    "monodepth": SINGLE_IMAGE,
    "long_seq": ("kitti-odometry", "nrgbd"),
    "multi_modal": ("7scenes", "eth3d", "scannetv2"),
    "depthcompletion": SINGLE_IMAGE,
}
# The keys also name the corresponding rows in the results file.
OBSERVATIONS = {
    "K": ("intrinsic",),
    "P": ("extrinsic",),
    "D": ("depth",),
    "KP": ("intrinsic", "extrinsic"),
    "KD": ("intrinsic", "depth"),
    "PD": ("extrinsic", "depth"),
    "KPD": ("intrinsic", "extrinsic", "depth"),
}
PATTERNS = ("uniform", "lidar", "sfm", "grid")


def task_settings(task: str, dataset: str) -> list[tuple[str, str | None, int | None]]:
    """Return the (mode, input variant, view count) combinations for a task and dataset."""
    if task == "long_seq":
        if dataset == "kitti-odometry":
            return [("hybrid", None, None), ("long", None, None)]
        return [
            ("offline" if length <= OFFLINE_LIMIT else "hybrid", None, length)
            for length in INDOOR_LENGTHS
        ]
    if task == "multi_modal":
        return [("offline", fields, None) for fields in OBSERVATIONS]
    if task == "depthcompletion":
        return [("offline", pattern, None) for pattern in PATTERNS]
    if task == "monodepth":
        return [("offline", None, None)]
    return [("offline", None, None), ("online", None, None)]
