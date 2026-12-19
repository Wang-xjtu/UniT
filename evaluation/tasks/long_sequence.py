"""Evaluate KITTI odometry and Neural RGB-D trajectory and depth errors."""

from __future__ import annotations

import numpy as np
import torch

from evaluation.configs import CHUNK_SIZE, INDOOR_QUEUE, ODOMETRY_QUEUE, OVERLAP, WIDTH
from evaluation.metrics import pose_metrics
from evaluation.metrics.depth import valid_depth_pairs
from evaluation.tasks.inputs import prepare_views
from unit.inference._cache import release_caches
from unit.inference._long_alignment import align_overlaps, chunk_ranges, compose_sim3
from unit.inference.long import _load_chunk, _predict_chunk, _validate_image_sizes
from unit.utils.geometry import closed_form_inverse_se3, to_hmat
from unit.utils.runtime import inference_precision


def _record_depth_errors(points, depths, squared_errors, offset):
    """Keep only valid squared residuals, in the same order as the full video."""
    z = points[0, ..., 2].contiguous().cpu()
    for prediction, reference in zip(z, depths):
        pred, gt = valid_depth_pairs(prediction, reference, "nrgbd")
        end = offset + gt.numel()
        squared_errors[offset:end] = (pred - gt).square()
        offset = end
    return offset


@torch.inference_mode()
def _rgb_trajectory(model, count, load, queue):
    """Run one continuous stream. A queue of None selects a single offline pass.

    Keep one reference pose across all groups. In particular, a new image read
    must not reset the KV cache or start a new camera coordinate system.
    """
    device = next(model.parameters()).device
    precision = inference_precision(device)
    first = min(queue or count, count)
    reference = None
    poses, cameras = [], []
    squared_errors = None
    valid_pixels = 0
    release_caches(model)
    try:
        start = 0
        while start < count:
            end = first if start == 0 else start + 1
            images, views = load(start, end)
            images = images.to(device)
            _, n, _, h, w = images.shape
            if start == 0 and queue is not None:
                model.setup_caches(1, h, w, 14, precision, device, queue)
            with torch.autocast(device.type, dtype=precision, enabled=device.type == "cuda"):
                output = model(
                    images=images, group_size=n,
                    ray_depth=images.new_zeros((1, n, h, w, 3)),
                    extrinsics=images.new_zeros((1, n, 3, 4)),
                )
            w2c = to_hmat(output["extrinsics"])[0]
            if reference is None:
                reference = closed_form_inverse_se3(w2c[:1])
            # Normalize in FP32. Only the final camera-to-world conversion
            # used mixed precision in the continuous-sequence benchmark.
            normalized = w2c @ reference
            with torch.autocast(device.type, dtype=precision, enabled=device.type == "cuda"):
                poses.append(closed_form_inverse_se3(normalized).cpu().numpy())
            if views is not None:
                # NRGBD uses one reduction over all valid pixels, irrespective
                # of how many views were processed together in each group.
                if squared_errors is None:
                    squared_errors = torch.empty(count * h * w, dtype=torch.float32, device="cpu")
                valid_pixels = _record_depth_errors(
                    output["cam_points"], views.depth, squared_errors, valid_pixels
                )
                cameras.append(views.poses())
            del images, views, output, w2c
            start = end
    finally:
        release_caches(model)

    trajectory = np.concatenate(poses)
    scores = {}
    if squared_errors is not None:
        scores["ATE"] = pose_metrics(trajectory, np.concatenate(cameras), "se3")["ATE"]
        scores["RMSE"] = squared_errors[:valid_pixels].mean().sqrt().item()
    return trajectory, scores


def _long_trajectory(model, paths, original_size, size):
    """Use UniT Long's sequential alignment without caching dense chunks on disk.

    With loop closure disabled the incoming overlap fixes each transform
    immediately. Keep only the outgoing overlap and the retained camera poses.
    """
    device = next(model.parameters()).device
    ranges = chunk_ranges(len(paths), CHUNK_SIZE, OVERLAP)
    transform = (1.0, np.eye(3), np.zeros(3))
    previous = None
    trajectory = []
    for index, (start, end) in enumerate(ranges):
        images = _load_chunk(paths[start:end], original_size, size)
        output = _predict_chunk(model, images)
        points = output["world_points"].numpy()
        confidence = output["cam_points_conf"].numpy()
        if previous is not None:
            relative = align_overlaps(*previous, points[:OVERLAP], confidence[:OVERLAP])
            transform = compose_sim3(transform, relative)
        previous = points[-OVERLAP:].copy(), confidence[-OVERLAP:].copy()

        # Overlapping frames belong to the later chunk. Scale camera centers
        # but never multiply a camera rotation by the estimated scene scale.
        stop = ranges[index + 1][0] if index + 1 < len(ranges) else end
        # UniT Long inverts each chunk in FP32 and composes Sim(3) in FP64.
        with torch.autocast(device.type, enabled=False):
            cameras = output["extrinsics"].to(device)
            poses = closed_form_inverse_se3(cameras)[:stop - start].cpu().numpy().astype(np.float64)
        scale, rotation, translation = transform
        poses[:, :3, :3] = rotation @ poses[:, :3, :3]
        poses[:, :3, 3] = scale * (poses[:, :3, 3] @ rotation.T) + translation
        trajectory.append(poses)
        del output, points, confidence, images
    return np.concatenate(trajectory)


def odometry_scores(model, frames, mode):
    paths = [str(f.image) for f in frames]
    original, size = _validate_image_sizes(paths, WIDTH)
    if mode == "long":
        poses = _long_trajectory(model, paths, original, size)
    else:
        def load(start, end):
            return _load_chunk(paths[start:end], original, size), None

        poses, _ = _rgb_trajectory(model, len(paths), load, ODOMETRY_QUEUE)

    target = np.stack([f.pose for f in frames])
    yield "", "sim3", {"ATE": pose_metrics(poses, target, "sim3")["ATE"]}


def indoor_scores(model, frames, mode):
    def load(start, end):
        views = prepare_views(frames[start:end])
        return views.images[None], views

    queue = INDOOR_QUEUE if mode == "hybrid" else None
    _, scores = _rgb_trajectory(model, len(frames), load, queue)
    yield "", "metric", scores
