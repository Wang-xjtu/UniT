"""RGB sequence reconstruction with overlapping UniT chunks and Sim(3) alignment."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Iterator, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from unit.inference._cache import release_caches
from unit.inference._long_alignment import align_overlaps, chunk_ranges, compose_sim3
from unit.inference._long_retrieval import detect_loops
from unit.inference.engine import run_inference
from unit.inference.scheduling import make_schedule
from unit.utils.geometry import closed_form_inverse_se3
from unit.utils.runtime import inference_precision, list_image_paths

__all__ = ["iter_long_predictions", "detect_loops"]


_CACHED_FIELDS = ("cam_points", "world_points", "cam_points_conf", "extrinsics")


def _image_paths(images: str | Path | Sequence[str | Path]) -> list[str]:
    if isinstance(images, (str, Path)):
        return list_image_paths(images)
    if not isinstance(images, Sequence) or not images:
        raise ValueError("images must be an image directory or a non-empty list of image paths")
    if not all(isinstance(path, (str, Path)) for path in images):
        raise ValueError("Long inference accepts RGB image paths")
    paths = [Path(path).expanduser().resolve() for path in images]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
    return [str(path) for path in paths]


def _validate_image_sizes(
    paths: Sequence[str], target_size: int,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Check image headers and return original and processed (width, height)."""
    if (
        isinstance(target_size, bool)
        or not isinstance(target_size, int)
        or target_size < 14
        or target_size % 14
    ):
        raise ValueError("target_size must be a positive integer multiple of 14")
    if not paths:
        raise ValueError("Long inference requires at least one image")

    original_size = None
    # Header reads avoid decoding the sequence before retrieval or model loading.
    for path in paths:
        try:
            with Image.open(path) as image:
                size = image.size
        except OSError as error:
            raise ValueError(f"Cannot read image header for {path}: {error}") from error
        if original_size is None:
            original_size = size
        elif size != original_size:
            raise ValueError(
                f"Long inference requires equal image sizes; {path} has size "
                f"{size}, expected {original_size}"
            )

    assert original_size is not None
    original_width, original_height = original_size
    height = round(original_height * (target_size / original_width) / 14) * 14
    if height < 14:
        raise ValueError(
            f"Image aspect ratio is too extreme for target_size={target_size}: "
            f"{paths[0]} has size {original_size}"
        )
    return original_size, (target_size, height)


def _load_chunk(
    paths: list[str], original_size: tuple[int, int], processed_size: tuple[int, int],
) -> torch.Tensor:
    """Use the Lanczos/resize14 preprocessing from the Long experiments."""
    tensors = []
    width, height = processed_size
    for path in paths:
        with Image.open(path) as image:
            # Keep this guard in case a file changes after the header preflight.
            if image.size != original_size:
                raise ValueError(
                    f"Long inference requires equal image sizes; {path} has size "
                    f"{image.size}, expected {original_size}"
                )
            rgb = image.convert("RGB")
        try:
            resized = rgb.resize((width, height), Image.Resampling.LANCZOS)
            try:
                pixels = np.array(resized, copy=True)
                tensors.append(torch.from_numpy(pixels).permute(2, 0, 1).float().div(255))
            finally:
                resized.close()
        finally:
            rgb.close()
    images = torch.stack(tensors)
    # Retain the final interpolation step used by the experiment loader.
    images = F.interpolate(
        images, (height, width), mode="bilinear", align_corners=False, antialias=True,
    )
    return images.unsqueeze(0)


def _predict_chunk(model: torch.nn.Module, images: torch.Tensor) -> dict[str, torch.Tensor]:
    """Complete an offline chunk before returning control to the iterator."""
    modes = [(module, module.training) for module in model.modules()]
    parameter = next(model.parameters(), None)
    device = parameter.device if parameter is not None else torch.device("cpu")
    precision = inference_precision(device)
    release_caches(model)
    try:
        model.eval()
        with torch.inference_mode(), torch.autocast(
            device_type=device.type, dtype=precision, enabled=device.type == "cuda",
        ):
            output = run_inference({"images": images}, model, make_schedule(images.shape[1]))
        predictions = {name: value[0].detach().float().cpu() for name, value in output.items()}
    finally:
        release_caches(model)
        for module, training in modes:
            module.training = training
    for name in ("cam_points", "cam_points_conf", "extrinsics", "world_points"):
        if name not in predictions or predictions[name].shape[0] != images.shape[1]:
            raise ValueError(f"Invalid Long prediction shape for {name}")
        if not torch.isfinite(predictions[name]).all():
            raise ValueError(f"Long prediction contains non-finite values in {name}")
    return predictions


def _transform_predictions(
    predictions: dict[str, torch.Tensor],
    retained_frames: int,
    transform: tuple[float, np.ndarray, np.ndarray],
) -> dict[str, torch.Tensor]:
    """Transform points and camera centers while keeping camera rotations rigid."""
    scale, rotation, translation = transform
    rotation_tensor = torch.as_tensor(rotation, dtype=torch.float32)
    translation_tensor = torch.as_tensor(translation, dtype=torch.float32)
    local_points = predictions["cam_points"][:retained_frames]
    world_points = predictions["world_points"][:retained_frames]
    camera_to_world = closed_form_inverse_se3(predictions["extrinsics"][:retained_frames])

    # Similarity scale belongs in camera centers and local point coordinates,
    # while the rotation part of a camera pose must stay orthonormal.
    camera_to_world[:, :3, :3] = rotation_tensor @ camera_to_world[:, :3, :3]
    camera_to_world[:, :3, 3] = (
        scale * (camera_to_world[:, :3, 3] @ rotation_tensor.T) + translation_tensor
    )
    return {
        "cam_points": local_points * scale,
        "world_points": scale * (world_points @ rotation_tensor.T) + translation_tensor,
        "cam_points_conf": predictions["cam_points_conf"][:retained_frames].clone(),
        "extrinsics": closed_form_inverse_se3(camera_to_world)[:, :3].clone(),
    }


def _cache_chunk(directory: Path, index: int, predictions: dict[str, torch.Tensor]) -> None:
    """Keep chunk-local predictions on disk until final transforms are known."""
    for name in _CACHED_FIELDS:
        np.save(directory / f"{index:04d}_{name}.npy", predictions[name].numpy(), allow_pickle=False)


def _read_chunk(directory: Path, index: int) -> dict[str, torch.Tensor]:
    return {
        name: torch.from_numpy(np.load(directory / f"{index:04d}_{name}.npy", allow_pickle=False))
        for name in _CACHED_FIELDS
    }


def _loop_windows(
    ranges: tuple[tuple[int, int], ...],
    candidates: Sequence[tuple[int, int, float]],
) -> list[tuple[int, tuple[int, int], int, tuple[int, int]]]:
    """Assign each loop endpoint to its latest chunk and a centered frame window.

    A 20-frame neighborhood around each endpoint supplies correspondences for
    a joint geometric reconstruction, following VGGT-Long. A short chunk uses
    all available frames. Only one constraint is kept per chunk pair.
    """
    starts = [start for start, _ in ranges]
    seen = set()
    windows = []
    for candidate in candidates:
        if len(candidate) != 3:
            raise ValueError("Each loop candidate must contain two frame indices and a score")
        first, second, score = candidate
        if (
            any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in (first, second))
            or not 0 <= first < ranges[-1][1]
            or not 0 <= second < ranges[-1][1]
            or not np.isfinite(score)
        ):
            raise ValueError("Loop candidates require valid frame indices and a finite similarity score")
        # Match output ownership: overlapping frames belong to the later chunk.
        chunk_a = bisect_right(starts, first) - 1
        chunk_b = bisect_right(starts, second) - 1
        pair = tuple(sorted((chunk_a, chunk_b)))
        if chunk_a == chunk_b or pair in seen:
            continue
        seen.add(pair)
        selected = []
        for chunk_index, frame in ((chunk_a, first), (chunk_b, second)):
            start, end = ranges[chunk_index]
            count = min(20, end - start)
            window_start = max(start, min(frame - 10, end - count))
            selected.append((window_start, window_start + count))
        windows.append((chunk_a, selected[0], chunk_b, selected[1]))
    return windows


def _estimate_loop_constraints(
    model: torch.nn.Module,
    paths: list[str],
    ranges: tuple[tuple[int, int], ...],
    windows: list[tuple[int, tuple[int, int], int, tuple[int, int]]],
    directory: Path,
    original_size: tuple[int, int],
    processed_size: tuple[int, int],
) -> list[tuple[int, int, tuple[float, np.ndarray, np.ndarray]]]:
    """Jointly reconstruct two loop windows to link their chunk coordinates."""
    constraints = []
    for chunk_a, range_a, chunk_b, range_b in windows:
        start_a, end_a = range_a
        start_b, end_b = range_b
        joined_paths = paths[start_a:end_a] + paths[start_b:end_b]
        images = _load_chunk(joined_paths, original_size, processed_size)
        joint = _predict_chunk(model, images)
        joint_points = joint["world_points"].numpy()
        joint_confidence = joint["cam_points_conf"].numpy()
        split = end_a - start_a
        transforms = []
        try:
            for chunk_index, window, selection in (
                (chunk_a, range_a, slice(0, split)),
                (chunk_b, range_b, slice(split, len(joined_paths))),
            ):
                start, end = window
                relative = slice(start - ranges[chunk_index][0], end - ranges[chunk_index][0])
                points = np.load(directory / f"{chunk_index:04d}_world_points.npy", mmap_mode="r", allow_pickle=False)
                confidence = np.load(directory / f"{chunk_index:04d}_cam_points_conf.npy", mmap_mode="r", allow_pickle=False)
                transforms.append(align_overlaps(
                    points[relative], confidence[relative],
                    joint_points[selection], joint_confidence[selection],
                ))
                del points, confidence
        except ValueError as error:
            raise ValueError(f"Cannot estimate loop between chunks {chunk_a} and {chunk_b}: {error}") from error

        # These are T_joint_to_A and T_joint_to_B. The graph needs
        # T_A_to_B = T_joint_to_B composed with inverse(T_joint_to_A).
        scale_a, rotation_a, translation_a = transforms[0]
        scale_b, rotation_b, translation_b = transforms[1]
        scale = scale_b / scale_a
        rotation = rotation_b @ rotation_a.T
        translation = translation_b - scale * (rotation @ translation_a)
        constraints.append((chunk_a, chunk_b, (scale, rotation, translation)))
        del images, joint, joint_points, joint_confidence
    return constraints


def iter_long_predictions(
    model: torch.nn.Module,
    images: str | Path | Sequence[str | Path],
    *,
    chunk_size: int = 60,
    overlap: int = 30,
    target_size: int = 518,
    loop_closures: Sequence[tuple[int, int, float]] | None = None,
    cache_dir: str | Path | None = None,
    show_progress: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield aligned RGB reconstruction chunks in the first chunk's coordinates.

    Reconstruct independent chunks, estimate adjacent and optional loop
    constraints, and optimize their transforms before yielding final results.
    Overlap frames are emitted by the later chunk, so every input frame appears
    once. Each result includes a half-open ``frame_start``/``frame_end`` range.

    ``target_size`` is the resized image width, a multiple of 14. Height follows
    the aspect ratio and is rounded to a multiple of 14. Images must have the
    same original size. This entry uses the Lanczos preprocessing from the Long
    experiments. ``loop_closures`` contains frame-index pairs and their retrieval
    scores, relative to this selected image sequence. Omit it for adjacent-only
    alignment. Retrieval is handled separately by the command-line entry point.

    Numeric chunk arrays are stored in a temporary directory inside ``cache_dir``
    (or the system temporary directory). Closing or exhausting the iterator
    removes them. The first result is available after reconstruction and graph
    optimization. Consume results one at a time to bound working memory.
    Model training flags are restored after each network call.
    """
    paths = _image_paths(images)
    ranges = chunk_ranges(len(paths), chunk_size, overlap)
    candidates = [] if loop_closures is None else list(loop_closures)
    windows = _loop_windows(ranges, candidates)
    if cache_dir is not None:
        cache_dir = Path(cache_dir).expanduser().resolve()
        if not cache_dir.is_dir():
            raise FileNotFoundError(f"Cache parent directory does not exist: {cache_dir}")
    original_size, processed_size = _validate_image_sizes(paths, target_size)
    if windows:
        from unit.inference._long_graph import _check_graph_dependencies

        _check_graph_dependencies()

    with TemporaryDirectory(prefix="unit-long-", dir=cache_dir) as temporary:
        directory = Path(temporary)
        sequential = []
        previous_points = previous_confidence = None
        for chunk_index, (start, end) in enumerate(ranges):
            if show_progress:
                print(f"Reconstructing chunk {chunk_index + 1}/{len(ranges)} (frames {start + 1}–{end})", flush=True)
            batch_images = _load_chunk(paths[start:end], original_size, processed_size)
            predictions = _predict_chunk(model, batch_images)
            points = predictions["world_points"].numpy()
            confidence = predictions["cam_points_conf"].numpy()
            if previous_points is not None:
                try:
                    sequential.append(align_overlaps(
                        previous_points, previous_confidence, points[:overlap], confidence[:overlap],
                    ))
                except ValueError as error:
                    raise ValueError(f"Cannot align Long chunk {chunk_index} (frames {start}:{end}): {error}") from error
            _cache_chunk(directory, chunk_index, predictions)
            previous_points = points[-overlap:].copy()
            previous_confidence = confidence[-overlap:].copy()
            del predictions, batch_images, points, confidence
        del previous_points, previous_confidence

        if show_progress and windows:
            print(f"Checking {len(windows)} geometric loop constraints", flush=True)
        constraints = _estimate_loop_constraints(
            model, paths, ranges, windows, directory, original_size, processed_size,
        )
        if constraints:
            from unit.inference._long_graph import optimize_sim3

            if show_progress:
                print("Optimizing the chunk pose graph", flush=True)
            sequential = optimize_sim3(sequential, constraints)

        cumulative = (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
        for chunk_index, (start, end) in enumerate(ranges):
            if chunk_index:
                cumulative = compose_sim3(cumulative, sequential[chunk_index - 1])
            predictions = _read_chunk(directory, chunk_index)
            # Trim this chunk's overlap; those frames are emitted by its successor.
            retained = end - start if chunk_index == len(ranges) - 1 else end - start - overlap
            result = _transform_predictions(predictions, retained, cumulative)
            result["images"] = _load_chunk(paths[start:start + retained], original_size, processed_size)[0]
            scale, rotation, translation = cumulative
            result["metadata"] = {
                "image_paths": paths[start:start + retained],
                "frame_names": [Path(path).name for path in paths[start:start + retained]],
                "chunk_index": chunk_index,
                "frame_start": start,
                "frame_end": start + retained,
                "loop_candidate_count": len(candidates),
                "loop_constraint_count": len(constraints),
                "local_to_world": {
                    "scale": scale,
                    "rotation": rotation.tolist(),
                    "translation": translation.tolist(),
                },
            }
            del predictions
            yield result
            del result
