"""Weighted overlap alignment used by the VGGT-Long-style pipeline.

Adapted from VGGT-Long by Kai Deng and contributors.
Source: https://github.com/DengKaiCQ/VGGT-Long
The upstream license is provided in licenses/VGGT-Long.txt.
"""

from __future__ import annotations

import numpy as np


Sim3 = tuple[float, np.ndarray, np.ndarray]


def chunk_ranges(
    frame_count: int, chunk_size: int, overlap: int,
) -> tuple[tuple[int, int], ...]:
    """Return half-open frame ranges with exactly ``overlap`` shared frames."""
    for name, value in (("frame_count", frame_count), ("chunk_size", chunk_size), ("overlap", overlap)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    if frame_count <= chunk_size:
        return ((0, frame_count),)
    step = chunk_size - overlap
    count = (frame_count - overlap + step - 1) // step
    return tuple(
        (index * step, min(index * step + chunk_size, frame_count))
        for index in range(count)
    )


def _weighted_transform(
    source: np.ndarray, target: np.ndarray, weights: np.ndarray,
) -> Sim3:
    """Fit ``target = scale * (source @ rotation.T) + translation``."""
    if np.count_nonzero(weights > 0) < 3:
        raise ValueError("Overlap alignment needs at least three weighted point pairs")
    total_weight = float(np.sum(weights))
    if not np.isfinite(total_weight) or total_weight < 1e-6:
        raise ValueError("Total overlap confidence is too small for alignment")
    normalized = weights / total_weight
    source_mean = np.sum(normalized[:, None] * source, axis=0)
    target_mean = np.sum(normalized[:, None] * target, axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_scale = np.sqrt(np.sum(normalized * np.sum(source_centered**2, axis=1)))
    target_scale = np.sqrt(np.sum(normalized * np.sum(target_centered**2, axis=1)))
    if min(source_scale, target_scale) <= np.finfo(np.float64).eps:
        raise ValueError("Overlap points have no spatial extent for Sim(3) alignment")
    scale = float(target_scale / source_scale)
    weighted_source = (scale * source_centered) * np.sqrt(normalized)[:, None]
    weighted_target = target_centered * np.sqrt(normalized)[:, None]
    covariance = weighted_source.T @ weighted_target
    if not np.isfinite(covariance).all() or np.linalg.matrix_rank(covariance) < 2:
        raise ValueError("Overlap point pairs are degenerate for Sim(3) alignment")
    left, _, right_t = np.linalg.svd(covariance)
    rotation = right_t.T @ left.T
    if np.linalg.det(rotation) < 0:
        right_t[2, :] *= -1
        rotation = right_t.T @ left.T
    translation = target_mean - scale * rotation @ source_mean
    if not np.isfinite(scale) or scale <= 0 or not np.isfinite(translation).all():
        raise ValueError("Overlap alignment produced a non-finite similarity transform")
    return scale, rotation, translation


def _robust_alignment(
    source: np.ndarray, target: np.ndarray, weights: np.ndarray,
) -> Sim3:
    """Refine the confidence-weighted fit with VGGT-Long's Huber IRLS settings."""
    delta = 0.1
    tolerance = 1e-9
    scale, rotation, translation = _weighted_transform(source, target, weights)
    previous_error = float("inf")
    for _ in range(5):
        transformed = scale * (source @ rotation.T) + translation
        residuals = np.linalg.norm(target - transformed, axis=1)
        huber_weights = np.ones_like(residuals)
        large = residuals > delta
        huber_weights[large] = delta / residuals[large]
        combined = weights * huber_weights
        combined /= np.sum(combined) + 1e-12
        new_scale, new_rotation, new_translation = _weighted_transform(source, target, combined)
        parameter_change = abs(new_scale - scale) + np.linalg.norm(new_translation - translation)
        cosine = (np.trace(new_rotation @ rotation.T) - 1.0) / 2.0
        rotation_change = np.arccos(np.clip(cosine, -1.0, 1.0))
        absolute = np.abs(residuals)
        huber_loss = np.where(
            absolute <= delta,
            0.5 * residuals**2,
            delta * (absolute - 0.5 * delta),
        )
        current_error = float(np.sum(huber_loss * weights))
        if (parameter_change < tolerance and rotation_change < np.radians(0.1)) or abs(
            previous_error - current_error
        ) < tolerance * previous_error:
            break
        scale, rotation, translation = new_scale, new_rotation, new_translation
        previous_error = current_error
    return scale, rotation, translation


def align_overlaps(
    target_points: np.ndarray,
    target_confidence: np.ndarray,
    source_points: np.ndarray,
    source_confidence: np.ndarray,
) -> Sim3:
    """Align the current chunk's prefix to the preceding chunk's suffix.

    Point maps have shape ``[frames, height, width, 3]`` and confidence maps
    ``[frames, height, width]``. Matching frame/pixel indices are corresponding
    observations. Returned scale, rotation, and translation map source into
    target coordinates. Planar overlap is valid; collinear overlap is rejected.
    """
    target_points = np.asarray(target_points)
    source_points = np.asarray(source_points)
    target_confidence = np.asarray(target_confidence)
    source_confidence = np.asarray(source_confidence)
    if (
        target_points.ndim != 4
        or target_points.shape[-1] != 3
        or source_points.shape != target_points.shape
        or target_confidence.shape != target_points.shape[:-1]
        or source_confidence.shape != target_confidence.shape
        or target_confidence.size == 0
    ):
        raise ValueError("Overlap points and confidence must have matching frame and pixel dimensions")
    for array in (target_points, source_points, target_confidence, source_confidence):
        if not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all():
            raise ValueError("Overlap points and confidence must be finite floating-point arrays")
    if np.any(target_confidence < 0) or np.any(source_confidence < 0):
        raise ValueError("Overlap confidence must be non-negative")

    threshold = min(float(np.median(target_confidence)), float(np.median(source_confidence))) * 0.1
    paired_target = []
    paired_source = []
    paired_weights = []
    for index in range(len(target_points)):
        valid = (target_confidence[index] > threshold) & (source_confidence[index] > threshold)
        if not np.any(valid):
            continue
        paired_target.append(target_points[index][valid])
        paired_source.append(source_points[index][valid])
        paired_weights.append(np.sqrt(target_confidence[index][valid] * source_confidence[index][valid]))
    if not paired_target:
        raise ValueError("No corresponding overlap points survived confidence filtering")
    return _robust_alignment(
        np.concatenate(paired_source, axis=0),
        np.concatenate(paired_target, axis=0),
        np.concatenate(paired_weights, axis=0),
    )


def compose_sim3(previous: Sim3, adjacent: Sim3) -> Sim3:
    """Compose current-to-previous and previous-to-global similarity transforms."""
    previous_scale, previous_rotation, previous_translation = previous
    scale, rotation, translation = adjacent
    return (
        previous_scale * scale,
        previous_rotation @ rotation,
        previous_scale * (previous_rotation @ translation) + previous_translation,
    )
