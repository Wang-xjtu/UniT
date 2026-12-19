"""Metrics for the UniT evaluation protocols."""

from collections.abc import Sequence

import numpy as np

from .depth import depth_metrics
from .geometry import pose_metrics, reconstruction_metrics

__all__ = ["aggregate", "depth_metrics", "pose_metrics", "reconstruction_metrics"]


def aggregate(records: Sequence[dict[str, float]]) -> dict[str, float]:
    """Average scores across one dataset, mode and alignment.

    Depth estimation and completion weight each image or clip by its valid
    pixel count. Pose, reconstruction and long-sequence tasks weight each
    sequence equally.
    """
    if not records:
        raise ValueError("No scores to aggregate.")
    fields = records[0].keys()
    if any(row.keys() != fields for row in records):
        raise ValueError("Cannot combine records with different metric fields.")

    weights = None
    if "valid_pixels" in fields:
        weights = [row["valid_pixels"] for row in records]
        if sum(weights) == 0:
            raise ValueError("No valid depth pixels to evaluate.")
    return {
        name: float(np.average([row[name] for row in records], weights=weights))
        for name in fields if name != "valid_pixels"
    }
