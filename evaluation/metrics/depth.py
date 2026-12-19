"""Depth scores following the Pi3 and CUT3R evaluation protocols."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor


def valid_depth_pairs(
    pred: np.ndarray | Tensor,
    gt: np.ndarray | Tensor,
    dataset: str,
) -> tuple[Tensor, Tensor]:
    """Select prediction and reference pixels in frame order on the reference grid."""
    import torch

    pred = torch.as_tensor(pred)
    gt = torch.as_tensor(gt, device=pred.device)
    if pred.shape != gt.shape or gt.ndim not in (2, 3):
        raise ValueError(f"Expected matching depth maps, got {pred.shape} and {gt.shape}.")

    # Dataset readers already mask invalid sensor readings. The comparison at
    # the far limit is strict for Sintel and Bonn and inclusive for KITTI.
    valid = torch.isfinite(gt) & (gt > 0)
    if dataset in {"sintel", "bonn"}:
        valid &= gt < 70
    elif dataset == "kitti":
        valid &= gt <= 80
    elif dataset == "nrgbd":
        valid &= gt < 80
    elif dataset not in {"nyu-v2", "eth3d"}:
        raise ValueError(f"Unsupported depth dataset: {dataset}")

    pred, gt = pred[valid], gt[valid]
    if not torch.isfinite(pred).all():
        raise ValueError("Non-finite depth prediction at a valid reference pixel.")
    return pred, gt


def depth_metrics(
    pred: np.ndarray | Tensor,
    gt: np.ndarray | Tensor,
    dataset: str,
    alignment: str,
) -> dict[str, float]:
    """Score one image (H, W) or video (N, H, W) in meters.

    Video alignment uses one median ratio over all valid pixels in the clip.
    """
    import torch

    if alignment not in {"metric", "median"}:
        raise ValueError("Depth alignment must be 'metric' or 'median'.")
    pred, gt = valid_depth_pairs(pred, gt, dataset)
    if gt.numel() == 0:
        # A depthless image contributes zero weight to the dataset average.
        return {"AbsRel": 0.0, "RMSE": 0.0, "delta1": 0.0, "valid_pixels": 0}
    if alignment == "median":
        # torch.median takes the lower middle value for an even sample count.
        median = pred.median()
        if median <= 0:
            raise ValueError("Median depth alignment requires a positive predicted median.")
        pred = pred * (gt.median() / median)
    if dataset == "sintel":
        pred = pred.clamp(max=70)

    error = pred - gt
    # Bicubic interpolation can produce negative values. Clamp only for the
    # ratio test so that absolute and squared errors retain the full residual.
    positive = pred.clamp(min=1e-5)
    ratio = torch.maximum(positive / gt, gt / positive)
    return {
        "AbsRel": (error.abs() / gt).mean().item(),
        "RMSE": error.square().mean().sqrt().item(),
        "delta1": (ratio < 1.25).float().mean().item(),
        "valid_pixels": gt.numel(),
    }
