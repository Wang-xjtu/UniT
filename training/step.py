"""Prepare training observations and express predictions in a common frame."""

from collections.abc import Mapping

import torch

from unit.utils.geometry import express_predictions_in_reference_frame


def get_multi_modal_prompt(
    batch: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly retain depth, intrinsics and poses without changing the batch.

    ``ray2depth1s`` is [B, S, H, W, 3]: normalized image rays in the first
    two channels and camera-z depth in the last. A sequence has a 10% chance
    of receiving only RGB. Otherwise each geometric modality is retained
    independently with probability 0.5 per frame. Zeros indicate absence.
    """
    ray_depth = batch["ray2depth1s"].clone()
    extrinsics = batch["extrinsics"].clone()
    batch_size, frames, _, _, _ = ray_depth.shape
    device = ray_depth.device

    rgb_only = (torch.rand(batch_size, device=device) < 0.1)[:, None]
    keep_intrinsics = torch.rand(batch_size, frames, device=device) < 0.5
    keep_depth = torch.rand(batch_size, frames, device=device) < 0.5
    keep_extrinsics = torch.rand(batch_size, frames, device=device) < 0.5
    keep_intrinsics = keep_intrinsics & (~rgb_only)
    keep_depth = keep_depth & (~rgb_only)
    keep_extrinsics = keep_extrinsics & (~rgb_only)

    ray_depth[..., :2] *= keep_intrinsics.view(batch_size, frames, 1, 1, 1)
    ray_depth[..., 2] *= keep_depth.view(batch_size, frames, 1, 1)
    extrinsics *= keep_extrinsics.view(batch_size, frames, 1, 1)
    return ray_depth, extrinsics


def training_forward(
    batch: Mapping[str, torch.Tensor],
    model: torch.nn.Module,
    training: bool = True,
) -> dict[str, torch.Tensor]:
    """Run the native model and prepare differentiable training predictions.

    The data pipeline supplies RGB [B, S, 3, H, W], ray-depth observations
    [B, S, H, W, 3] and world-to-camera poses [B, S, 3, 4]. ``group_num``
    retains its dataset sampling meaning and is forwarded as ``group_size``.
    Validation uses RGB only; the caller controls eval mode and gradients.
    """
    if training:
        ray_depth, extrinsics = get_multi_modal_prompt(batch)
    else:
        ray_depth = torch.zeros_like(batch["ray2depth1s"])
        extrinsics = torch.zeros_like(batch["extrinsics"])

    predictions = model(
        images=batch["images"],
        ray_depth=ray_depth,
        extrinsics=extrinsics,
        group_size=batch["group_num"],
    )

    # The first predicted camera defines the common frame used by the loss.
    # Keep these transforms outside autocast, without detaching their gradients.
    with torch.autocast(device_type=ray_depth.device.type, enabled=False):
        predictions, _ = express_predictions_in_reference_frame(predictions)
    return predictions
