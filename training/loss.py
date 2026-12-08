# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE.txt file in the root directory of this source tree.

"""Joint supervision for metric points, relative geometry and camera poses."""

from collections.abc import Mapping

import torch
import torch.nn.functional as F

from training.train_utils.general import check_and_fix_inf_nan
from unit.utils.geometry import closed_form_inverse_se3, to_hmat


class MultitaskLoss(torch.nn.Module):
    """Combine the camera and point objectives of the final UniT model.

    Point maps are [B, S, H, W, 3], confidence and validity masks are
    [B, S, H, W], and world-to-camera transforms are [B, S, 3, 4].
    Normal supervision is restricted to synthetic samples, whose dense
    geometry supports spatial derivatives reliably.
    """

    def __init__(
        self,
        camera: Mapping[str, float] | None = None,
        point: Mapping[str, float] | None = None,
    ):
        super().__init__()
        self.camera = camera
        self.point = point

    def forward(self, predictions: dict, batch: dict) -> dict:
        """Return each unweighted component and the weighted objective."""
        total_loss = 0
        loss_dict = {}
        predictions["global_scales"] = get_global_scale(
            predictions["cam_points"], batch["point_masks"]
        )
        batch["global_scales"] = get_global_scale(
            batch["cam_points"], batch["point_masks"]
        )

        if self.camera is not None:
            camera_losses = compute_camera_loss(predictions, batch)
            camera_loss = camera_losses["loss_abs_pose"] + camera_losses["loss_rel_pose"]
            total_loss = total_loss + camera_loss * self.camera["weight"]
            loss_dict.update(camera_losses)

        if self.point is not None:
            point_losses = compute_point_loss(
                predictions, batch, valid_range=self.point["valid_range"]
            )
            point_loss = (
                point_losses["loss_conf_point"] * self.point["conf_weight"]
                + point_losses["loss_grad_point"]
                + point_losses["loss_rel_point"]
                + point_losses["loss_abs_point"]
                + point_losses["loss_grad_world"]
            )
            total_loss = total_loss + point_loss * self.point["weight"]
            loss_dict.update(point_losses)

        loss_dict["loss_objective"] = total_loss
        return loss_dict


def compute_camera_loss(predictions: dict, batch: dict) -> dict:
    """Supervise all camera pairs after per-sequence scale normalization."""
    loss_relative = affine_invariant_camera_loss(
        predictions["extrinsics"],
        batch["extrinsics"],
        predictions["global_scales"],
        batch["global_scales"],
    )
    return {"loss_abs_pose": 0.0, "loss_rel_pose": loss_relative}


def compute_point_loss(
    predictions: dict, batch: dict, valid_range: float = 0.98
) -> dict:
    """Supervise local metric points and scale-normalized relative geometry."""
    predicted_points = predictions["cam_points"]
    target_points = check_and_fix_inf_nan(batch["cam_points"], "gt_points")
    target_world_points = check_and_fix_inf_nan(batch["wor_points"], "gt_world_points")
    point_masks = batch["point_masks"]
    is_synthetic = batch["is_synthetic"]

    loss_conf, loss_normals, loss_absolute = regression_loss(
        predicted_points,
        target_points,
        point_masks,
        conf=predictions["cam_points_conf"],
        regress_points=True,
        supervise_normals=True,
        valid_range=valid_range,
        is_synthetic=is_synthetic,
    )
    _, _, loss_relative = regression_loss(
        predicted_points / predictions["global_scales"].view(-1, 1, 1, 1, 1),
        target_points / batch["global_scales"].view(-1, 1, 1, 1, 1),
        point_masks,
        regress_points=True,
        valid_range=valid_range,
    )

    # Shared shuffling couples points across views, rather than supervising
    # only adjacent pixels within each image's local coordinate system.
    predicted_world, target_world, shuffled_masks = shuffle_points(
        predictions["world_points"], target_world_points, point_masks
    )
    _, loss_world_normals, _ = regression_loss(
        predicted_world,
        target_world,
        shuffled_masks,
        supervise_normals=True,
        valid_range=valid_range,
        is_synthetic=is_synthetic,
    )
    return {
        "loss_conf_point": loss_conf,
        "loss_grad_point": loss_normals,
        "loss_rel_point": loss_relative,
        "loss_abs_point": loss_absolute,
        "loss_grad_world": loss_world_normals,
    }


def regression_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    conf: torch.Tensor | None = None,
    *,
    regress_points: bool = False,
    supervise_normals: bool = False,
    valid_range: float = 0.98,
    is_synthetic: torch.Tensor | None = None,
) -> tuple:
    """Compute depth-normalized L1, confidence and multiscale normal terms.

    Confidence uses ``error * confidence - 0.2 * log(confidence)``.
    Regression and confidence errors are filtered independently by quantile.
    Samples without valid pixels contribute zero to these terms.
    """
    batch_size, frames, height, width, channels = prediction.shape
    if regress_points:
        depth_weight = target[mask][..., -1:].clamp(min=1e-6, max=1e6)
        difference = torch.abs(target[mask] - prediction[mask]) / depth_weight
        loss_regression = torch.mean(difference, dim=-1)
        loss_regression = check_and_fix_inf_nan(loss_regression, "loss_reg_point")
        if conf is not None:
            valid_conf = conf[mask]
            loss_confidence = (
                1.0 * loss_regression * valid_conf - 0.2 * torch.log(valid_conf)
            )
            loss_confidence = check_and_fix_inf_nan(loss_confidence, "loss_conf_point")
        else:
            loss_confidence = torch.tensor([])
    else:
        loss_regression, loss_confidence = torch.tensor([]), torch.tensor([])

    loss_normals = 0.0
    selected = slice(None)
    selected_count = batch_size
    if supervise_normals and is_synthetic is not None:
        selected_count = int(is_synthetic.sum().item())
        selected = is_synthetic
    if supervise_normals and selected_count > 0:
        loss_normals = normal_loss_multiscale(
            prediction[selected].reshape(selected_count * frames, height, width, channels),
            target[selected].reshape(selected_count * frames, height, width, channels),
            mask[selected].reshape(selected_count * frames, height, width),
        )

    if loss_regression.numel() > 0:
        if valid_range > 0:
            loss_regression = filter_by_quantile(loss_regression, valid_range)
        loss_regression = check_and_fix_inf_nan(loss_regression, "loss_reg_quantile")
        loss_regression = loss_regression.mean()
    else:
        loss_regression = 0.0

    if loss_confidence.numel() > 0:
        if valid_range > 0:
            loss_confidence = filter_by_quantile(loss_confidence, valid_range)
        loss_confidence = check_and_fix_inf_nan(loss_confidence, "loss_conf_quantile")
        loss_confidence = loss_confidence.mean()
    else:
        loss_confidence = 0.0
    return loss_confidence, loss_normals, loss_regression


def normal_loss_multiscale(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
):
    """Average normal consistency at strides 1, 2 and 4."""
    total = 0
    for scale in range(3):
        step = pow(2, scale)
        total += normal_loss(
            prediction[:, ::step, ::step],
            target[:, ::step, ::step],
            mask[:, ::step, ::step],
        )
    return total / 3


def normal_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    cos_eps: float = 1e-8,
):
    """Compare normals from four neighbor pairs, using valid neighborhoods."""
    predicted_normals, predicted_valid = point_map_to_normal(prediction, mask, eps=cos_eps)
    target_normals, target_valid = point_map_to_normal(target, mask, eps=cos_eps)
    all_valid = predicted_valid & target_valid
    if torch.sum(all_valid) < 10:
        return 0

    predicted_normals = predicted_normals[all_valid].clone()
    target_normals = target_normals[all_valid].clone()
    dot = torch.sum(predicted_normals * target_normals, dim=-1)
    dot = torch.clamp(dot, -1 + cos_eps, 1 - cos_eps)
    loss = 1 - dot
    if loss.numel() < 10:
        return 0
    loss = check_and_fix_inf_nan(loss, "normal_loss")
    return loss.mean()


def point_map_to_normal(
    point_map: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return four normals per pixel and their validity [4, B, H, W]."""
    with torch.autocast(device_type=point_map.device.type, enabled=False):
        padded_mask = F.pad(mask, (1, 1, 1, 1), mode="constant", value=0)
        points = F.pad(
            point_map.permute(0, 3, 1, 2), (1, 1, 1, 1), mode="constant", value=0
        ).permute(0, 2, 3, 1)
        center = points[:, 1:-1, 1:-1, :]
        up = points[:, :-2, 1:-1, :] - center
        left = points[:, 1:-1, :-2, :] - center
        down = points[:, 2:, 1:-1, :] - center
        right = points[:, 1:-1, 2:, :] - center
        normals = torch.stack(
            [
                torch.cross(up, left, dim=-1),
                torch.cross(left, down, dim=-1),
                torch.cross(down, right, dim=-1),
                torch.cross(right, up, dim=-1),
            ],
            dim=0,
        )
        center_valid = padded_mask[:, 1:-1, 1:-1]
        up_valid = padded_mask[:, :-2, 1:-1]
        left_valid = padded_mask[:, 1:-1, :-2]
        down_valid = padded_mask[:, 2:, 1:-1]
        right_valid = padded_mask[:, 1:-1, 2:]
        valid = torch.stack(
            [
                up_valid & center_valid & left_valid,
                left_valid & center_valid & down_valid,
                down_valid & center_valid & right_valid,
                right_valid & center_valid & up_valid,
            ],
            dim=0,
        )
        normals = F.normalize(normals, p=2, dim=-1, eps=eps)
    return normals, valid


def filter_by_quantile(
    loss_tensor: torch.Tensor,
    valid_range: float,
    min_elements: int = 1000,
    hard_max: float = 100,
) -> torch.Tensor:
    """Clamp extreme errors, then trim outliers when enough samples remain."""
    if loss_tensor.numel() <= min_elements:
        return loss_tensor
    if loss_tensor.numel() > 100_000_000:
        indices = torch.randperm(loss_tensor.numel(), device=loss_tensor.device)[:1_000_000]
        loss_tensor = loss_tensor.view(-1)[indices]
    loss_tensor = loss_tensor.clamp(max=hard_max)
    # kthvalue avoids torch.quantile's size limit and preserves nearest rounding.
    k = round(float(valid_range) * (loss_tensor.numel() - 1)) + 1
    threshold = torch.kthvalue(loss_tensor.detach(), k, dim=0, keepdim=True)[0].squeeze()
    threshold = min(threshold, hard_max)
    keep = loss_tensor < threshold
    if keep.sum() > min_elements:
        return loss_tensor[keep]
    return loss_tensor


# Adapted from Pi3: https://github.com/yyfz/Pi3/blob/training/pi3/models/loss.py
# See licenses/Pi3.txt for the upstream training-code license.
def affine_invariant_camera_loss(
    predicted_w2c: torch.Tensor,
    target_w2c: torch.Tensor,
    predicted_scales: torch.Tensor,
    target_scales: torch.Tensor,
    weight_trans: float = 10.0,
) -> torch.Tensor:
    """Compare all off-diagonal camera pairs after scale normalization."""
    batch_size, frames, _, _ = predicted_w2c.shape
    device = predicted_w2c.device
    predicted_w2c = torch.cat(
        [
            predicted_w2c[..., :3, :3],
            predicted_w2c[..., :3, 3:] / predicted_scales.view(-1, 1, 1, 1),
        ],
        dim=-1,
    )
    target_w2c = torch.cat(
        [
            target_w2c[..., :3, :3],
            target_w2c[..., :3, 3:] / target_scales.view(-1, 1, 1, 1),
        ],
        dim=-1,
    )
    predicted_w2c, target_w2c = to_hmat(predicted_w2c), to_hmat(target_w2c)
    predicted_c2w = closed_form_inverse_se3(
        predicted_w2c.view(batch_size * frames, 4, 4)
    ).view(batch_size, frames, 4, 4)
    target_c2w = closed_form_inverse_se3(
        target_w2c.view(batch_size * frames, 4, 4)
    ).view(batch_size, frames, 4, 4)
    predicted_relative = predicted_w2c.unsqueeze(2) @ predicted_c2w.unsqueeze(1)
    target_relative = target_w2c.unsqueeze(2) @ target_c2w.unsqueeze(1)
    pairs = ~torch.eye(frames, dtype=torch.bool, device=device)
    predicted_rotation = predicted_relative[..., :3, :3][:, pairs, ...]
    target_rotation = target_relative[..., :3, :3][:, pairs, ...]
    predicted_translation = predicted_relative[..., :3, 3][:, pairs, ...]
    target_translation = target_relative[..., :3, 3][:, pairs, ...]
    loss_translation = (predicted_translation - target_translation).abs().clamp(max=100).mean()
    loss_rotation = rot_ang_loss(
        predicted_rotation.reshape(-1, 3, 3), target_rotation.reshape(-1, 3, 3)
    )
    loss_rotation = check_and_fix_inf_nan(loss_rotation, "loss_rot")
    loss_translation = check_and_fix_inf_nan(loss_translation, "loss_trans")
    return weight_trans * loss_translation + loss_rotation


def rot_ang_loss(
    rotation: torch.Tensor, target_rotation: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Mean geodesic rotation error in radians for [N, 3, 3] matrices."""
    residual = torch.matmul(rotation.transpose(1, 2), target_rotation)
    trace = torch.diagonal(residual, dim1=-2, dim2=-1).sum(-1)
    cosine = (trace - 1) / 2
    return torch.acos(torch.clamp(cosine, -1.0 + eps, 1.0 - eps)).mean()


def get_global_scale(
    points: torch.Tensor, point_masks: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Mean valid point radius per sequence, used to normalize relative losses."""
    valid_count = point_masks.sum(dim=[1, 2, 3]).clamp(min=1.0)
    distance = points.norm(dim=-1)
    distance_sum = (distance * point_masks).sum(dim=[1, 2, 3])
    return (distance_sum / valid_count).clamp(min=eps)


def shuffle_points(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply one shared random pixel permutation per sequence to all three inputs."""
    batch_size, frames, height, width, _ = prediction.shape
    point_count = frames * height * width
    prediction_flat = prediction.reshape(batch_size, point_count, 3)
    target_flat = target.reshape(batch_size, point_count, 3)
    mask_flat = mask.reshape(batch_size, point_count)
    permutation = torch.stack(
        [torch.randperm(point_count, device=prediction.device) for _ in range(batch_size)],
        dim=0,
    )
    point_permutation = permutation.unsqueeze(-1).expand(-1, -1, 3)
    return (
        prediction_flat.gather(1, point_permutation).reshape(batch_size, frames, height, width, 3),
        target_flat.gather(1, point_permutation).reshape(batch_size, frames, height, width, 3),
        mask_flat.gather(1, permutation).reshape(batch_size, frames, height, width),
    )
