"""Single-image depth, video depth, camera pose and reconstruction."""

import cv2
import torch

from evaluation.configs import OBSERVATIONS
from evaluation.metrics import depth_metrics, pose_metrics, reconstruction_metrics
from evaluation.tasks.inputs import prepare_views, single_image
from unit.inference.engine import _align_group_predictions, _encode_group_observations, run_inference
from unit.inference.scheduling import make_schedule
from unit.utils.geometry import closed_form_inverse_se3, express_predictions_in_reference_frame, to_hmat
from unit.utils.runtime import inference_precision


@torch.inference_mode()
def predict(model, inputs, mode):
    """Inputs are already on the benchmark pixel grid. Do not resize them again."""
    device = next(model.parameters()).device
    schedule = make_schedule(inputs["images"].shape[1], 1 if mode == "online" else None)
    precision = inference_precision(device)
    if "extrinsic" not in inputs and "intrinsic" not in inputs:
        with torch.autocast(device.type, dtype=precision, enabled=device.type == "cuda"):
            return run_inference(inputs, model, schedule, postprocess="depth" in inputs)

    # Transform the input cameras before autocast. BF16 rounding would change
    # both the pose tokens and the target for observation alignment.
    group = {k: v.to(device) for k, v in inputs.items()}
    reference = None
    if "extrinsic" in group:
        reference = closed_form_inverse_se3(to_hmat(group["extrinsic"])[:, 0])
    ray_depth, poses = _encode_group_observations(group, reference)
    with torch.autocast(device.type, dtype=precision, enabled=device.type == "cuda"):
        output = model(
            images=group["images"], ray_depth=ray_depth, extrinsics=poses, group_size=schedule.frames
        )
    output = _align_group_predictions(output, group)
    output, _ = express_predictions_in_reference_frame(output)
    return {name: value.cpu() for name, value in output.items()}


def image_scores(model, frames, dataset, sequence, pattern):
    """Each call to the model sees one image and no history."""
    alignments = ("metric",) if pattern else ("median", "metric")
    for frame in frames:
        inputs, reference = single_image(frame, dataset, sequence, pattern)
        result = predict(model, inputs, "offline")
        depth = result["cam_points"][0, 0, ..., 2].numpy()
        depth = cv2.resize(depth, reference.shape[::-1], interpolation=cv2.INTER_CUBIC)
        for alignment in alignments:
            yield frame.name, alignment, depth_metrics(depth, reference, dataset, alignment)


def sequence_scores(model, frames, dataset, task, mode, observations):
    """Score both alignments from the same prediction when the task requires it."""
    views = prepare_views(frames)
    fields = OBSERVATIONS[observations] if task == "multi_modal" else ()
    result = predict(model, views.inputs(fields), mode)

    if task == "videodepth":
        depth = result["cam_points"][0, ..., 2]
        for alignment in ("median", "metric"):
            yield "", alignment, depth_metrics(depth, views.depth, dataset, alignment)
    elif task == "relpose":
        # The pose benchmark inverts normalized cameras under model autocast.
        # Move only the small pose tensor back, never the dense predictions.
        device = next(model.parameters()).device
        cameras = result["extrinsics"][0].to(device)
        with torch.autocast(device.type, dtype=inference_precision(device), enabled=device.type == "cuda"):
            poses = closed_form_inverse_se3(cameras).cpu().numpy()
        target = views.poses()
        for alignment in ("sim3", "se3"):
            yield "", alignment, pose_metrics(poses, target, alignment)
    else:
        points = result["world_points"][0].numpy()
        target = views.points()
        valid = views.depth > 1e-4
        alignments = ("se3",) if fields else ("sim3", "se3")
        for alignment in alignments:
            yield "", alignment, reconstruction_metrics(points, target, valid, alignment)
