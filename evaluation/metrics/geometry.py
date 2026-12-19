"""Trajectory and point-map scores following the Pi3 and CUT3R protocols."""

import numpy as np


def _align(source: np.ndarray, target: np.ndarray, alignment: str) -> tuple[np.ndarray, float]:
    """Fit a single Umeyama transform to corresponding 3D points."""
    if alignment not in {"sim3", "se3"}:
        raise ValueError("Geometry alignment must be 'sim3' or 'se3'.")
    if len(source) < 3 or not (np.isfinite(source).all() and np.isfinite(target).all()):
        raise ValueError("Alignment requires at least three finite point pairs.")

    src_mean, dst_mean = source.mean(axis=0), target.mean(axis=0)
    centered = source - src_mean
    covariance = (target - dst_mean).T @ centered / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    signs = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        signs[-1] = -1
    rotation = (u * signs) @ vt
    scale = 1.0
    if alignment == "sim3":
        variance = np.square(centered).sum(axis=1).mean()
        if variance <= 0 or np.all(target == target[0]):
            raise ValueError("Sim(3) scale is undefined for points with zero spread.")
        scale = float(singular @ signs / variance)

    translation = dst_mean - scale * rotation @ src_mean
    return scale * np.einsum("nj,ij->ni", source, rotation) + translation, scale


def _relative_motion(poses: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Project rounded rotation matrices back to SO(3) before measuring angles.
    u, _, vt = np.linalg.svd(poses[:, :3, :3])
    u[:, :, -1] *= np.sign(np.linalg.det(u @ vt))[:, None]
    rotations = u @ vt
    inverse = rotations[:-1].transpose(0, 2, 1)
    translation = np.diff(poses[:, :3, 3], axis=0)
    return inverse @ rotations[1:], np.einsum("nij,nj->ni", inverse, translation)


def pose_metrics(pred: np.ndarray, gt: np.ndarray, alignment: str) -> dict[str, float]:
    """Compute aligned ATE and adjacent-frame RPE for matched camera-to-world poses.

    Inputs have shape (N, 4, 4) or (N, 3, 4). All three scores are RMSEs.
    ATE and translation RPE are in meters, rotation RPE is in degrees.
    """
    pred, gt = np.asarray(pred, dtype=np.float64), np.asarray(gt, dtype=np.float64)
    for poses in (pred, gt):
        if poses.ndim != 3 or poses.shape[1:] not in {(4, 4), (3, 4)}:
            raise ValueError(f"Expected camera-to-world matrices, got {poses.shape}.")
        if not np.isfinite(poses).all():
            raise ValueError("Camera poses contain non-finite values.")
    if len(pred) != len(gt):
        raise ValueError(f"Pose count mismatch: {len(pred)} predictions for {len(gt)} frames.")

    centers = gt[:, :3, 3]
    aligned, scale = _align(pred[:, :3, 3], centers, alignment)
    ate = np.linalg.norm(aligned - centers, axis=1)

    # A common change of world frame cancels in relative poses. Only the
    # fitted scale changes the distance between consecutive camera centers.
    pred_rot, pred_trans = _relative_motion(pred)
    gt_rot, gt_trans = _relative_motion(gt)
    trans = np.linalg.norm(scale * pred_trans - gt_trans, axis=1)
    error_rot = gt_rot.transpose(0, 2, 1) @ pred_rot
    cosine = (np.trace(error_rot, axis1=1, axis2=2) - 1) / 2
    angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    return {
        "ATE": float(np.sqrt(np.mean(ate**2))),
        "RPE_trans": float(np.sqrt(np.mean(trans**2))),
        "RPE_rot": float(np.sqrt(np.mean(angles**2))),
    }


def _nearest_scores(source, target) -> tuple[float, float]:
    """Point-to-point distances and unsigned normal agreement, in one direction."""
    from scipy.spatial import cKDTree

    distance, index = cKDTree(target.points).query(source.points)
    normals = np.asarray(source.normals)
    matched = np.asarray(target.normals)[index]
    agreement = np.abs((normals * matched).sum(axis=1))
    return distance.mean(), agreement.mean()


def reconstruction_metrics(
    pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, alignment: str
) -> dict[str, float]:
    """Score corresponding (N, H, W, 3) point maps under a reference validity mask.

    Fit the initial transform from paired pixels, then refine with rigid ICP.
    Accuracy measures prediction-to-reference distance, completion the reverse.
    Normal consistency averages the two directed normal agreements.
    """
    import open3d as o3d

    pred, gt, mask = np.asarray(pred), np.asarray(gt), np.asarray(mask, dtype=bool)
    if pred.shape != gt.shape or gt.shape != (*mask.shape, 3):
        raise ValueError(f"Incompatible point maps {pred.shape}, {gt.shape} and mask {mask.shape}.")

    target = gt[mask]
    aligned, _ = _align(pred[mask], target, alignment)
    reference = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target))
    estimate = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(aligned))
    registration = o3d.pipelines.registration
    result = registration.registration_icp(
        estimate, reference, 0.1, np.eye(4), registration.TransformationEstimationPointToPoint()
    )
    estimate.transform(result.transformation)
    reference.estimate_normals()
    estimate.estimate_normals()

    acc, forward = _nearest_scores(estimate, reference)
    comp, reverse = _nearest_scores(reference, estimate)
    return {
        "Acc": float(acc),
        "Comp": float(comp),
        "NC": float((forward + reverse) / 2),
    }
