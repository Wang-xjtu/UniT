"""CPU Sim(3) pose-graph optimization for overlapping reconstruction chunks.

Adapted from VGGT-Long by Kai Deng and contributors, including its Python
Levenberg–Marquardt solver. Source: https://github.com/DengKaiCQ/VGGT-Long
The upstream license is included in licenses/VGGT-Long.txt.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING
import warnings

import numpy as np

from unit.inference._long_alignment import Sim3

if TYPE_CHECKING:
    from torch import Tensor


def _check_graph_dependencies() -> None:
    """Check loop-optimization dependencies before reconstructing any chunks."""
    try:
        import pypose  # noqa: F401
        from scipy.spatial.transform import Rotation  # noqa: F401
        from scipy.sparse import coo_matrix  # noqa: F401
        from scipy.sparse.linalg import MatrixRankWarning, spsolve  # noqa: F401
    except ImportError as error:
        raise ImportError("Long graph optimization requires: pip install -e '.[long]'") from error


def _validated_transform(transform: Sim3) -> Sim3:
    scale, rotation, translation = transform
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    if (
        not np.isfinite(scale)
        or scale <= 0
        or rotation.shape != (3, 3)
        or translation.shape != (3,)
        or not np.isfinite(rotation).all()
        or not np.isfinite(translation).all()
    ):
        raise ValueError("Sim(3) transforms require positive scale and finite rotation/translation")
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-3,
    ):
        raise ValueError("Sim(3) rotation must be a proper orthonormal matrix")
    return float(scale), rotation.copy(), translation.copy()


def _solve_update(
    jacobian_i: Tensor,
    jacobian_j: Tensor,
    indices_i: Tensor,
    indices_j: Tensor,
    residual: Tensor,
    damping: float,
) -> Tensor:
    """Solve edge residuals [E, 7] using endpoint Jacobians [E, 7, 7].

    Each node has seven local coordinates: translation, rotation, and scale.
    The first node stays fixed to remove the graph's coordinate ambiguity.
    """
    import torch
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import MatrixRankWarning, spsolve

    count = len(indices_i)
    node_count = int(torch.maximum(indices_i.max(), indices_j.max()).item()) + 1
    block_columns = np.arange(7)
    edge_rows = np.arange(count)[:, None, None] * 7 + np.arange(7)[None, :, None]
    edge_rows = np.broadcast_to(edge_rows, (count, 7, 7)).reshape(-1)
    columns_i = indices_i.numpy()[:, None, None] * 7 + block_columns[None, None, :]
    columns_j = indices_j.numpy()[:, None, None] * 7 + block_columns[None, None, :]
    columns_i = np.broadcast_to(columns_i, (count, 7, 7)).reshape(-1)
    columns_j = np.broadcast_to(columns_j, (count, 7, 7)).reshape(-1)
    jacobian = coo_matrix(
        (
            np.concatenate((jacobian_i.detach().numpy().ravel(), jacobian_j.detach().numpy().ravel())),
            (np.concatenate((edge_rows, edge_rows)), np.concatenate((columns_i, columns_j))),
        ),
        shape=(count * 7, node_count * 7),
        dtype=np.float64,
    ).tocsc()
    # The graph is invariant to a shared coordinate change. Removing the first
    # node's columns fixes that gauge and keeps the first chunk at the origin.
    jacobian = jacobian[:, 7:]
    values = residual.detach().numpy().reshape(-1).astype(np.float64)
    normal = (jacobian.T @ jacobian).tocsc()
    normal.setdiag(normal.diagonal() * (1.0 + damping))
    right_hand_side = -jacobian.T @ values
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", MatrixRankWarning)
            free_update = spsolve(normal, right_hand_side)
    except (MatrixRankWarning, RuntimeError, ValueError) as error:
        raise RuntimeError("Sim(3) graph has a singular or unsolvable normal system") from error
    if not np.isfinite(free_update).all():
        raise RuntimeError("Sim(3) graph solver returned a non-finite update")
    update = np.zeros((node_count, 7), dtype=np.float32)
    update[1:] = free_update.reshape(-1, 7)
    return torch.from_numpy(update)


def optimize_sim3(
    sequential_transforms: Sequence[Sim3],
    loop_constraints: Sequence[tuple[int, int, Sim3]],
    *,
    max_iterations: int = 30,
    lambda_init: float = 1e-6,
) -> list[Sim3]:
    """Optimize chunk transforms with sequential and loop constraints on CPU.

    Sequential entry ``k`` maps chunk ``k+1`` into chunk ``k``. A loop entry
    ``(i, j, transform)`` maps chunk ``i`` into chunk ``j``. The returned list
    has the same adjacent-transform convention. Cumulative application starts
    from the identity transform for chunk zero.

    The confidence-weighted alignment step has already produced the edge
    measurements. This optimizer uses VGGT-Long's unweighted graph residuals
    and sparse Levenberg–Marquardt update. Optional dependencies are imported
    only when a loop constraint actually needs optimization.
    """
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, int) or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer")
    if not np.isfinite(lambda_init) or lambda_init <= 0:
        raise ValueError("lambda_init must be finite and positive")
    sequential = [_validated_transform(transform) for transform in sequential_transforms]
    node_count = len(sequential) + 1
    loops = []
    for i, j, transform in loop_constraints:
        if (
            isinstance(i, bool) or isinstance(j, bool)
            or not isinstance(i, (int, np.integer))
            or not isinstance(j, (int, np.integer))
            or not 0 <= i < node_count or not 0 <= j < node_count or i == j
        ):
            raise ValueError("Loop constraints need distinct, valid chunk indices")
        loops.append((int(i), int(j), _validated_transform(transform)))
    if not loops:
        return sequential

    try:
        import pypose as pp
        import torch
        from scipy.spatial.transform import Rotation
    except ImportError as error:
        raise ImportError("Long graph optimization requires: pip install -e '.[long]'") from error

    # Reconstruction may run inside inference_mode, but this CPU solver needs
    # autograd Jacobians. Create every graph tensor inside the local context.
    with torch.inference_mode(False), torch.enable_grad():
        def lie_transform(transform: Sim3):
            scale, rotation, translation = transform
            quaternion = Rotation.from_matrix(rotation).as_quat()
            values = np.concatenate((translation, quaternion, [scale]))
            return pp.Sim3(torch.from_numpy(values).float())

        absolute = [pp.Sim3(torch.tensor([0., 0., 0., 0., 0., 0., 1., 1.]))]
        for transform in sequential:
            absolute.append(absolute[-1] @ lie_transform(transform))
        absolute = torch.stack(absolute)
        inverse_log_poses = absolute.Inv().Log()
        indices_i = torch.tensor([*range(1, node_count), *(i for i, _, _ in loops)], dtype=torch.long)
        indices_j = torch.tensor([*range(node_count - 1), *(j for _, j, _ in loops)], dtype=torch.long)
        measurements = pp.Sim3(torch.stack([
            *(lie_transform(transform).tensor() for transform in sequential),
            *(lie_transform(transform).tensor() for _, _, transform in loops),
        ]))

        def edge_residual(source, target):
            return (measurements @ pp.Exp(source) @ pp.Exp(target).Inv()).Log().tensor()

        def residual(poses):
            return edge_residual(poses[indices_i], poses[indices_j])

        damping = float(lambda_init)
        costs = []
        for iteration in range(max_iterations):
            source = inverse_log_poses[indices_i]
            target = inverse_log_poses[indices_j]
            errors = edge_residual(source, target)
            if not torch.isfinite(errors).all():
                raise RuntimeError("Sim(3) graph produced non-finite residuals")
            current_cost = float(errors.square().mean())
            costs.append(current_cost)
            if current_cost <= 1e-12:
                break

            def summed_residual(source, target):
                return edge_residual(source, target).sum(dim=0)

            jacobian_i, jacobian_j = torch.autograd.functional.jacobian(
                summed_residual, (source, target), vectorize=True,
            )
            # Each edge depends on only its two endpoints. The summed output gives
            # seven-by-seven Jacobian blocks without a dense whole-graph Jacobian.
            jacobian_i = jacobian_i.permute(1, 0, 2)
            jacobian_j = jacobian_j.permute(1, 0, 2)
            if not torch.isfinite(jacobian_i).all() or not torch.isfinite(jacobian_j).all():
                raise RuntimeError("Sim(3) graph produced non-finite Jacobians")
            update = _solve_update(jacobian_i, jacobian_j, indices_i, indices_j, errors, damping)
            candidate = inverse_log_poses + update
            candidate_errors = residual(candidate)
            if not torch.isfinite(candidate_errors).all():
                raise RuntimeError("Sim(3) graph update produced non-finite residuals")
            new_cost = float(candidate_errors.square().mean())
            if new_cost < current_cost:
                inverse_log_poses = candidate
                damping /= 2.0
            else:
                damping *= 2.0
            if current_cost < 1e-5 and iteration >= 4:
                if costs[-5] / max(costs[-1], np.finfo(float).tiny) < 1.5:
                    break

        optimized = pp.Exp(inverse_log_poses).Inv()
        result = []
        for index in range(node_count - 1):
            relative = (optimized[index].Inv() @ optimized[index + 1]).tensor().detach().numpy()
            rotation = Rotation.from_quat(relative[3:7]).as_matrix()
            result.append(_validated_transform((float(relative[7]), rotation, relative[:3])))
        return result
