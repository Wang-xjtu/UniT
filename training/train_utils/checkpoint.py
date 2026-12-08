# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE.txt file in the root directory of this source tree.

"""Local model initialization and atomic training-state checkpoints."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
from torch import nn

from unit.utils.checkpoint_compat import load_model_state_dict


def initialize_model(model: nn.Module, source: str, checkpoint: str | Path) -> None:
    """Initialize from RGB VGGT weights or a complete UniT model state.

    VGGT initializes only identically named tensors with matching shapes. UniT
    initialization is strict; neither path restores the optimizer or progress.
    """
    path = Path(checkpoint).expanduser()
    if source not in {"vggt", "unit"}:
        raise ValueError("initialization.source must be 'vggt' or 'unit'")
    if not path.is_file():
        raise FileNotFoundError(f"Initialization checkpoint not found: {path}")
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(path, device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if source == "unit":
        load_model_state_dict(model, state, strict=True)
        logging.info("Initialized UniT weights from %s", path)
        return
    if not isinstance(state, Mapping):
        raise TypeError("VGGT initialization requires a parameter state dictionary")
    own_state = model.state_dict()
    filtered_state = {
        name: parameter for name, parameter in state.items()
        if name in own_state and torch.is_tensor(parameter)
        and own_state[name].shape == parameter.shape
    }
    if not filtered_state:
        raise ValueError("The VGGT checkpoint contains no matching model parameters")
    model.load_state_dict(filtered_state, strict=False)
    logging.info("Initialized %d matching VGGT tensors from %s", len(filtered_state), path)


def load_training_checkpoint(checkpoint: str | Path) -> Mapping[str, Any]:
    """Require a complete epoch checkpoint, rather than model-only weights."""
    path = Path(checkpoint).expanduser()
    state = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model", "optimizer", "prev_epoch", "steps"}
    if not isinstance(state, Mapping) or not required.issubset(state):
        raise ValueError(
            "Resume requires a training checkpoint with model, optimizer, prev_epoch "
            "and steps. Use initialization.checkpoint for model-only weights."
        )
    if not isinstance(state["prev_epoch"], int) or state["prev_epoch"] < 0:
        raise ValueError("Resume checkpoint prev_epoch must be a non-negative integer")
    steps = state["steps"]
    if not isinstance(steps, Mapping) or any(
        key not in steps or not isinstance(steps[key], int) or steps[key] < 0
        for key in ("train", "val")
    ):
        raise ValueError("Resume checkpoint steps must contain non-negative train/val counts")
    return state


class DDPCheckpointSaver:
    """Write model and optimizer state from the primary distributed rank."""

    def __init__(self, checkpoint_folder: str | Path, checkpoint_names: Sequence[str],
                 rank: int, epoch: int) -> None:
        self.checkpoint_folder = Path(checkpoint_folder)
        self.checkpoint_names = checkpoint_names
        self.rank = rank
        self.epoch = epoch

    def save_checkpoint(self, model: nn.Module, **training_state: Any) -> None:
        if self.rank != 0:
            return
        self.checkpoint_folder.mkdir(parents=True, exist_ok=True)
        content = {**training_state, "model": model.state_dict()}
        for name in self.checkpoint_names:
            robust_torch_save(content, self.checkpoint_folder / f"{name}.pt")


def robust_torch_save(checkpoint: Mapping[str, Any], path: str | Path) -> None:
    """Replace an own-run checkpoint only after the new file is complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with NamedTemporaryFile(prefix=f".{path.name}.", suffix=".tmp",
                                dir=path.parent, delete=False) as handle:
            temporary_path = Path(handle.name)
            torch.save(checkpoint, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
