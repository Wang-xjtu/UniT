# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE.txt file in the root directory of this source tree.

"""Distributed training loop for the shared UniT model."""

from __future__ import annotations

import contextlib
import gc
import logging
import math
import os
import time
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
import torch.distributed as dist
from hydra.utils import instantiate
from torch import nn

from training.step import training_forward
from training.train_utils.checkpoint import (
    DDPCheckpointSaver,
    initialize_model,
    load_training_checkpoint,
)
from training.train_utils.distributed import get_machine_local_and_dist_rank
from training.train_utils.freeze import freeze_modules
from training.train_utils.general import (
    AverageMeter,
    DurationMeter,
    ProgressMeter,
    copy_data_to_device,
    model_summary,
    set_seeds,
)
from training.train_utils.logging import setup_logging
from training.train_utils.normalization import transform_extrinsics_and_points_batch
from training.train_utils.optimizer import construct_optimizers


class Trainer:
    """Own model, data, optimization, logging, and complete epoch checkpoints.

    Each epoch performs ``limit_train_batches`` optimizer updates. Accumulation
    divides a loaded batch into microbatches without changing that update count.
    """

    def __init__(
        self,
        *,
        data,
        model,
        logging,
        checkpoint,
        initialization,
        max_epochs: int,
        output_dir: str,
        mode: str = "train",
        device: str = "cuda",
        seed_value: int = 42,
        val_epoch_freq: int = 1,
        distributed=None,
        cuda=None,
        limit_train_batches: int | None = None,
        limit_val_batches: int | None = None,
        optim=None,
        loss=None,
        accum_steps: int = 1,
        **kwargs: Any,
    ) -> None:
        if mode not in {"train", "val"}:
            raise ValueError("mode must be 'train' or 'val'")
        if max_epochs < 1 or accum_steps < 1 or val_epoch_freq < 1:
            raise ValueError("max_epochs, accum_steps and val_epoch_freq must be positive")
        for name, limit in (
            ("limit_train_batches", limit_train_batches),
            ("limit_val_batches", limit_val_batches),
        ):
            if limit is None:
                if name == "limit_train_batches" and mode == "train":
                    # Dynamic batches have no fixed full-epoch length.
                    raise ValueError(
                        "Set limit_train_batches to a positive integer; "
                        "dynamic training requires an explicit number of updates per epoch"
                    )
                continue
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError(f"{name} must be a positive integer")
        self.data_conf = data
        self.model_conf = model
        self.loss_conf = loss
        self.logging_conf = logging
        self.checkpoint_conf = checkpoint
        self.optim_conf = optim
        self.initialization_conf = initialization
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.max_epochs = max_epochs
        self.accum_steps = accum_steps
        self.mode = mode
        self.seed_value = seed_value
        self.val_epoch_freq = val_epoch_freq
        self.limit_train_batches = limit_train_batches
        self.limit_val_batches = limit_val_batches
        self.start_time = time.time()
        self.ckpt_time_elapsed = 0.0
        self.epoch = 0
        self.where = 0.0
        self.optimizer_steps = 0
        self.steps = {"train": 0, "val": 0}
        self.tb_writer = None

        # Resume bypasses initialization completely: full state is restored below.
        self.resume_path = checkpoint.resume_checkpoint_path
        if self.resume_path is not None:
            if not Path(self.resume_path).expanduser().is_file():
                raise FileNotFoundError(f"Resume checkpoint not found: {self.resume_path}")
        else:
            if initialization.source not in {"vggt", "unit"}:
                raise ValueError("initialization.source must be 'vggt' or 'unit'")
            if initialization.checkpoint is None:
                raise ValueError("Set initialization.checkpoint to VGGT or UniT weights for a fresh run")
            if not Path(initialization.checkpoint).expanduser().is_file():
                raise FileNotFoundError(f"Initialization checkpoint not found: {initialization.checkpoint}")

        self.local_rank, self.distributed_rank = get_machine_local_and_dist_rank()
        if device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable; use device=cpu for a CPU run")
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device("cuda", self.local_rank)
        elif device == "cpu":
            self.device = torch.device("cpu")
        else:
            raise ValueError("device must be 'cuda' or 'cpu'")
        try:
            self._setup_distributed(distributed, cuda)
            self._prepare_output_directory()
            setup_logging(
                output_dir=self.logging_conf.log_dir,
                rank=self.rank,
                log_level_primary=self.logging_conf.log_level_primary,
                log_level_secondary=self.logging_conf.log_level_secondary,
                all_ranks=self.logging_conf.all_ranks,
            )
            set_seeds(seed_value, max_epochs, self.distributed_rank)
            self._setup_components()
            self._setup_dataloaders()
            self.model.to(self.device)
            self.time_elapsed_meter = DurationMeter("Time Elapsed", self.device, ":.4f")
            self.optims = construct_optimizers(self.model, self.optim_conf)
            if self.resume_path is not None:
                self._load_resuming_checkpoint(self.resume_path)
            self.model = nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                find_unused_parameters=distributed.find_unused_parameters,
                gradient_as_bucket_view=distributed.gradient_as_bucket_view,
                bucket_cap_mb=distributed.bucket_cap_mb,
                broadcast_buffers=distributed.broadcast_buffers,
            )
            dist.barrier()
        except BaseException:
            # A failed constructor never reaches the launcher's close() call.
            # Cleanup must not replace the original initialization error.
            with contextlib.suppress(Exception):
                self.close()
            raise

    def _setup_distributed(self, configuration, cuda_configuration) -> None:
        if self.device.type == "cuda" and cuda_configuration is not None:
            torch.backends.cudnn.deterministic = cuda_configuration.cudnn_deterministic
            torch.backends.cudnn.benchmark = cuda_configuration.cudnn_benchmark
            torch.backends.cuda.matmul.allow_tf32 = cuda_configuration.allow_tf32
            torch.backends.cudnn.allow_tf32 = cuda_configuration.allow_tf32
        if not dist.is_initialized():
            backend = "gloo" if self.device.type == "cpu" else configuration.backend
            options = dict(
                backend=backend,
                timeout=timedelta(minutes=configuration.timeout_mins),
            )
            if "WORLD_SIZE" not in os.environ:
                # A direct launch uses a local rendezvous; torchrun supplies env://.
                with NamedTemporaryFile(prefix="unit-training-rendezvous-", delete=False) as handle:
                    rendezvous = handle.name
                Path(rendezvous).unlink()
                options.update(init_method=f"file://{rendezvous}", rank=0, world_size=1)
            dist.init_process_group(**options)
        self.rank = dist.get_rank()
        self.distributed_rank = self.rank

    def _prepare_output_directory(self) -> None:
        """Check once on rank zero before any process opens logs or creates files."""
        error = [None]
        if self.rank == 0:
            try:
                if self.output_dir.exists() and not self.output_dir.is_dir():
                    raise ValueError(f"Output path is not a directory: {self.output_dir}")
                if (
                    self.resume_path is None
                    and self.output_dir.exists()
                    and any(self.output_dir.iterdir())
                ):
                    raise ValueError(
                        f"Output directory is not empty: {self.output_dir}. Choose a new output_dir "
                        "or explicitly set checkpoint.resume_checkpoint_path."
                    )
                for name, value in (
                    ("logging.log_dir", self.logging_conf.log_dir),
                    ("checkpoint.save_dir", self.checkpoint_conf.save_dir),
                ):
                    path = Path(value).expanduser().resolve()
                    if path != self.output_dir and self.output_dir not in path.parents:
                        raise ValueError(f"{name} must be inside output_dir")
                self.output_dir.mkdir(parents=True, exist_ok=True)
            except (OSError, ValueError) as exception:
                error[0] = str(exception)
        dist.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise ValueError(error[0])
        dist.barrier()

    def _setup_components(self) -> None:
        self.model = instantiate(self.model_conf, _recursive_=False)
        if self.resume_path is None:
            initialize_model(
                self.model,
                self.initialization_conf.source,
                self.initialization_conf.checkpoint,
            )
        self.loss = instantiate(self.loss_conf, _recursive_=False)
        self.gradient_clipper = instantiate(self.optim_conf.gradient_clip)
        self.scaler = torch.GradScaler(
            device=self.device.type, enabled=self.optim_conf.amp.enabled
        )
        if self.optim_conf.get("frozen_module_names"):
            freeze_modules(self.model, patterns=self.optim_conf.frozen_module_names)
        self.tb_writer = instantiate(self.logging_conf.tensorboard_writer, _recursive_=False)
        if self.rank == 0:
            model_summary(self.model, log_file=str(self.output_dir / "model.txt"))

    def _setup_dataloaders(self) -> None:
        self.train_dataset = None
        self.val_dataset = instantiate(self.data_conf.get("val"), _recursive_=False)
        if self.val_dataset is not None:
            self.val_dataset.seed = self.seed_value
        if self.mode == "train":
            self.train_dataset = instantiate(self.data_conf.train, _recursive_=False)
            self.train_dataset.seed = self.seed_value

    def _load_resuming_checkpoint(self, path: str) -> None:
        checkpoint = load_training_checkpoint(path)
        self.model.load_state_dict(checkpoint["model"], strict=True)
        optimizer_states = checkpoint["optimizer"]
        if not isinstance(optimizer_states, list):
            optimizer_states = [optimizer_states]
        if len(optimizer_states) != len(self.optims):
            raise ValueError("Resume checkpoint optimizer count does not match the configuration")
        for optimizer, state in zip(self.optims, optimizer_states):
            optimizer.optimizer.load_state_dict(state)
        self.epoch = checkpoint["prev_epoch"] + 1
        self.steps = dict(checkpoint["steps"])
        self.optimizer_steps = checkpoint.get(
            "optimizer_steps", self.steps["train"] // self.accum_steps
        )
        self.ckpt_time_elapsed = checkpoint.get("time_elapsed", 0.0)
        if self.train_dataset is not None and "aspect_ratio_rng_state" in checkpoint:
            self.train_dataset.batch_sampler.rng.setstate(checkpoint["aspect_ratio_rng_state"])
        if self.optim_conf.amp.enabled and "scaler" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler"])
        logging.info(
            "Resumed epoch %d after %d optimizer updates", self.epoch, self.optimizer_steps
        )

    def save_checkpoint(self, epoch: int, checkpoint_names: Sequence[str] | None = None) -> None:
        if checkpoint_names is None:
            checkpoint_names = ["checkpoint"]
            frequency = self.checkpoint_conf.save_freq
            if frequency > 0 and epoch % frequency == 0 and (epoch > 0 or frequency == 1):
                checkpoint_names.append(f"checkpoint_{epoch}")
        states = [optimizer.optimizer.state_dict() for optimizer in self.optims]
        content = dict(
            prev_epoch=epoch, steps=self.steps, optimizer_steps=self.optimizer_steps,
            time_elapsed=self.time_elapsed_meter.val,
            optimizer=states[0] if len(states) == 1 else states,
        )
        # The aspect ratio sampler has its own RNG that continues across epochs.
        if self.train_dataset is not None:
            content["aspect_ratio_rng_state"] = self.train_dataset.batch_sampler.rng.getstate()
        if self.optim_conf.amp.enabled:
            content["scaler"] = self.scaler.state_dict()
        model = (
            self.model.module
            if isinstance(self.model, nn.parallel.DistributedDataParallel)
            else self.model
        )
        saver = DDPCheckpointSaver(
            self.checkpoint_conf.save_dir, checkpoint_names, self.rank
        )
        saver.save_checkpoint(model=model, **content)

    def run(self) -> None:
        """Execute training and validation; the launcher closes owned resources."""
        if self.mode == "train":
            self.run_train()
        self.run_val()

    def close(self) -> None:
        """Release the logger once, including after partial initialization."""
        if self.tb_writer is not None:
            writer = self.tb_writer
            self.tb_writer = None
            writer.close()

    def run_train(self) -> None:
        while self.epoch < self.max_epochs:
            set_seeds(self.seed_value + self.epoch * 100, self.max_epochs, self.distributed_rank)
            loader = self.train_dataset.get_loader(epoch=self.epoch + self.distributed_rank)
            self.train_epoch(loader)
            if self.checkpoint_conf.to_save:
                self.save_checkpoint(self.epoch)
            del loader
            self._release_unused_memory()
            if self.epoch % self.val_epoch_freq == 0 and self.epoch < self.max_epochs - 1:
                self.run_val()
            self.epoch += 1

    def run_val(self) -> None:
        if self.val_dataset is None:
            return
        loader = self.val_dataset.get_loader(epoch=self.epoch + self.distributed_rank)
        self.val_epoch(loader)
        del loader
        self._release_unused_memory()

    def _release_unused_memory(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)

    def _make_meters(self, phase: str, limit: int):
        keys = self._get_scalar_log_keys(phase)
        losses = {f"Loss/{phase}_{key}": AverageMeter(f"Loss/{phase}_{key}", self.device, ":.4f") for key in keys}
        if phase == "train" and self.gradient_clipper is not None:
            for configuration in self.gradient_clipper.configs:
                key = "Grad/" + ",".join(configuration["module_names"])
                losses[key] = AverageMeter(key, self.device, ":.4f")
        batch_time = AverageMeter("Batch Time", self.device, ":.4f")
        data_time = AverageMeter("Data Time", self.device, ":.4f")
        memory = AverageMeter("Mem (GB)", self.device, ":.4f")
        progress = ProgressMeter(
            limit,
            [batch_time, data_time, memory, self.time_elapsed_meter, *losses.values()],
            prefix=f"{phase.title()} Epoch: [{self.epoch}]",
        )
        return losses, batch_time, data_time, memory, progress

    @staticmethod
    def _batch_limit(loader, configured: int | None, phase: str) -> int:
        limit = len(loader) if configured is None else configured
        if limit < 1:
            raise ValueError(f"The {phase} loader is empty")
        if len(loader) < limit:
            raise ValueError(f"The {phase} loader has {len(loader)} batches, fewer than the requested {limit}")
        return limit

    @property
    def amp_dtype(self) -> torch.dtype:
        name = self.optim_conf.amp.amp_dtype
        if name not in {"bfloat16", "float16"}:
            raise ValueError("optim.amp.amp_dtype must be bfloat16 or float16")
        return torch.bfloat16 if name == "bfloat16" else torch.float16

    def train_epoch(self, loader) -> None:
        limit = self._batch_limit(loader, self.limit_train_batches, "train")
        losses, batch_time, data_time, memory, progress = self._make_meters("train", limit)
        self.model.train()
        if self.gradient_clipper is not None:
            self.gradient_clipper.setup_clipping(self.model)
        end = time.time()
        completed = 0
        for index, batch in enumerate(loader):
            if index >= limit:
                break
            data_time.update(time.time() - end)
            with torch.autocast(device_type=self.device.type, enabled=False):
                batch = self._process_batch(batch)
            batch = copy_data_to_device(batch, self.device, non_blocking=True)
            chunks = chunk_batch_for_accum_steps(batch, self.accum_steps)
            self._run_steps_on_batch_chunks(chunks, "train", losses)
            # The first update uses progress 0. The last update is strictly below 1,
            # as required by fvcore's composite scheduler (80,000 updates by default).
            self.where = (self.epoch + index / limit) / self.max_epochs
            for optimizer in self.optims:
                optimizer.step_schedulers(self.where)
            self._log_schedulers()
            if self.gradient_clipper is not None:
                for optimizer in self.optims:
                    self.scaler.unscale_(optimizer.optimizer)
                for key, norm in self.gradient_clipper(self.model).items():
                    losses[f"Grad/{key}"].update(norm)
            for optimizer in self.optims:
                self.scaler.step(optimizer.optimizer)
            self.scaler.update()
            self.optimizer_steps += 1
            completed += 1
            batch_time.update(time.time() - end)
            end = time.time()
            self.time_elapsed_meter.update(end - self.start_time + self.ckpt_time_elapsed)
            if self.device.type == "cuda":
                memory.update(torch.cuda.max_memory_allocated(self.device) / 1e9)
            if index % self.logging_conf.log_freq == 0:
                progress.display(index)
        if completed != limit:
            raise RuntimeError(f"Training loader ended after {completed} updates; expected {limit}")

    @torch.no_grad()
    def val_epoch(self, loader) -> None:
        limit = self._batch_limit(loader, self.limit_val_batches, "val")
        losses, batch_time, data_time, memory, progress = self._make_meters("val", limit)
        self.model.eval()
        end = time.time()
        for index, batch in enumerate(loader):
            if index >= limit:
                break
            data_time.update(time.time() - end)
            with torch.autocast(device_type=self.device.type, enabled=False):
                batch = self._process_batch(batch)
            batch = copy_data_to_device(batch, self.device, non_blocking=True)
            with torch.autocast(
                device_type=self.device.type,
                enabled=self.optim_conf.amp.enabled,
                dtype=self.amp_dtype,
            ):
                self._step(batch, self.model, "val", losses)
            batch_time.update(time.time() - end)
            end = time.time()
            self.time_elapsed_meter.update(end - self.start_time + self.ckpt_time_elapsed)
            if self.device.type == "cuda":
                memory.update(torch.cuda.max_memory_allocated(self.device) / 1e9)
            if index % self.logging_conf.log_freq == 0:
                progress.display(index)

    def _run_steps_on_batch_chunks(self, batches, phase: str, loss_meters) -> None:
        for optimizer in self.optims:
            optimizer.zero_grad(set_to_none=True)
        for index, batch in enumerate(batches):
            synchronize = index == len(batches) - 1
            context = contextlib.nullcontext() if synchronize else self.model.no_sync()
            with context:
                with torch.autocast(
                    device_type=self.device.type,
                    enabled=self.optim_conf.amp.enabled,
                    dtype=self.amp_dtype,
                ):
                    loss_dict = self._step(batch, self.model, phase, loss_meters)
                loss = loss_dict["loss_objective"]
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"Non-finite {phase} loss: {loss.item()}")
                loss = loss / len(batches)
                self.scaler.scale(loss).backward()

    def _process_batch(self, batch: Mapping) -> Mapping:
        batch["extrinsics"], batch["wor_points"] = transform_extrinsics_and_points_batch(
            extrinsics=batch["extrinsics"], world_points=batch["wor_points"]
        )
        return batch

    def _step(self, batch, model: nn.Module, phase: str, loss_meters):
        predictions = training_forward(batch, model, training=phase == "train")
        loss_dict = self.loss(predictions, batch)
        log_data = {**batch, **predictions, **loss_dict}
        self._update_and_log_scalars(log_data, phase, self.steps[phase], loss_meters)
        if self.rank == 0:
            self._log_visuals(log_data, phase, self.steps[phase])
        self.steps[phase] += 1
        return loss_dict

    def _get_scalar_log_keys(self, phase: str) -> Sequence[str]:
        configuration = self.logging_conf.scalar_keys_to_log
        return configuration[phase].keys_to_log if configuration else []

    @torch.no_grad()
    def _update_and_log_scalars(self, data, phase: str, step: int, loss_meters) -> None:
        batch_size = data["extrinsics"].shape[0]
        for key in self._get_scalar_log_keys(phase):
            if key in data:
                value = data[key].item() if torch.is_tensor(data[key]) else data[key]
                loss_meters[f"Loss/{phase}_{key}"].update(value, batch_size)
                if step % self.logging_conf.log_freq == 0:
                    self.tb_writer.log(f"Values/{phase}/{key}", value, step)

    def _log_schedulers(self) -> None:
        if self.steps["train"] % self.logging_conf.log_freq != 0:
            return
        for optimizer_index, optimizer in enumerate(self.optims):
            for group_index, group in enumerate(optimizer.optimizer.param_groups):
                for option in optimizer.schedulers[group_index]:
                    self.tb_writer.log(
                        f"Optim/{optimizer_index}_{group_index}/{option}",
                        group[option],
                        self.steps["train"],
                    )
        self.tb_writer.log("Optim/where", self.where, self.steps["train"])

    @torch.no_grad()
    def _log_visuals(self, batch, phase: str, step: int) -> None:
        configuration = self.logging_conf
        frequency = configuration.log_visual_frequency.get(phase, 0)
        if not configuration.log_visuals or frequency <= 0 or step % frequency:
            return
        import numpy as np
        import trimesh

        frames = configuration.visuals_per_batch_to_log
        mask = batch["point_masks"][:1, :frames]
        rgb = batch["images"][:1, :frames].permute(0, 1, 3, 4, 2)[mask]
        names = configuration.visuals_keys_to_log[phase].log_type.split("&")
        scene_name = batch["seq_name"][0].replace("/", "_")
        directory = Path(configuration.log_dir) / "visuals" / phase / f"{step}_{scene_name}"
        directory.mkdir(parents=True, exist_ok=True)
        pure_colors = {
            "wor_points": [0.121, 0.466, 0.705],
            "world_points": [0.839, 0.153, 0.157],
        }
        combined_points, combined_colors = [], []
        for name in names:
            points = batch[name][:1, :frames][mask].float().cpu().numpy()
            colors = (rgb.float().cpu().numpy() * 255).astype(np.uint8)
            trimesh.PointCloud(vertices=points, colors=colors).export(directory / f"{name}.ply")
            combined_points.append(points)
            color = np.asarray(pure_colors[name]) * 255
            combined_colors.append(np.tile(color.astype(np.uint8), (len(points), 1)))
        trimesh.PointCloud(
            vertices=np.concatenate(combined_points),
            colors=np.concatenate(combined_colors),
        ).export(directory / "pure_points.ply")


def chunk_batch_for_accum_steps(batch: Mapping, accum_steps: int) -> list[Mapping]:
    """Split along the batch axis; never silently discard a partial microbatch."""
    batch_size = batch["images"].shape[0]
    if accum_steps < 1 or batch_size % accum_steps:
        raise ValueError("Batch size must be divisible by accum_steps")
    if accum_steps == 1:
        return [batch]
    return [_get_batch_chunk(batch, index, accum_steps) for index in range(accum_steps)]


def _get_batch_chunk(data: Any, index: int, count: int) -> Any:
    if torch.is_tensor(data) or (
        isinstance(data, Sequence) and not isinstance(data, str) and len(data) > 0
        and isinstance(data[0], (str, int, float, bool))
    ):
        size = len(data) // count
        return data[size * index:size * (index + 1)]
    if isinstance(data, Mapping):
        return {key: _get_batch_chunk(value, index, count) for key, value in data.items()}
    if isinstance(data, Sequence) and not isinstance(data, str):
        return [_get_batch_chunk(value, index, count) for value in data]
    return data
