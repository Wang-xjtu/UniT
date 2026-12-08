"""Launch UniT training with Hydra overrides and torchrun."""

from __future__ import annotations

import argparse
import os


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Train UniT. Append Hydra overrides as key=value arguments.",
        epilog=(
            "Example: torchrun --standalone --nproc_per_node=8 --module "
            "training.launch --config train initialization.checkpoint=/path/to/model.pt "
            "output_dir=outputs/run"
        ),
    )
    parser.add_argument(
        "--config", default="train",
        help="Packaged training configuration (default: train)",
    )
    args, overrides = parser.parse_known_args(argv)
    if any(argument.startswith("--") for argument in overrides):
        parser.error("Configuration overrides must use key=value syntax")

    # Allocator and backend options must be set before torch is imported.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("MKL_THREADING_LAYER", "GNU")
    os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    from hydra import compose, initialize_config_module
    from omegaconf import OmegaConf
    import torch.distributed as distributed

    from training.trainer import Trainer

    with initialize_config_module(config_module="training.config", version_base="1.2"):
        configuration = compose(config_name=args.config, overrides=overrides)
    trainer = None
    try:
        trainer = Trainer(**configuration)
        if trainer.rank == 0:
            OmegaConf.save(configuration, f"{configuration.output_dir}/config.yaml", resolve=True)
        trainer.run()
    finally:
        try:
            if trainer is not None:
                trainer.close()
        finally:
            if distributed.is_initialized():
                distributed.destroy_process_group()


if __name__ == "__main__":
    main()
