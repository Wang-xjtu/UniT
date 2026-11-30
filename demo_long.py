"""Reconstruct overlapping RGB chunks and export an aligned scene and trajectory."""

from __future__ import annotations

import argparse
from contextlib import closing
import importlib
from pathlib import Path
from typing import Sequence

import numpy as np

from unit import UniT
from unit.inference._long_alignment import chunk_ranges
from unit.inference.cli import positive_int
from unit.inference.long import _validate_image_sizes, iter_long_predictions
from unit.utils.geometry import closed_form_inverse_se3
from unit.utils.runtime import (
    create_output_dir,
    ensure_output_path,
    list_image_paths,
    preflight_optional_features,
)
from unit.visualization.export import export_prediction_ply, validate_max_depth


def build_parser() -> argparse.ArgumentParser:
    """Group command-line options in the order used by reconstruction."""
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
    )
    inputs = parser.add_argument_group("Input and weights")
    inputs.add_argument("--images", required=True, help="Image directory in filename order")
    inputs.add_argument(
        "--stride", type=positive_int, default=1, help="Read every Nth sorted image",
    )
    weights = inputs.add_mutually_exclusive_group()
    weights.add_argument(
        "--repo-id", default="Haotian-sx/UniT", help="Hugging Face model repository",
    )
    weights.add_argument("--checkpoint", help="Local UniT checkpoint")
    inputs.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")

    chunks = parser.add_argument_group("Chunk reconstruction")
    chunks.add_argument(
        "--chunk-size", type=positive_int, default=60,
        help="Frames per chunk (default: 60)",
    )
    chunks.add_argument(
        "--overlap", type=positive_int, default=30,
        help="Frames shared by adjacent chunks (default: 30)",
    )
    chunks.add_argument(
        "--target-size", type=positive_int, default=518,
        help="Resize width in pixels, divisible by 14 (default: 518)",
    )

    loops = parser.add_argument_group("Loop closure")
    loops.add_argument(
        "--no-loop", dest="loop", action="store_false",
        help="Use adjacent chunk alignment only",
    )
    loops.add_argument(
        "--salad-checkpoint", default="checkpoints/long/dino_salad.ckpt",
        help="SALAD retrieval weights",
    )
    loops.add_argument(
        "--dino-checkpoint", default="checkpoints/long/dinov2_vitb14_pretrain.pth",
        help="DINOv2 ViT-B/14 retrieval backbone weights",
    )
    loops.add_argument(
        "--retrieval-batch-size", type=positive_int, default=8,
        help="Images per SALAD batch (default: 8)",
    )
    loops.add_argument(
        "--loop-threshold", type=float, default=0.85,
        help="Minimum retrieval similarity (default: 0.85)",
    )

    output = parser.add_argument_group("Output")
    output.add_argument(
        "--output-dir", help="New export directory (default: a fresh folder under outputs/)",
    )
    output.add_argument(
        "--save-ply", action=argparse.BooleanOptionalAction, default=True,
        help="Export an aligned PLY per chunk (default: enabled)",
    )
    output.add_argument(
        "--conf-threshold", type=float, default=25.0,
        help="Confidence percentile for PLY (default: 25)",
    )
    output.add_argument(
        "--max-depth", type=float, default=80.0,
        help="Camera-Z limit for PLY in meters, 0 disables (default: 80)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> Path:
    """Validate inputs, retrieve loops, reconstruct chunks, and export results."""
    args = build_parser().parse_args(argv)
    paths = list_image_paths(args.images, stride=args.stride)
    chunk_ranges(len(paths), args.chunk_size, args.overlap)
    checkpoint = Path(args.checkpoint).expanduser() if args.checkpoint else None
    if checkpoint is not None and not checkpoint.is_file():
        raise FileNotFoundError(f"UniT checkpoint not found: {checkpoint}")
    _validate_image_sizes(paths, args.target_size)
    if not 0 <= args.conf_threshold <= 100:
        raise ValueError("conf_threshold must be between 0 and 100")
    validate_max_depth(args.max_depth)
    if not np.isfinite(args.loop_threshold) or not -1 <= args.loop_threshold <= 1:
        raise ValueError("loop_threshold must be finite and between -1 and 1")
    ensure_output_path(
        args.output_dir, paths,
        protected_roots=[Path(__file__).resolve().parent / "examples"],
    )
    if args.output_dir is not None and Path(args.output_dir).expanduser().exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    preflight_optional_features(save_ply=args.save_ply)

    candidates = []
    if args.loop:
        for package in ("faiss", "pypose", "scipy"):
            try:
                importlib.import_module(package)
            except ImportError as error:
                raise ImportError("Long loop closure requires: pip install -e '.[long]'") from error
        from unit.inference.long import detect_loops

        # Retrieval finishes and releases its model before loading UniT.
        candidates = detect_loops(
            paths,
            salad_checkpoint=args.salad_checkpoint,
            dino_checkpoint=args.dino_checkpoint,
            device=args.device,
            batch_size=args.retrieval_batch_size,
            similarity_threshold=args.loop_threshold,
        )
        print(f"Detected {len(candidates)} loop candidates", flush=True)

    if checkpoint is not None:
        model = UniT.from_checkpoint(checkpoint, device=args.device)
    else:
        model = UniT.from_pretrained(args.repo_id, device=args.device)
    destination = create_output_dir(args.output_dir, prefix="long")
    predictions = iter_long_predictions(
        model, paths,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        target_size=args.target_size,
        loop_closures=candidates,
        cache_dir=destination,
        show_progress=True,
    )
    print(f"Writing reconstruction to {destination}", flush=True)
    # Export begins only after reconstruction and final chunk alignment.
    with closing(predictions), (destination / "camera_poses.txt").open("x") as poses:
        for chunk in predictions:
            metadata = chunk["metadata"]
            start, end = metadata["frame_start"], metadata["frame_end"]
            if metadata["chunk_index"] == 0:
                with (destination / "loop_closures.txt").open("x") as loops:
                    loops.write(
                        "# Retrieval candidates: frame_a frame_b similarity "
                        "(zero-based selected-frame indices)\n"
                    )
                    loops.write(f"# Geometric chunk constraints: {metadata['loop_constraint_count']}\n")
                    for a, b, score in candidates:
                        loops.write(f"{a} {b} {score:.9g}\n")
            camera_to_world = closed_form_inverse_se3(chunk["extrinsics"].numpy())
            if args.save_ply:
                export_prediction_ply(
                    chunk, destination / f"chunk_{metadata['chunk_index']:04d}.ply",
                    args.conf_threshold, max_depth=args.max_depth,
                )
            np.savetxt(poses, camera_to_world[:, :3].reshape(-1, 12), fmt="%.9g")
            poses.flush()
            print(f"Exported frames {start + 1}–{end} of {len(paths)}", flush=True)
    print(f"Saved {len(paths)} camera poses to {destination / 'camera_poses.txt'}")
    return destination


if __name__ == "__main__":
    main()
