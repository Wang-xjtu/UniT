"""Evaluate UniT or UniT Long on a prepared dataset."""

import argparse
from pathlib import Path

from evaluation.configs import DATASETS, INDOOR_LENGTHS, OBSERVATIONS, PATTERNS, task_settings
from evaluation.datasets import sequences


def parse_args():
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__)
    parser.add_argument("--task", required=True, choices=DATASETS)
    parser.add_argument("--dataset", required=True, help="Dataset name for the selected task.")
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Parent directory of the prepared datasets.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory for scores and run settings.")
    parser.add_argument("--checkpoint", type=Path, help="Local weights instead of Haotian-sx/UniT.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or a CUDA device index such as cuda:1.")
    select = parser.add_argument_group("Subset selection", "Defaults to all settings for this task.")
    select.add_argument("--sequence", help="Evaluate a single sequence, scene or clip by name.")
    select.add_argument("--mode", choices=("offline", "online", "hybrid", "long"),
                        help="Select one inference mode supported by the task.")
    select.add_argument("--length", type=int, choices=INDOOR_LENGTHS,
                        help="Evaluate the first N selected views of each Neural RGB-D sequence.")
    select.add_argument("--observations", choices=OBSERVATIONS,
                        help="Multi-modal reconstruction only. K = intrinsics, P = poses, D = depth.")
    select.add_argument("--pattern", choices=PATTERNS, help="Select one sparse depth pattern.")
    args = parser.parse_args()
    if args.dataset not in DATASETS[args.task]:
        parser.error(f"{args.task} supports {', '.join(DATASETS[args.task])}")

    # Filter complete settings so each Neural RGB-D length keeps its inference mode.
    settings = [
        (mode, variant, length)
        for mode, variant, length in task_settings(args.task, args.dataset)
        if args.mode in (None, mode)
        and args.length in (None, length)
        and args.observations in (None, variant)
        and args.pattern in (None, variant)
    ]
    if not settings:
        parser.error(f"Unsupported options for {args.task} on {args.dataset}.")
    return args, settings


def main():
    args, settings = parse_args()
    root = args.data_root.expanduser().resolve()
    # Each Neural RGB-D run uses a prefix of the same sequence.
    limit = max((length for _, _, length in settings if length is not None), default=None)
    split = sequences(root, args.dataset, args.task, args.sequence, limit=limit)

    destination = args.output_dir.expanduser().resolve()
    if destination.is_relative_to(root):
        raise ValueError("Choose an output directory outside --data-root.")
    if destination.exists() or args.output_dir.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {destination}")

    from unit import UniT
    from evaluation.runner import evaluate

    if args.checkpoint is None:
        model = UniT.from_pretrained("Haotian-sx/UniT", device=args.device)
    else:
        model = UniT.from_checkpoint(args.checkpoint, device=args.device)
    evaluate(model.eval(), args, settings, split, destination)


if __name__ == "__main__":
    main()
