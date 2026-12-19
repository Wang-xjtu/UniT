"""Run one evaluation task and save per-sample scores and dataset averages."""

from collections import defaultdict
import csv
import json

from evaluation.configs import CHUNK_SIZE, INDOOR_QUEUE, ODOMETRY_QUEUE, OVERLAP, WIDTH
from evaluation.datasets import frame_indices
from evaluation.metrics import aggregate
from evaluation.tasks.long_sequence import indoor_scores, odometry_scores
from evaluation.tasks.standard import image_scores, sequence_scores
from unit.utils.runtime import inference_precision


def _scores(model, args, sequence, frames, mode, variant):
    if args.task in ("monodepth", "depthcompletion"):
        return image_scores(model, frames, args.dataset, sequence, variant)
    if args.task == "long_seq":
        if args.dataset == "nrgbd":
            return indoor_scores(model, frames, mode)
        return odometry_scores(model, frames, mode)
    return sequence_scores(model, frames, args.dataset, args.task, mode, variant)


def _write_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def _nrgbd_long_seq_rows(summary):
    """Report Neural RGB-D trajectory and depth errors by sequence length."""
    # Normalize by the full dataset size. The mean over evaluated scenes
    # is reported separately in summary.csv.
    divisor = len(frame_indices("nrgbd", "mv_recon"))
    return [
        {
            "mode": row["mode"],
            "length": row["length"],
            "scenes": row["samples"],
            "divisor": divisor,
            "ATE": row["ATE"] * row["samples"] / divisor,
            "RMSE": row["RMSE"] * row["samples"] / divisor,
        }
        for row in summary
    ]


def _run_config(args, settings, split, device):
    """Record the settings actually used, including the selected frame counts."""
    runs = []
    for mode, variant, length in settings:
        run = dict(mode=mode, variant=variant, length=length)
        if mode == "long":
            run.update(chunk_size=CHUNK_SIZE, overlap=OVERLAP, loop_closure=False)
        elif mode == "hybrid":
            queue = ODOMETRY_QUEUE if args.dataset == "kitti-odometry" else INDOOR_QUEUE
            run.update(queue_capacity=queue)
        runs.append(run)
    return {
        "task": args.task,
        "dataset": args.dataset,
        "width": WIDTH,
        "weights": args.checkpoint.name if args.checkpoint else "Haotian-sx/UniT",
        "device": str(device),
        "precision": str(inference_precision(device)),
        "postprocess": args.task in ("multi_modal", "depthcompletion"),
        "settings": runs,
        "sequences": {name: len(frames) for name, frames in split.items()},
    }


def evaluate(model, args, settings, split, destination):
    """Write per-sample scores as each sequence finishes and summarize by setting."""
    config = _run_config(args, settings, split, next(model.parameters()).device)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    summary = []
    with (destination / "scores.csv").open("x", newline="") as stream:
        writer = None
        for mode, variant, length in settings:
            label = dict(mode=mode, variant=variant, length=length)
            groups = defaultdict(list)
            for name, frames in split.items():
                print(args.dataset, name, mode, variant or "", length or "", flush=True)
                scores = _scores(model, args, name, frames[:length], mode, variant)
                for frame, alignment, metrics in scores:
                    row = dict(sequence=name, frame=frame, **label, alignment=alignment, **metrics)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    groups[alignment].append(metrics)
                stream.flush()
            for alignment, records in groups.items():
                result = aggregate(records)
                summary.append(dict(**label, alignment=alignment, samples=len(records), **result))
                print(alignment, " ".join(f"{k}={v:.6f}" for k, v in result.items()))
    _write_rows(destination / "summary.csv", summary)
    if (args.task == "long_seq" and args.dataset == "nrgbd"
            and split.keys() == frame_indices("nrgbd", "long_seq").keys()):
        _write_rows(destination / "nrgbd_long_seq.csv", _nrgbd_long_seq_rows(summary))
    print(f"Results saved to {destination}")
