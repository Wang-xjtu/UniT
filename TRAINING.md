# Training UniT

Train or fine-tune the same `unit.UniT` model used for inference.

[Installation](#installation) · [Data](#data) · [Training](#training) · [Checkpoints](#checkpoints)

## Installation

From the repository root, add the training dependencies to your Python 3.11 environment:

```bash
python -m pip install -e '.[train]'
```

## Data

Prepare the datasets with [DATA_PREPARATION.md](DATA_PREPARATION.md), then set their parent directory:

```bash
export UNIT_DATA_ROOT=/path/to/prepared_datasets
```

It should contain the directories configured in [datasets.yaml](training/config/datasets.yaml), for example:

```text
prepared_datasets/
├── vkitti/
├── processed_ARKitScenes/highres_raw/
├── processed_Dynamic_replica/
├── ...
└── processed_midair/
```

The default dataset mixture follows the paper. Adjust paths or select your datasets in `training/config/datasets.yaml`. If you use a smaller subset, lower `limit_train_batches` so every GPU has enough batches to finish each epoch. Each [loader](training/data/datasets) defines the expected files; training does not write to the data directories.

### Coordinate convention

Training uses the **OpenCV camera convention**. Preprocessing resolves dataset-specific camera axes; loaders return the following quantities:

| Quantity | Convention |
| --- | --- |
| Camera axes | x right, y down, z forward |
| Depth | Camera-z depth in meters; zero marks invalid pixels |
| Intrinsics | Pinhole camera matrix in RGB image pixels |
| Extrinsics | `3×4` world-to-camera matrix; translation in meters |

When adding a dataset, resolve its units, camera axes, and pose convention in preprocessing; its loader should return the quantities above. Resize, crop, and rotation must update the images and geometry together. Training then expresses poses and common-frame points relative to the first sampled camera without changing their metric scale.

## Training

Initialize from [VGGT](https://github.com/facebookresearch/vggt)'s pretrained weights:

```bash
torchrun --standalone --nproc_per_node=8 --module training.launch \
  --config train \
  initialization.checkpoint=/path/to/vggt.pt \
  output_dir=outputs/unit_train
```

Set `--nproc_per_node` to the number of GPUs, including `1` for a single GPU. Choose a new output directory for each fresh run. VGGT initialization loads parameters with matching names and shapes; UniT-specific modules retain their initialization.

The defaults are in [train.yaml](training/config/train.yaml). Append `key=value` overrides to the command, such as `max_img_per_gpu=24 num_workers=4`.

| Setting | Default |
| --- | --- |
| Image size | 518 pixels; aspect ratio sampled from 0.33 to 1.0 |
| Sequence length | 12–24 frames, with random group sizes |
| Per-GPU image budget | 48; batch size adapts to sequence length |
| Image encoder | DINO, frozen |
| Learning rate | `1e-5`; `1e-4` for new modules |
| Schedule | 80,000 optimizer steps; 5% warmup, then cosine decay |
| Precision and memory | BF16 and gradient checkpointing |
| Gradient clipping | Norm 1.0 per model component |

The full recipe uses **64 H100 GPUs**. Fewer GPUs are supported, but change the effective global batch size. To fit smaller GPUs, reduce `max_img_per_gpu` and, if needed, `img_nums` together: the image budget must fit at least one sequence.

`accum_steps` splits each loaded batch into microbatches and must divide its batch size. Keep the default `1` for the dynamic recipe, where batch size changes with sequence length.

### Multi-node training

Run this on each node with `NODE_RANK` set to 0–7 and `MASTER_ADDR` set to the rank-zero node's address, reachable from all nodes:

```bash
torchrun --nnodes=8 --nproc_per_node=8 --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  --module training.launch --config train \
  initialization.checkpoint=/path/to/vggt.pt \
  output_dir=/shared/path/to/unit_train
```

All nodes must see the same data, initialization weights, and output directory.

## Checkpoints

### Fine-tune UniT

Start a new run from local UniT weights:

```bash
torchrun --standalone --nproc_per_node=8 --module training.launch \
  --config train \
  initialization.source=unit \
  initialization.checkpoint=/path/to/unit_checkpoint.pt \
  output_dir=outputs/unit_finetune
```

UniT initialization strictly loads the model weights and starts a new optimizer and schedule.

### Resume training

Use a **full training checkpoint** to restore the model, optimizer, and progress:

```bash
torchrun --standalone --nproc_per_node=8 --module training.launch \
  --config train \
  checkpoint.resume_checkpoint_path=outputs/unit_train/ckpts/checkpoint.pt \
  output_dir=outputs/unit_train
```

Initialization is skipped when resuming. Inference-only weights do not contain the optimizer or training progress and cannot resume a run.

At each epoch end, `output_dir/ckpts/checkpoint.pt` stores the latest full training state. Additional snapshots follow `checkpoint.save_freq`, in epochs. The output directory also contains the resolved configuration and TensorBoard logs. Keep the same training configuration when resuming.
