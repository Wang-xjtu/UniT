# Training UniT

Train or fine-tune the same `unit.UniT` model used for inference.

[Getting started](#getting-started) · [Data](#data) · [Training settings](#training-settings) · [Checkpoints](#checkpoints)

## Getting started

From the repository root, using Python 3.11:

```bash
python -m pip install -e '.[train]'
export UNIT_DATA_ROOT=/path/to/prepared_datasets

torchrun --standalone --nproc_per_node=8 --module training.launch \
  --config train \
  initialization.checkpoint=/path/to/vggt.pt \
  output_dir=outputs/unit_train
```

This initializes from [VGGT](https://github.com/facebookresearch/vggt)'s pretrained weights. Set `--nproc_per_node` to the number of GPUs on the machine, including `1` for a single GPU. Choose a new output directory for each fresh run.

For multi-node training, run the following on each node, with a different `NODE_RANK`:

```bash
torchrun --nnodes=8 --nproc_per_node=8 --node_rank=$NODE_RANK \
  --master_addr=$MASTER_ADDR --master_port=29500 \
  --module training.launch --config train \
  initialization.checkpoint=/path/to/vggt.pt \
  output_dir=/shared/path/to/unit_train
```

All nodes must see the same data, initialization weights, and output directory.

## Data

The loaders expect **prepared datasets**, not downloaded archives. Dataset download and preprocessing tools will be provided separately.

`UNIT_DATA_ROOT` contains the dataset directories configured in [datasets.yaml](training/config/datasets.yaml), for example:

```text
prepared_datasets/
├── vkitti/
├── processed_ARKitScenes/highres_raw/
├── processed_Dynamic_replica/
├── ...
└── processed_midair/
```

Each dataset entry sets its loader, root directory, and `len_train` sampling weight. Adjust roots or select the datasets you have in `training/config/datasets.yaml`; the expected files are defined in the corresponding [loader](training/data/datasets). Data directories are read-only during training.

The default mixture uses 21 datasets. Their `len_train` weights sum to **658,700** and determine the sampling probabilities. Frame selection also uses the sampled group size; it is independent of these mixture weights.

## Training settings

[train.yaml](training/config/train.yaml) contains the training recipe. Pass overrides after `--config train`, for example:

```bash
torchrun --standalone --nproc_per_node=8 --module training.launch \
  --config train \
  initialization.checkpoint=/path/to/vggt.pt \
  output_dir=outputs/unit_train \
  max_img_per_gpu=24 num_workers=4
```

| Setting | Default |
| --- | --- |
| Image size | 518 pixels; aspect ratio sampled from 0.33 to 1.0 |
| Sequence length | 12–24 frames, with random group sizes |
| Per-GPU image budget | 48; batch size adapts to sequence length |
| Initialization | VGGT; DINO image encoder frozen |
| Learning rate | `1e-5`; `1e-4` for new modules |
| Schedule | 80,000 optimizer steps; 5% warmup, then cosine decay |
| Precision and memory | BF16 and gradient checkpointing |
| Gradient clipping | Norm 1.0 per model component |

The full recipe uses **64 H100 GPUs**. Fewer GPUs are supported, but change the effective global batch size. To fit smaller GPUs, reduce `max_img_per_gpu` and, if needed, `img_nums` together: the image budget must fit at least one sequence.

`accum_steps` splits each loaded batch into microbatches and must divide its batch size. Keep the default `1` for the dynamic recipe, where batch size changes with sequence length.

For 10% of sequences, all geometric observations are dropped. For the rest, depth, intrinsics, and poses are each retained independently with 50% probability per frame.

## Checkpoints

### Initialize from VGGT

Use the default `initialization.source=vggt` and provide `initialization.checkpoint`. Only parameters with matching names and shapes are loaded; UniT-specific modules retain their initialization.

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
