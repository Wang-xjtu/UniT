# UniT for long sequences

UniT in the VGGT-Long framework, reported as **Ours-Long** in the paper. It uses the same [UniT weights](https://huggingface.co/Haotian-sx/UniT).

[Usage](#usage) · [Input](#input) · [Output](#output) · [Visualization](#visualization)

## Usage

Run **KITTI-Odometry 04** with the sequential alignment setting used in the paper.

```bash
python demo_long.py \
  --images /path/to/KITTI/dataset/sequences/04/image_2 \
  --chunk-size 60 --overlap 30 --no-loop \
  --output-dir outputs/kitti_04
```

Change `--images` to use another sequence. For local weights, add `--checkpoint /path/to/checkpoint.pt`.

### Installation

From the repository root, add the Long dependencies to your Python 3.11 environment:

```bash
python -m pip install -e '.[long]'
```

## Input

This Long pipeline currently accepts **RGB images only**. UniT's multi-modal inputs could also be used in principle, but have not yet been integrated or tested here.

Pass a directory of RGB images in filename order, all with the same dimensions. For [KITTI-Odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php), use the left color images in `sequences/04/image_2`. Calibration and ground-truth poses are not required.

| Option | Default | Description |
| --- | --- | --- |
| `--chunk-size` | `60` | Frames reconstructed together |
| `--overlap` | `30` | Shared frames between adjacent chunks; must be smaller than the chunk size |
| `--stride` | `1` | Use every Nth image; `1` keeps the full sequence |
| `--target-size` | `518` | Resize width in pixels; must be divisible by 14 |

Use smaller chunks to reduce GPU memory. Intermediate predictions use temporary disk space and are removed after the run.

## Output

Results are written to `outputs/kitti_04/`. Choose a new output directory outside the input images for each run.

| File | Contents |
| --- | --- |
| `camera_poses.txt` | Camera-to-world 3×4 matrices: one 12-value row per selected frame, in input order |
| `chunk_*.ply` | Colored point clouds in the first chunk's coordinates |
| `loop_closures.txt` | Loop candidates and scores; headers only with `--no-loop` |

Point coordinates and camera translations are in meters. Overlapping frames are exported once. Read the camera poses with NumPy:

```python
import numpy as np

poses = np.loadtxt("outputs/kitti_04/camera_poses.txt").reshape(-1, 3, 4)
```

## Visualization

Open the `chunk_*.ply` files together in a point-cloud viewer; they share one coordinate system. Use `--no-save-ply` to export only the trajectory and loop records.

- `--max-depth` limits camera-z depth to **80 m** by default; `0` disables it.
- `--conf-threshold` removes points below the **25th confidence percentile** by default.

These filters affect PLY export, not alignment. See `python demo_long.py --help` for all options. For continuous-context hybrid inference, see the [main README](README.md#inference-modes).

---

<details>
<summary><strong>Python usage</strong></summary>

```python
from contextlib import closing
from unit import UniT
from unit.inference.long import iter_long_predictions

model = UniT.from_pretrained("Haotian-sx/UniT")
with closing(iter_long_predictions(model, "/path/to/KITTI/dataset/sequences/04/image_2")) as chunks:
    for predictions in chunks:
        points = predictions["world_points"]
        poses = predictions["extrinsics"]  # world-to-camera
```

Prediction tensors are on CPU, with the input-frame range recorded in each chunk's `metadata`. Consume one chunk at a time; `closing()` also removes the temporary cache if you stop early.

</details>

<details>
<summary><strong>Optional loop closure</strong></summary>

The paper setting above uses sequential alignment. To enable loop closure, download the retrieval weights:

```bash
mkdir -p checkpoints/long
curl -fL https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt \
  -o checkpoints/long/dino_salad.ckpt
curl -fL https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth \
  -o checkpoints/long/dinov2_vitb14_pretrain.pth
```

Then remove `--no-loop` from the command above and choose a new output directory, such as `outputs/kitti_04_loop`. For weights stored elsewhere, set `--salad-checkpoint PATH` and `--dino-checkpoint PATH`.

Loop verification can process up to 40 frames at once. In Python, run `detect_loops()` before loading UniT, then pass its result as `loop_closures` to `iter_long_predictions()`, using the same ordered image list.

</details>

This integration builds on [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long) and [SALAD](https://github.com/serizba/salad). See [Third-party notices](THIRD_PARTY_NOTICES.md) for source references and licenses.
