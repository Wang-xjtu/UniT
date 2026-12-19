# Evaluating UniT

[Data preparation](#data-preparation) · [Evaluation](#evaluation) · [Results](#results)

| Task | Supported datasets (`--dataset`) |
| --- | --- |
| [Monocular depth estimation](#monocular-depth-estimation) | `sintel`, `kitti`, `nyu-v2` |
| [Video depth estimation](#video-depth-estimation) | `sintel`, `bonn`, `eth3d` |
| [Depth completion](#depth-completion) | `sintel`, `kitti`, `nyu-v2` |
| [Camera pose estimation](#camera-pose-estimation) | `sintel`, `tum`, `scannetv2` |
| [Multi-view reconstruction](#multi-view-reconstruction) | `7scenes`, `nrgbd`, `dtu` |
| [Multi-modal reconstruction](#multi-modal-reconstruction) | `7scenes`, `eth3d`, `scannetv2` |
| [Long-horizon perception](#long-horizon-perception) | `kitti-odometry`, `nrgbd` |

## Data preparation

Set `DATA` to the directory containing your datasets. Create or symlink only the folders you need.

```bash
export DATA=/path/to/evaluation_data
```

| Folder under `$DATA` | How to prepare it |
| --- | --- |
| `sintel` | Follow [MonST3R](https://github.com/Junyi42/monst3r/blob/main/data/evaluation_script.md#sintel). Keep `final/`, `depth/` and `camdata_left/` under `training/`. |
| `kitti` | Follow [MonST3R](https://github.com/Junyi42/monst3r/blob/main/data/evaluation_script.md#kitti) to generate `val_selection_cropped/` under `depth_selection/`. |
| `nyu-v2` | Rename the [downloaded folder](https://github.com/Junyi42/monst3r/blob/main/data/download_nyuv2.sh) from `nyu_v2` to `nyu-v2` before running [prepare_nyuv2.py](https://github.com/Junyi42/monst3r/blob/main/datasets_preprocess/prepare_nyuv2.py). |
| `bonn` | Extract the [Bonn scenes](https://github.com/Junyi42/monst3r/blob/main/data/download_bonn.sh) into `rgbd_bonn_dataset/`, then run [prepare_bonn.py](https://github.com/Junyi42/monst3r/blob/main/datasets_preprocess/prepare_bonn.py). |
| `tum` | [Download TUM-Dynamic](https://github.com/Junyi42/monst3r/blob/main/data/download_tum_dynamics.sh), then run [prepare_tum.py](https://github.com/Junyi42/monst3r/blob/main/datasets_preprocess/prepare_tum.py). |
| `7scenes` | Extract [7-Scenes](https://github.com/HengyiWang/spann3r/blob/main/docs/data_preprocess.md#7-scenes) and its sequence archives. Set `src_folder` to the dataset root in [SimpleRecon's script](https://github.com/nianticlabs/simplerecon/blob/main/data_scripts/7scenes_preprocessing.py) and run it to generate `*.depth.proj.png`. |
| `nrgbd`, `dtu` | Follow [Spann3R](https://github.com/HengyiWang/spann3r/blob/main/docs/data_preprocess.md#evaluation-datasets). Link `neural_rgbd` as `nrgbd` and `dtu_test` as `dtu`. |
| `eth3d` | Run [prepare_eth3d.sh](https://github.com/yyfz/Pi3/blob/evaluation/datasets/preprocess/prepare_eth3d.sh) from the root of Pi3's evaluation branch. |
| `scannetv2` | Extract each `.sens` file into `scans_test/<scene>/` with [MonST3R's reader](https://github.com/Junyi42/monst3r/blob/main/datasets_preprocess/scannet_sens_reader.py). Run [CUT3R's script](https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_scannet.py) and link the processed `scans_test/` as `scannetv2`. |
| `kitti-odometry` | Download [color images and poses](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) for sequences 00–10. Keep `sequences/` and `poses/` under `dataset/`. |

- In MonST3R, run download scripts from `data/` and Python scripts from `datasets_preprocess/`.
- For ScanNetv2, create an empty `scans_train/` next to `scans_test/` if you only have the test split.

## Evaluation

Run the commands from the repository root with the [`eval` dependencies](pyproject.toml) installed. Set `--dataset` to a name in the [task list](#evaluating-unit) and choose a new output directory outside `$DATA`.

- The default weights come from [Haotian-sx/UniT](https://huggingface.co/Haotian-sx/UniT). For local weights, add `--checkpoint PATH`.
- Use `--sequence NAME` to select one sequence from the [dataset splits](evaluation/configs).
- Video depth, camera pose and multi-view reconstruction run both offline and online. Add `--mode offline` or `--mode online` to run just one.

### Monocular depth estimation

```bash
python -m evaluation \
  --task monodepth --dataset nyu-v2 \
  --data-root "$DATA" \
  --output-dir outputs/nyu_depth
```

### Video depth estimation

```bash
python -m evaluation \
  --task videodepth --dataset sintel \
  --data-root "$DATA" \
  --output-dir outputs/sintel_depth
```

### Depth completion

```bash
python -m evaluation \
  --task depthcompletion \
  --dataset kitti \
  --data-root "$DATA" \
  --output-dir outputs/kitti_completion
```

Sparse depth is generated from the reference maps. All four patterns run by default. Use `--pattern` to select `uniform`, `lidar`, `sfm` or `grid`.

### Camera pose estimation

```bash
python -m evaluation \
  --task relpose --dataset tum \
  --data-root "$DATA" \
  --output-dir outputs/tum_pose
```

### Multi-view reconstruction

```bash
python -m evaluation \
  --task mv_recon --dataset 7scenes \
  --data-root "$DATA" \
  --output-dir outputs/7scenes_rgb
```

### Multi-modal reconstruction

```bash
python -m evaluation \
  --task multi_modal --dataset 7scenes \
  --data-root "$DATA" \
  --output-dir outputs/7scenes_mm
```

By default, the script tests all seven combinations of camera intrinsics (`K`), poses (`P`) and depth (`D`) alongside RGB. To test one combination, set `--observations` to `K`, `P`, `D`, `KP`, `KD`, `PD` or `KPD`.

### Long-horizon perception

**KITTI-Odometry**

Both modes run by default. Use `--mode hybrid` for UniT alone. If GPU memory is limited, use `--mode long` to run only [UniT Long](LONG.md).

```bash
python -m evaluation --task long_seq \
  --dataset kitti-odometry \
  --data-root "$DATA" \
  --output-dir outputs/kitti_odometry
```

**Neural RGB-D**

Use `--length N` for a single sequence length, or omit it to evaluate 50 to 500 views in steps of 50.

```bash
python -m evaluation \
  --task long_seq --dataset nrgbd \
  --data-root "$DATA" \
  --output-dir outputs/nrgbd_long
```

## Results

Open `summary.csv` for dataset averages. `scores.csv` lists scores per image or sequence, and `run.json` records the settings.

| Task | Metrics |
| --- | --- |
| Depth estimation and completion | `AbsRel` ↓, `RMSE` (m) ↓, `delta1` (δ < 1.25) ↑ |
| Camera pose | `ATE` (m) ↓, `RPE_trans` (m) ↓, `RPE_rot` (°) ↓ |
| Reconstruction | Accuracy (`Acc`, m) ↓, completion (`Comp`, m) ↓, normal consistency (`NC`) ↑ |
| Long-horizon perception | `ATE` (m) ↓ on both datasets, depth `RMSE` (m) ↓ on Neural RGB-D |

To compare results at the predicted scale, look for `metric` or `se3` in the `alignment` column. `median` and `sim3` allow rescaling.

For long sequences on Neural RGB-D, a run over all scenes also writes `nrgbd_long_seq.csv` with normalized scores by length.

> [!NOTE]
> Results may vary slightly across GPUs.

**Acknowledgements.** We thank [Pi3](https://github.com/yyfz/Pi3/tree/evaluation) for the evaluation code and frame lists, and [MonST3R](https://github.com/Junyi42/monst3r), [Spann3R](https://github.com/HengyiWang/spann3r) and [CUT3R](https://github.com/CUT3R/CUT3R) for the data preparation scripts.
