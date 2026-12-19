# Dataset preprocessing

Preprocessing scripts for [UniT training](TRAINING.md). Links are provided for reference; other releases or mirrors may need changes to the scripts.

Use the [preprocessing requirements](datasets_preprocess/requirements.txt) in your UniT training environment. Waymo uses a [separate environment](#waymo).

From the repository root, set the output directory.

```bash
export UNIT_DATA_ROOT=/path/to/prepared_datasets
```

Use training data and a new output directory outside the input tree. For `--scene-list`, provide one training scene ID per line.

### [Virtual KITTI 2](https://europe.naverlabs.com/proxy-virtual-worlds-vkitti-2/)

Extract the RGB, depth, and camera metadata archives under one input directory.

```bash
python -m datasets_preprocess.preprocess_vkitti \
  --input-dir /path/to/extracted_vkitti \
  --output-dir "$UNIT_DATA_ROOT/vkitti"
```

### [ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes/blob/main/DATA.md)

Use the raw data with high-resolution depth.

```bash
python -m datasets_preprocess.preprocess_arkitscenes_highres \
  --input-dir /path/to/ARKitScenes/raw \
  --output-dir "$UNIT_DATA_ROOT/processed_ARKitScenes/highres_raw"
```

### [Dynamic Replica](https://github.com/facebookresearch/dynamic_stereo#download-the-dynamic-replica-dataset)

The input root should contain `train/frame_annotations_train.jgz` and the images and depth maps it references.

```bash
python -m datasets_preprocess.preprocess_dynamic_replica \
  --input-dir /path/to/dynamic_replica \
  --output-dir "$UNIT_DATA_ROOT/processed_Dynamic_replica"
```

### [MapFree](https://nianticspatial.com/research/map-free/dataset)

Also download the [depth maps and sky masks](https://github.com/CUT3R/CUT3R/blob/main/docs/preprocess.md#mapfree).

```bash
python -m datasets_preprocess.preprocess_mapfree \
  --input-dir /path/to/mapfree_colmap \
  --images-dir /path/to/mapfree/train \
  --depth-mask-dir /path/to/mapfree_depth_masks \
  --output-dir "$UNIT_DATA_ROOT/processed_MapFree"
```

### [PointOdyssey](https://pointodyssey.com/)

```bash
python -m datasets_preprocess.preprocess_point_odyssey \
  --input-dir /path/to/PointOdyssey \
  --output-dir "$UNIT_DATA_ROOT/processed_PointOdyssey"
```

### [TartanAir](https://theairlab.org/tartanair-dataset/)

Use 640×480 left-camera data in the original `Easy/Hard` layout.

```bash
python -m datasets_preprocess.preprocess_tartanair \
  --input-dir /path/to/tartanair_training \
  --output-dir "$UNIT_DATA_ROOT/processed_Tartanair"
```

### [Waymo](https://github.com/waymo-research/waymo-open-dataset)

Use Perception TFRecords with the [SDK requirements](datasets_preprocess/requirements-waymo.txt) for Python 3.10. Save the [invalid-frame list](https://drive.google.com/file/d/1xI2SHHoXw1Bm7Lqrn7v56x30stCNuhlv/view) as `invalid_files.h5`.

```bash
python -m datasets_preprocess.preprocess_waymo \
  --input-dir /path/to/waymo_training_tfrecords \
  --invalid-file /path/to/invalid_files.h5 \
  --output-dir "$UNIT_DATA_ROOT/processed_Waymo"
```

### [WildRGB-D](https://github.com/wildrgbd/wildrgbd#dataset-format)

```bash
python -m datasets_preprocess.preprocess_wildrgbd \
  --input-dir /path/to/WildRGBD \
  --output-dir "$UNIT_DATA_ROOT/processed_Wildrgbd"
```

### [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/documentation)

Install `open3d==0.19.0` for mesh rendering. Use [undistorted DSLR images](https://github.com/scannetpp/scannetpp/blob/main/dslr/undistort.py) and include `scans/mesh_aligned_0.05.ply` for each scene.

```bash
python -m datasets_preprocess.preprocess_scannetpp \
  --input-dir /path/to/ScanNet++ \
  --output-dir "$UNIT_DATA_ROOT/Scannet++"
```

### [Hypersim](https://github.com/apple-aiml-research/ml-hypersim)

Place the [camera metadata](https://github.com/apple-aiml-research/ml-hypersim/blob/main/contrib/mikeroberts3000/metadata_camera_parameters.csv) at the input root as `metadata_camera_parameters.csv`.

```bash
python -m datasets_preprocess.preprocess_hypersim \
  --input-dir /path/to/hypersim \
  --scene-list /path/to/hypersim_train_scenes.txt \
  --output-dir "$UNIT_DATA_ROOT/processed_Hypersim"
```

### [OmniObject3D](https://github.com/omniobject3d/OmniObject3D#dataset-format)

Save [CUT3R's scale calibration](https://github.com/CUT3R/CUT3R/issues/49#issuecomment-2827427179) as `scale.json`.

```bash
python -m datasets_preprocess.preprocess_omniobject3d \
  --input-dir /path/to/blender_renders \
  --scale-file /path/to/scale.json \
  --output-dir "$UNIT_DATA_ROOT/processed_omniobject3d"
```

### [MVS-Synth](https://phuang17.github.io/DeepMVS/mvs-synth.html)

```bash
python -m datasets_preprocess.preprocess_mvs_synth \
  --input-dir /path/to/GTAV_720 \
  --output-dir "$UNIT_DATA_ROOT/processed_MVS_Synth"
```

### [Spring](https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-3376)

Use the left-camera training data.

```bash
python -m datasets_preprocess.preprocess_spring \
  --input-dir /path/to/spring/train \
  --output-dir "$UNIT_DATA_ROOT/processed_spring"
```

### [ScanNet](https://github.com/ScanNet/ScanNet)

Export the `.sens` files with the [official reader](https://github.com/ScanNet/ScanNet/tree/master/SensReader/python).

```bash
python -m datasets_preprocess.preprocess_scannet \
  --input-dir /path/to/exported_scannet \
  --output-dir "$UNIT_DATA_ROOT/processed_Scannet"
```

### [Matterport3D](https://github.com/niessner/Matterport/blob/master/data_organization.md)

```bash
python -m datasets_preprocess.preprocess_mp3d \
  --input-dir /path/to/matterport3d/v1/scans \
  --scene-list /path/to/matterport_train_scenes.txt \
  --output-dir "$UNIT_DATA_ROOT/processed_mp3d"
```

### [UnrealStereo4K](https://github.com/fabiotosi92/SMD-Nets#unrealstereo4k)

Use the original PNG release with camera extrinsics.

```bash
python -m datasets_preprocess.preprocess_unreal4k \
  --input-dir /path/to/UnrealStereo4K \
  --output-dir "$UNIT_DATA_ROOT/processed_UnrealStereo4K"
```

### [Parallel Domain 4D](https://gcd.cs.columbia.edu/#datasets)

Use only training scenes from the [official split](https://github.com/basilevh/gcd/blob/main/eval/list/pardom_datasplit.json).

```bash
python -m datasets_preprocess.preprocess_paralleldomain4d \
  --input-dir /path/to/paralleldomain4d_scenes \
  --output-dir "$UNIT_DATA_ROOT/processed_ParallelDomain-4D"
```

### [GTA-SfM](https://github.com/HKUST-Aerial-Robotics/Flow-Motion-Depth/tree/master/extracted_dataset)

```bash
python -m datasets_preprocess.preprocess_gta_sfm \
  --input-dir /path/to/gta_sfm/train \
  --output-dir "$UNIT_DATA_ROOT/processed_gta_sfm"
```

### [MatrixCity](https://github.com/city-super/MatrixCity#data-structure)

Use raw RGB-D blocks; normalized pose exports use a different scale.

```bash
python -m datasets_preprocess.preprocess_matrixcity \
  --input-dir /path/to/MatrixCity \
  --output-dir "$UNIT_DATA_ROOT/processed_matrixcity"
```

### [HuMMan](https://github.com/MotrixLab/humman_toolbox/tree/main/humman_point)

Requires `ffmpeg`.

```bash
python -m datasets_preprocess.preprocess_humman \
  --input-dir /path/to/HuMMan-Point \
  --output-dir "$UNIT_DATA_ROOT/processed_humman"
```

### [Mid-Air](https://midair.ulg.ac.be/download.html)

```bash
python -m datasets_preprocess.preprocess_midair \
  --input-dir /path/to/MidAir \
  --output-dir "$UNIT_DATA_ROOT/processed_midair"
```

## Acknowledgements

We thank [CUT3R](https://github.com/CUT3R/CUT3R) for most of the preprocessing scripts and dataset preparation instructions.
