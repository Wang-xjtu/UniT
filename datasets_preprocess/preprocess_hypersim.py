# Adapted from CUT3R dataset preprocessing; see licenses/CUT3R.txt.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_hypersim.py

"""Prepare Hypersim tone-mapped RGB and metric camera-z depth.

Output is <scene>/<camera>/*_{rgb.png,depth.npy,cam.npz}; camera files
contain intrinsics and OpenCV camera-to-world poses.
"""

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from datasets_preprocess.common import prepare_output

def opengl_to_intrinsics(proj_matrix, width_pixels, height_pixels):
    K00 = proj_matrix[0, 0] * width_pixels / 2.0
    K01 = -proj_matrix[0, 1] * width_pixels / 2.0
    K02 = (1.0 - proj_matrix[0, 2]) * width_pixels / 2.0
    K11 = proj_matrix[1, 1] * height_pixels / 2.0
    K12 = (1.0 + proj_matrix[1, 2]) * height_pixels / 2.0
    return np.array([[K00, K01, K02], [0.0, K11, K12], [0.0, 0.0, 1.0]])

def process_scene(args):
    rootdir, outdir, scene_name = args
    scene_outdir = os.path.join(outdir, scene_name)
    os.makedirs(scene_outdir, exist_ok=True)
    seq_dir = os.path.join(rootdir, scene_name)
    seq_detail_dir = os.path.join(seq_dir, "_detail")
    seq_images_dir = os.path.join(seq_dir, "images")

    all_metafile = os.path.join(rootdir, "metadata_camera_parameters.csv")
    df_camera_parameters = pd.read_csv(all_metafile, index_col="scene_name")
    df_ = df_camera_parameters.loc[scene_name]

    width_pixels = int(df_["settings_output_img_width"])
    height_pixels = int(df_["settings_output_img_height"])

    M_proj = np.array(
        [
            [df_["M_proj_00"], df_["M_proj_01"], df_["M_proj_02"], df_["M_proj_03"]],
            [df_["M_proj_10"], df_["M_proj_11"], df_["M_proj_12"], df_["M_proj_13"]],
            [df_["M_proj_20"], df_["M_proj_21"], df_["M_proj_22"], df_["M_proj_23"]],
            [df_["M_proj_30"], df_["M_proj_31"], df_["M_proj_32"], df_["M_proj_33"]],
        ]
    )

    camera_intrinsics = opengl_to_intrinsics(
        M_proj, width_pixels, height_pixels
    ).astype(np.float32)
    if camera_intrinsics[0, 1] != 0:
        raise ValueError(f"Unsupported nonzero camera skew for Hypersim scene {scene_name}")

    scene_metadata_path = os.path.join(seq_detail_dir, "metadata_scene.csv")
    scene_metadata = pd.read_csv(scene_metadata_path, index_col="parameter_name")
    if "meters_per_asset_unit" not in scene_metadata.index:
        raise ValueError(f"Missing Hypersim meters_per_asset_unit in {scene_metadata_path}")
    # Read the official scale parameter by name, independent of CSV row order.
    worldscale = (
        scene_metadata.loc["meters_per_asset_unit"]
        .to_numpy()
        .flatten()[0]
        .astype(np.float32)
    )
    camera_ids = (
        pd.read_csv(
            os.path.join(seq_detail_dir, "metadata_cameras.csv"),
            header=None,
            skiprows=1,
        )
        .to_numpy()
        .flatten()
    )

    gamma = 1.0 / 2.2  # Standard gamma correction exponent.
    inv_gamma = 1.0 / gamma
    percentile = 90  # Desired percentile brightness in the unmodified image.
    brightness_nth_percentile_desired = 0.8  # Desired brightness after scaling.

    if len(camera_ids) == 0:
        raise ValueError(f"No Hypersim cameras listed in {seq_detail_dir}")
    written_total = 0
    for camera_id in camera_ids:
        subscene_dir = os.path.join(scene_outdir, f"{camera_id}")
        os.makedirs(subscene_dir, exist_ok=True)
        camera_dir = os.path.join(seq_detail_dir, camera_id)
        if not os.path.exists(camera_dir):
            raise FileNotFoundError(f"Hypersim camera directory not found: {camera_dir}")
        color_dir = os.path.join(seq_images_dir, f"scene_{camera_id}_final_hdf5")
        geometry_dir = os.path.join(seq_images_dir, f"scene_{camera_id}_geometry_hdf5")
        if not (os.path.exists(color_dir) and os.path.exists(geometry_dir)):
            raise FileNotFoundError(f"Hypersim RGB/geometry directory missing: {color_dir}, {geometry_dir}")

        camera_positions_hdf5_file = os.path.join(
            camera_dir, "camera_keyframe_positions.hdf5"
        )
        camera_orientations_hdf5_file = os.path.join(
            camera_dir, "camera_keyframe_orientations.hdf5"
        )

        with h5py.File(camera_positions_hdf5_file, "r") as f:
            camera_positions = f["dataset"][:]
        with h5py.File(camera_orientations_hdf5_file, "r") as f:
            camera_orientations = f["dataset"][:]

        if len(camera_positions) != len(camera_orientations):
            raise ValueError(
                f"Hypersim pose counts disagree in {camera_dir}: "
                f"{len(camera_positions)} positions, {len(camera_orientations)} orientations"
            )

        rgbs = sorted([f for f in os.listdir(color_dir) if f.endswith(".color.hdf5")])
        depths = sorted(
            [f for f in os.listdir(geometry_dir) if f.endswith(".depth_meters.hdf5")]
        )
        if len(rgbs) != len(depths):
            raise ValueError(
                f"Hypersim RGB/depth counts disagree in {camera_dir}: "
                f"{len(rgbs)} RGB frames, {len(depths)} depth frames"
            )
        if not rgbs:
            raise ValueError(f"No Hypersim RGB/depth frames in {color_dir}")
        written_frames = 0
        exist_frame_ids = [int(f.split(".")[1]) for f in rgbs]
        if max(exist_frame_ids) >= len(camera_positions) or min(exist_frame_ids) < 0:
            raise ValueError(f"Hypersim frame index exceeds the available poses in {camera_dir}")
        valid_camera_positions = camera_positions[exist_frame_ids]
        valid_camera_orientations = camera_orientations[exist_frame_ids]

        for i, (rgb, depth) in enumerate(tqdm(zip(rgbs, depths), total=len(rgbs))):
            frame_id = int(rgb.split(".")[1])
            if frame_id != int(depth.split(".")[1]):
                raise ValueError(f"Hypersim RGB/depth frame IDs disagree in {camera_dir}: {rgb}, {depth}")
            render_entity = os.path.join(
                geometry_dir,
                depth.replace("depth_meters.hdf5", "render_entity_id.hdf5"),
            )
            with h5py.File(os.path.join(color_dir, rgb), "r") as f:
                color = f["dataset"][:]
            with h5py.File(os.path.join(geometry_dir, depth), "r") as f:
                distance = f["dataset"][:]
            R_cam2world = valid_camera_orientations[i]
            R_cam2world = R_cam2world @ np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
            t_cam2world = valid_camera_positions[i] * worldscale
            T_cam2world = np.eye(4)
            T_cam2world[:3, :3] = R_cam2world
            T_cam2world[:3, 3] = t_cam2world

            if not np.isfinite(T_cam2world).all():
                print(f"Skipping non-finite Hypersim pose: {camera_dir}, frame {frame_id}")
                continue

            focal = (camera_intrinsics[0, 0] + camera_intrinsics[1, 1]) / 2.0
            ImageplaneX = (
                np.linspace(
                    (-0.5 * width_pixels) + 0.5,
                    (0.5 * width_pixels) - 0.5,
                    width_pixels,
                )
                .reshape(1, width_pixels)
                .repeat(height_pixels, 0)
                .astype(np.float32)[:, :, None]
            )
            ImageplaneY = (
                np.linspace(
                    (-0.5 * height_pixels) + 0.5,
                    (0.5 * height_pixels) - 0.5,
                    height_pixels,
                )
                .reshape(height_pixels, 1)
                .repeat(width_pixels, 1)
                .astype(np.float32)[:, :, None]
            )
            ImageplaneZ = np.full([height_pixels, width_pixels, 1], focal, np.float32)
            Imageplane = np.concatenate([ImageplaneX, ImageplaneY, ImageplaneZ], axis=2)

            # Hypersim stores radial distance; the loader expects camera-z depth.
            depth = distance / np.linalg.norm(Imageplane, axis=2) * focal

            with h5py.File(render_entity, "r") as f:
                render_entity_id = f["dataset"][:].astype(np.int32)
            if not (render_entity_id != 0).all():
                raise ValueError(f"Unexpected zero entity ID in Hypersim render data: {render_entity}")
            valid_mask = render_entity_id != -1

            if np.sum(valid_mask) == 0:
                scale = 1.0  # If there are no valid pixels, set scale to 1.0.
            else:
                brightness = (
                    0.3 * color[:, :, 0] + 0.59 * color[:, :, 1] + 0.11 * color[:, :, 2]
                )
                brightness_valid = brightness[valid_mask]
                eps = 0.0001  # Avoid division by zero.
                brightness_nth_percentile_current = np.percentile(
                    brightness_valid, percentile
                )
                if brightness_nth_percentile_current < eps:
                    scale = 0.0
                else:
                    scale = (
                        np.power(brightness_nth_percentile_desired, inv_gamma)
                        / brightness_nth_percentile_current
                    )

            color = np.power(np.maximum(scale * color, 0), gamma)
            color = np.clip(color, 0.0, 1.0)

            out_rgb_path = os.path.join(subscene_dir, f"{frame_id:06d}_rgb.png")
            Image.fromarray((color * 255).astype(np.uint8)).save(out_rgb_path)
            out_depth_path = os.path.join(subscene_dir, f"{frame_id:06d}_depth.npy")
            np.save(out_depth_path, depth.astype(np.float32))
            out_cam_path = os.path.join(subscene_dir, f"{frame_id:06d}_cam.npz")
            np.savez(
                out_cam_path,
                intrinsics=camera_intrinsics,
                pose=T_cam2world.astype(np.float32),
            )
            written_frames += 1
        if written_frames == 0:
            raise ValueError(f"No frames with valid camera poses in {camera_dir}")
        written_total += written_frames
    return written_total

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Scene folders and metadata_camera_parameters.csv.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scene-list", type=Path, help="Optional official training scene names, one per line.")
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    if not (args.input_dir / "metadata_camera_parameters.csv").is_file():
        raise FileNotFoundError("Hypersim requires metadata_camera_parameters.csv in --input-dir")
    scenes = sorted(p.name for p in args.input_dir.iterdir() if p.is_dir() and (p / "_detail").is_dir())
    if args.scene_list is not None:
        scene_list = args.scene_list.expanduser().resolve()
        selected = {line.strip() for line in scene_list.read_text().splitlines() if line.strip()}
        missing = selected - set(scenes)
        if missing:
            raise ValueError(f"Training scenes not found: {sorted(missing)}")
        scenes = [scene for scene in scenes if scene in selected]
    if not scenes:
        raise ValueError("No Hypersim scenes selected")
    output = prepare_output(args.input_dir, args.output_dir)
    frame_count = 0
    for scene in tqdm(scenes, desc="Scenes"):
        frame_count += process_scene((str(args.input_dir), str(output), scene))
    print(f"Prepared {len(scenes)} Hypersim scenes ({frame_count} frames) in {output}")


if __name__ == "__main__":
    main()
