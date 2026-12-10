# Adapted from CUT3R dataset preprocessing; see licenses/CUT3R.txt.

# Source: https://github.com/CUT3R/CUT3R/blob/main/datasets_preprocess/preprocess_unreal4k.py

"""Convert UnrealStereo4K stereo disparity and calibration.

Output is <scene>/<camera>/*_{rgb.png,depth.npy} and per-frame camera NPZs.
Depth is camera-z in meters; camera NPZs store OpenCV world-to-camera
extrinsics with the source world-axis conversion already applied.
Use the original PNG release; UnrealStereo4K-Q does not include camera poses.
"""

import argparse
import os
import os.path as osp
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from datasets_preprocess.common import prepare_output
from datasets_preprocess.utils import cropping
from datasets_preprocess.utils.geometry import unreal_to_opencv_extrinsics

def parse_extrinsics(file_path):
    """Read K and invert the source 3×4 extrinsic to a homogeneous camera-to-world pose."""
    with open(file_path, "r") as file:
        lines = file.readlines()

        if len(lines) < 2:
            raise ValueError(f"Expected intrinsics and extrinsics lines: {file_path}")
        intrinsics_data = list(map(float, lines[0].strip().split()))
        if len(intrinsics_data) != 9:
            raise ValueError(f"Expected nine intrinsic values: {file_path}")
        intrinsics_matrix = np.array(intrinsics_data).reshape(3, 3)

        cam2world = np.eye(4)
        pose_data = list(map(float, lines[1].strip().split()))
        if len(pose_data) != 12:
            raise ValueError(f"Expected twelve extrinsic values: {file_path}")
        pose_matrix = np.array(pose_data).reshape(3, 4)
        cam2world[:3] = pose_matrix
        cam2world = np.linalg.inv(cam2world)

        return intrinsics_matrix, cam2world

def process_dataset(rootdir, outdir, envs):
    frame_count = 0
    for env in tqdm(envs):
        subscenes = ["0", "1"]
        for subscene in tqdm(subscenes):
            frame_dir = osp.join(rootdir, env)
            rgb_dir = osp.join(frame_dir, f"Image{subscene}")
            disp_dir = osp.join(frame_dir, f"Disp{subscene}")

            frame_num = len([name for name in os.listdir(rgb_dir) if name.endswith(".png")])
            if frame_num == 0:
                raise ValueError(f"No UnrealStereo4K RGB frames in {rgb_dir}")
            os.makedirs(osp.join(outdir, env, subscene), exist_ok=True)
            for i in tqdm(range(frame_num)):
                rgb_path = osp.join(rgb_dir, f"{i:05d}.png")
                out_rgb_path = osp.join(outdir, env, subscene, f"{i:05d}_rgb.png")
                disp_path = osp.join(disp_dir, f"{i:05d}.npy")
                out_depth_path = osp.join(outdir, env, subscene, f"{i:05d}_depth.npy")
                out_cam_path = osp.join(outdir, env, subscene, f"{i:05d}.npz")
                ext_path0 = osp.join(frame_dir, f"Extrinsics0", f"{i:05d}.txt")
                ext_path1 = osp.join(frame_dir, f"Extrinsics1", f"{i:05d}.txt")
                K0, c2w0 = parse_extrinsics(ext_path0)
                K1, c2w1 = parse_extrinsics(ext_path1)
                if subscene == "0":
                    K = K0
                    c2w = c2w0
                else:
                    K = K1
                    c2w = c2w1

                img = Image.open(rgb_path).convert("RGB")
                disp = np.load(disp_path).astype(np.float32)
                baseline = (np.linalg.inv(c2w0) @ c2w1)[0, 3]
                depth = baseline * K[0, 0] / disp

                image, depthmap, camera_intrinsics = cropping.rescale_image_depthmap(
                    img, depth, K, output_resolution=(640, 360)
                )

                image.save(out_rgb_path)
                np.save(out_depth_path, depthmap)
                # Export the training coordinate convention once, before data loading.
                extrinsics = unreal_to_opencv_extrinsics(c2w)
                np.savez(
                    out_cam_path, intrinsics=camera_intrinsics, extrinsics=extrinsics
                )
                frame_count += 1
    return frame_count

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Original PNG release with Image0/1, Disp0/1 and Extrinsics0/1.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    scenes = sorted(path.name for path in args.input_dir.iterdir() if path.is_dir())
    if not scenes:
        raise ValueError(f"No UnrealStereo4K scenes in {args.input_dir}")
    for scene in scenes:
        for folder in ["Image0", "Image1", "Disp0", "Disp1", "Extrinsics0", "Extrinsics1"]:
            source = args.input_dir / scene / folder
            if not source.is_dir():
                raise FileNotFoundError(
                    f"UnrealStereo4K input directory not found: {source}. "
                    "Use the original PNG release with calibration; UnrealStereo4K-Q omits camera extrinsics."
                )
    output = prepare_output(args.input_dir, args.output_dir)
    frame_count = process_dataset(str(args.input_dir), str(output), scenes)
    print(f"Prepared {len(scenes)} UnrealStereo4K scenes ({frame_count} frames) in {output}")


if __name__ == "__main__":
    main()
