# Copyright 2022 S-Lab.
# Licensed under S-Lab License 1.0; see licenses/HuMMan-SLab.txt.
# Adapted from the HuMMan toolbox.

"""Align HuMMan-Point Kinect RGB, depth and foreground masks.

Output is <scene>/<camera>/{img,depth,mask} plus camera.json; PNG depth
is in millimeters and camera R/T remain world-to-camera.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from datasets_preprocess.common import prepare_output


CAMERAS = tuple(f"kinect_{index:03d}" for index in range(10))


def pack_T_w2c(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = np.asarray(t, dtype=np.float32).reshape(3)
    return T


def crop_to_aspect_centered_by_principal_point(
    img: np.ndarray, K: np.ndarray, target_aspect: float
):
    """Crop RGB to W/H around its principal point and shift K by the crop offset."""
    H, W = img.shape[:2]
    K = K.astype(np.float32).copy()
    cx, cy = float(K[0, 2]), float(K[1, 2])

    cur_aspect = W / H
    if abs(cur_aspect - target_aspect) < 1e-6:
        return img, K

    if cur_aspect > target_aspect:
        W_new = int(round(H * target_aspect))
        x0 = int(round(cx - W_new / 2))
        x1 = x0 + W_new
        y0, y1 = 0, H
    else:
        H_new = int(round(W / target_aspect))
        y0 = int(round(cy - H_new / 2))
        y1 = y0 + H_new
        x0, x1 = 0, W

    x0 = max(0, min(x0, W - 2))
    y0 = max(0, min(y0, H - 2))
    x1 = max(x0 + 1, min(x1, W))
    y1 = max(y0 + 1, min(y1, H))

    img2 = img[y0:y1, x0:x1].copy()
    K[0, 2] -= float(x0)
    K[1, 2] -= float(y0)
    return img2, K


def make_resize_and_pad_transform(
    H: int, W: int, max_side: int = 518, pad_to_multiple: int = 1
):
    """Compute aspect-preserving resize and optional centered padding."""
    s = float(max_side) / float(max(H, W))
    newW = int(round(W * s))
    newH = int(round(H * s))

    def round_up(x, m):
        return int(math.ceil(x / m) * m)

    outW = round_up(newW, pad_to_multiple)
    outH = round_up(newH, pad_to_multiple)

    pad_left = (outW - newW) // 2
    pad_right = outW - newW - pad_left
    pad_top = (outH - newH) // 2
    pad_bottom = outH - newH - pad_top

    return outH, outW, s, pad_top, pad_left, pad_bottom, pad_right, newH, newW


def scale_and_pad_K(K: np.ndarray, s: float, pad_left: int, pad_top: int) -> np.ndarray:
    """Apply the RGB resize and padding to its pinhole intrinsics."""
    K2 = K.astype(np.float32).copy()
    K2[0, 0] *= s
    K2[1, 1] *= s
    K2[0, 2] = K2[0, 2] * s + float(pad_left)
    K2[1, 2] = K2[1, 2] * s + float(pad_top)
    return K2


def resize_and_pad_rgb(
    img: np.ndarray,
    outH: int,
    outW: int,
    s: float,
    pad_top: int,
    pad_left: int,
    pad_bottom: int,
    pad_right: int,
) -> np.ndarray:
    H, W = img.shape[:2]
    newW = int(round(W * s))
    newH = int(round(H * s))
    img_rs = cv2.resize(img, (newW, newH), interpolation=cv2.INTER_LINEAR)
    img_pad = cv2.copyMakeBorder(
        img_rs,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )
    return img_pad


def warp_depth_and_human_mask_to_target(
    depth_src: np.ndarray,  # HxW, Z-depth meters, DEPTH camera
    human_mask_src: np.ndarray,  # HxW, bool or 0/255, DEPTH camera grid
    K_src: np.ndarray,
    T_w2c_src: np.ndarray,
    K_tgt: np.ndarray,
    T_w2c_tgt: np.ndarray,
    out_hw: tuple,  # (Ht,Wt) target grid
    znear: float = 0.05,
    zfar: float = 10.0,
    invalid_val: float = 0.0,
):
    """Reproject metric camera-z depth and masks; use nearest-Z depth and independent mask OR splats."""
    if depth_src.ndim != 2:
        raise ValueError(f"HuMMan depth must be HxW, got {depth_src.shape}")
    if human_mask_src.shape != depth_src.shape:
        raise ValueError(
            f"HuMMan depth/mask shapes disagree: {depth_src.shape}, {human_mask_src.shape}"
        )

    Ht, Wt = int(out_hw[0]), int(out_hw[1])
    depth = depth_src.astype(np.float32)
    human = human_mask_src != 0

    m = np.isfinite(depth) & (depth > znear) & (depth < zfar)
    if not np.any(m):
        return (
            np.full((Ht, Wt), invalid_val, dtype=np.float32),
            np.zeros((Ht, Wt), dtype=bool),
        )

    v, u = np.where(m)
    z = depth[v, u]

    fx, fy = float(K_src[0, 0]), float(K_src[1, 1])
    cx, cy = float(K_src[0, 2]), float(K_src[1, 2])

    x = (u.astype(np.float32) - cx) * z / fx
    y = (v.astype(np.float32) - cy) * z / fy

    ones = np.ones_like(z, dtype=np.float32)
    X_src = np.stack([x, y, z, ones], axis=1)  # (N,4)

    T_c2w_src = np.linalg.inv(T_w2c_src).astype(np.float32)
    X_w = (T_c2w_src @ X_src.T).T
    X_tgt = (T_w2c_tgt.astype(np.float32) @ X_w.T).T

    Xt, Yt, Zt = X_tgt[:, 0], X_tgt[:, 1], X_tgt[:, 2]
    ok = np.isfinite(Zt) & (Zt > znear) & (Zt < zfar)
    if not np.any(ok):
        return (
            np.full((Ht, Wt), invalid_val, dtype=np.float32),
            np.zeros((Ht, Wt), dtype=bool),
        )

    Xt = Xt[ok]
    Yt = Yt[ok]
    Zt = Zt[ok]
    u = u[ok]
    v = v[ok]
    human_flag = human[v, u]  # whether each 3D point is human

    fx2, fy2 = float(K_tgt[0, 0]), float(K_tgt[1, 1])
    cx2, cy2 = float(K_tgt[0, 2]), float(K_tgt[1, 2])

    u2 = fx2 * (Xt / Zt) + cx2
    v2 = fy2 * (Yt / Zt) + cy2

    ui = np.round(u2).astype(np.int32)
    vi = np.round(v2).astype(np.int32)

    inb = (ui >= 0) & (ui < Wt) & (vi >= 0) & (vi < Ht)
    ui = ui[inb]
    vi = vi[inb]
    zbuf = Zt[inb].astype(np.float32)
    human_flag = human_flag[inb]

    depth_tgt = np.full((Ht, Wt), np.inf, dtype=np.float32)
    np.minimum.at(depth_tgt, (vi, ui), zbuf)
    valid = np.isfinite(depth_tgt) & (depth_tgt < np.inf)
    depth_tgt = np.where(valid, depth_tgt, np.float32(invalid_val)).astype(np.float32)

    human_tgt = np.zeros((Ht, Wt), dtype=bool)
    if np.any(human_flag):
        human_tgt[vi[human_flag], ui[human_flag]] = True

    return depth_tgt, human_tgt


def align_kinect_rgbd(
    rgb: np.ndarray,
    depth: np.ndarray,
    human_mask: np.ndarray,
    K_rgb: np.ndarray,
    R_rgb: np.ndarray,
    t_rgb: np.ndarray,
    K_dep: np.ndarray,
    R_dep: np.ndarray,
    t_dep: np.ndarray,
    max_side: int = 518,
    pad_to_multiple: int = 1,
    crop_rgb_to_depth_aspect: bool = True,
    znear: float = 0.05,
    zfar: float = 10.0,
):
    """Align RGB/depth/mask to the RGB camera, preserving its world-to-camera pose."""
    H_d, W_d = depth.shape
    depth_aspect = float(W_d) / float(H_d)

    K_rgb2 = K_rgb.astype(np.float32).copy()
    rgb2 = rgb
    if crop_rgb_to_depth_aspect:
        rgb2, K_rgb2 = crop_to_aspect_centered_by_principal_point(
            rgb2, K_rgb2, depth_aspect
        )

    H0, W0 = rgb2.shape[:2]
    outH, outW, s, pad_top, pad_left, pad_bottom, pad_right, _, _ = (
        make_resize_and_pad_transform(
            H0, W0, max_side=max_side, pad_to_multiple=pad_to_multiple
        )
    )

    rgb_aligned = resize_and_pad_rgb(
        rgb2, outH, outW, s, pad_top, pad_left, pad_bottom, pad_right
    )
    K_aligned = scale_and_pad_K(K_rgb2, s, pad_left, pad_top)

    R_aligned = R_rgb.astype(np.float32).copy()
    t_aligned = np.asarray(t_rgb, dtype=np.float32).reshape(3).copy()
    T_w2c_aligned = pack_T_w2c(R_aligned, t_aligned)

    T_w2c_dep = pack_T_w2c(R_dep, t_dep)
    depth_aligned, human_aligned = warp_depth_and_human_mask_to_target(
        depth_src=depth,
        human_mask_src=human_mask,
        K_src=K_dep,
        T_w2c_src=T_w2c_dep,
        K_tgt=K_aligned,
        T_w2c_tgt=T_w2c_aligned,
        out_hw=(outH, outW),
        znear=znear,
        zfar=zfar,
        invalid_val=0.0,
    )

    return rgb_aligned, depth_aligned, human_aligned, K_aligned, R_aligned, t_aligned


def read_frame_indices(folder: Path) -> set[int]:
    """Return the zero-based raw depth/mask frame indices."""
    if not folder.is_dir():
        raise FileNotFoundError(f"HuMMan frame directory not found: {folder}")
    return {int(path.stem) for path in folder.glob("*.png") if path.stem.isdigit()}


def process_scene(scene: Path, output: Path) -> str:
    with (scene / "cameras.json").open() as handle:
        cameras = json.load(handle)
    indices = None
    for camera in CAMERAS:
        video = scene / "kinect_color" / f"{camera}.mp4"
        if not video.is_file():
            raise FileNotFoundError(f"HuMMan color video not found: {video}")
        complete = read_frame_indices(scene / "kinect_depth" / camera)
        complete &= read_frame_indices(scene / "kinect_mask" / camera)
        indices = complete if indices is None else indices & complete
    if not indices:
        raise ValueError(f"No depth/mask frame indices shared by all Kinect views in {scene}")

    # One common frame list keeps random camera selection in the loader valid.
    indices = sorted(indices)
    frame_names = [f"{index + 1:06d}" for index in indices]
    scene_output = output / scene.name
    scene_output.mkdir()
    for camera in CAMERAS:
        color = cameras[f"kinect_color_{camera[-3:]}"]
        depth_camera = cameras[f"kinect_depth_{camera[-3:]}"]
        target = scene_output / camera
        for folder in ("img", "depth", "mask"):
            (target / folder).mkdir(parents=True)
        K_rgb = np.array(color["K"]).reshape(3, 3).astype(np.float32)
        R_rgb = np.array(color["R"]).reshape(3, 3).astype(np.float32)
        t_rgb = np.array(color["T"]).reshape(3).astype(np.float32)
        K_depth = np.array(depth_camera["K"]).reshape(3, 3).astype(np.float32)
        R_depth = np.array(depth_camera["R"]).reshape(3, 3).astype(np.float32)
        t_depth = np.array(depth_camera["T"]).reshape(3).astype(np.float32)
        # Only this run's cache is removed; the raw video directory is read-only.
        with TemporaryDirectory(prefix=".frames-", dir=scene_output) as temporary:
            temporary = Path(temporary)
            subprocess.run([
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", str(scene / "kinect_color" / f"{camera}.mp4"),
                str(temporary / "%06d.png"),
            ], check=True)
            for raw_index, name in zip(indices, frame_names):
                rgb_path = temporary / f"{name}.png"
                depth_path = scene / "kinect_depth" / camera / f"{raw_index:06d}.png"
                mask_path = scene / "kinect_mask" / camera / f"{raw_index:06d}.png"
                bgr = cv2.imread(str(rgb_path))
                depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if bgr is None or depth is None or mask is None:
                    raise ValueError(f"Could not read aligned input triplet for {scene.name}/{camera}/{name}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                aligned = align_kinect_rgbd(
                    rgb, depth / 1000.0, mask,
                    K_rgb, R_rgb, t_rgb, K_depth, R_depth, t_depth,
                    max_side=518, pad_to_multiple=1,
                    crop_rgb_to_depth_aspect=True, znear=0.1, zfar=5.0,
                )
                rgb_out, depth_out, mask_out, K, R, t = aligned
                if raw_index == indices[0]:
                    (target / "camera.json").write_text(json.dumps({
                        "K": K.tolist(), "R": R.tolist(), "T": t.tolist(),
                    }, indent=2))
                images = {
                    target / "img" / f"{name}.png": cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR),
                    target / "depth" / f"{name}.png": (depth_out * 1000).astype(np.uint16),
                    target / "mask" / f"{name}.png": mask_out.astype(np.uint8) * 255,
                }
                for path, image in images.items():
                    if not cv2.imwrite(str(path), image):
                        raise OSError(f"Could not save HuMMan output: {path}")
    (scene_output / "scenes.json").write_text(json.dumps({
        "image_names": frame_names, "num_images": len(frame_names),
    }))
    return scene.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Extracted HuMMan-Point root")
    parser.add_argument("--output-dir", type=Path, required=True, help="New processed_humman root")
    parser.add_argument("--workers", type=int, default=1, help="Scenes processed concurrently (default: 1)")
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if shutil.which("ffmpeg") is None:
        parser.error("ffmpeg must be installed and available on PATH")
    if not args.input_dir.is_dir():
        parser.error(f"HuMMan-Point directory not found: {args.input_dir}")
    scenes = sorted(path for path in args.input_dir.iterdir() if path.is_dir())
    if not scenes:
        parser.error(f"No HuMMan scenes found in {args.input_dir}")
    for scene in scenes:
        if not (scene / "cameras.json").is_file():
            parser.error(f"Camera metadata not found: {scene / 'cameras.json'}")
    output = prepare_output(args.input_dir, args.output_dir)
    if args.workers == 1:
        names = [process_scene(scene, output) for scene in scenes]
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            names = list(pool.map(lambda scene: process_scene(scene, output), scenes))
    (output / "sequence_list.txt").write_text("\n".join(names) + "\n")
    print(f"Prepared {len(names)} HuMMan scenes in {output}")


if __name__ == "__main__":
    main()
