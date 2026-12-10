# Licensed under the license in the root directory of this source tree.

"""Export a GTA-SfM HDF5 split without changing its geometry.

Output is <split>/<sequence>/{img,depth,cam}; depth is metric camera-z
and camera dictionaries contain K and camera-to-world pose.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np

from datasets_preprocess.common import prepare_output


def export_sequence(path: Path, output: Path) -> str:
    """Keep metric depth, K, and camera-to-world poses exactly as stored in HDF5."""
    sequence = output / path.stem
    for folder in ("img", "depth", "cam"):
        (sequence / folder).mkdir(parents=True)
    frame_names = []
    skipped_frames = 0
    with h5py.File(path, "r") as records:
        indices = sorted(int(key[6:]) for key in records if key.startswith("image_") and key[6:].isdigit())
        for index in indices:
            keys = (f"image_{index}", f"depth_{index}", f"K_{index}", f"pose_{index}")
            if not all(key in records for key in keys):
                skipped_frames += 1
                continue
            image = cv2.imdecode(records[keys[0]][:], cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode frame {index} in {path}")
            name = f"{index:06d}"
            if not cv2.imwrite(str(sequence / "img" / f"{name}.png"), image):
                raise OSError(f"Could not save RGB frame {name} from {path}")
            np.save(sequence / "depth" / f"{name}.npy", np.array(records[keys[1]][:]))
            # The loader reads the original dictionary format, including C2W pose.
            np.save(sequence / "cam" / f"{name}.npy", {
                "K": np.array(records[keys[2]][:]),
                "pose": np.array(records[keys[3]][:]),
            }, allow_pickle=True)
            frame_names.append(name)
    if not frame_names:
        raise ValueError(f"No complete RGB/depth/camera records in {path}")
    if skipped_frames:
        print(f"Skipped {skipped_frames} incomplete GTA-SfM frame records in {path}")
    return path.stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory of HDF5 files for one split")
    parser.add_argument("--output-dir", type=Path, required=True, help="New processed_gta_sfm root")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    args = parser.parse_args()
    args.input_dir = args.input_dir.expanduser().resolve()
    files = sorted(args.input_dir.glob("*.hdf5")) + sorted(args.input_dir.glob("*.h5"))
    if not files:
        parser.error(f"No HDF5 sequences found in {args.input_dir}")
    if len({path.stem for path in files}) != len(files):
        parser.error("HDF5 sequence names must be unique across .h5 and .hdf5 files")
    output = prepare_output(args.input_dir, args.output_dir)
    split_output = output / args.split
    split_output.mkdir()
    sequences = [f"{args.split}/{export_sequence(path, split_output)}" for path in files]
    (output / "sequence_list.txt").write_text("\n".join(sequences) + "\n")
    print(f"Prepared {len(sequences)} GTA-SfM sequences in {output}")


if __name__ == "__main__":
    main()
