#!/usr/bin/env python3
# dump_first_episode.py
import argparse, os, json
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import imageio.v2 as imageio   # requires imageio-ffmpeg installed

def save_txt(path: Path, arr, fmt="%.6f"):
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(arr)
    if a.dtype == np.bool_:
        fmt = "%d"
        a = a.astype(np.int32)
    np.savetxt(path, a, fmt=fmt)

def save_lang_txt(path: Path, seq):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for i, s in enumerate(seq):
            if isinstance(s, (bytes, np.bytes_)):
                s = s.decode("utf-8", errors="ignore")
            f.write(f"{i}\t{s}\n")

def write_mp4(frames, out_path: Path, fps: int):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(out_path), fps=fps) as w:
        for fr in frames:
            # Expect (H,W,3) uint8 RGB
            w.append_data(fr)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="utaustin_mutex_rlds")
    ap.add_argument("--split", default="train")
    ap.add_argument("--data_dir", default=os.environ.get("TFDS_DATA_DIR", str(Path.home()/ "tensorflow_datasets")))
    ap.add_argument("--out_dir", default="./episode_0_dump")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load the episodes dataset (top-level examples = episodes)
    ds = tfds.load(args.dataset, split=args.split, shuffle_files=False,
                   data_dir=args.data_dir)  # tfds.load docs show data_dir/with_info. :contentReference[oaicite:2]{index=2}

    # Take the first episode
    ep = next(iter(ds.take(1)))
    steps = ep['steps']  # nested tf.data.Dataset of steps (RLDS format). :contentReference[oaicite:3]{index=3}

    # Episode metadata
    meta = {}
    if "episode_metadata" in ep:
        m = ep["episode_metadata"]
        # Convert to numpy/python scalars
        # episode metadata -> plain Python types
        def _to_py(x):
            # Tensors / EagerTensors
            if hasattr(x, "numpy"):
                v = x.numpy()
                # scalar/string handling
                if isinstance(v, (bytes, np.bytes_)):
                    return v.decode("utf-8", errors="ignore")
                if np.isscalar(v):
                    return np.asarray(v).item()
                return v
            # already a Python value (e.g., str/bytes/int)
            if isinstance(x, (bytes, np.bytes_)):
                return x.decode("utf-8", errors="ignore")
            return x

        m = ep["episode_metadata"]
        meta = tf.nest.map_structure(_to_py, m)

        with open(out_dir / "episode_metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

    # Accumulators (lists length = T)
    is_first, is_last, is_terminal = [], [], []
    reward, discount = [], []
    language = []
    canonical_frames = []
    state = []

    # For images per robot and kin per robot:
    per_robot_frames = {}     # {robot: [frames]}
    per_robot_kin = {}        # {robot: {field: [values]}}

    # Iterate steps as numpy
    for step in steps.as_numpy_iterator():  # element is a dict of numpy arrays/tensors
        # RLDS flags + scalars
        is_first.append(bool(step.get("is_first", False)))
        is_last.append(bool(step.get("is_last", False)))
        is_terminal.append(bool(step.get("is_terminal", False)))
        reward.append(np.float32(step.get("reward", 0.0)))
        discount.append(np.float32(step.get("discount", 1.0)))

        # Language
        li = step.get("language_instruction", b"")
        if isinstance(li, (bytes, np.bytes_)):
            li = li.decode("utf-8", errors="ignore")
        language.append(li)

        obs = step["observation"]

        # Canonical image + state
        if "image" in obs:
            canonical_frames.append(obs["image"])
        if "state" in obs:
            state.append(obs["state"].astype(np.float32))

        # Per-robot overlay frames
        if "images" in obs and isinstance(obs["images"], dict):
            for robot, fr in obs["images"].items():
                per_robot_frames.setdefault(robot, []).append(fr)

        # Per-robot kinematics blocks (each robot is a sub-dict in observation)
        for robot, block in obs.items():
            if robot in ("image", "images", "state"):
                continue
            if isinstance(block, dict):
                rdict = per_robot_kin.setdefault(robot, {
                    "joints": [], "ee_pose": [], "base_position": [],
                    "base_orientation": [], "ee_error": []
                })
                for k in rdict.keys():
                    if k in block:
                        val = block[k]
                        # ensure python/numpy scalars not 0-d tensors
                        if hasattr(val, "dtype") and val.dtype == np.object_:
                            val = np.array(val).astype(np.float32)
                        rdict[k].append(np.array(val))

    # Write videos
    if canonical_frames:
        write_mp4(canonical_frames, out_dir / "observation_image.mp4", args.fps)  # imageio writer usage. :contentReference[oaicite:4]{index=4}
    for robot, frames in per_robot_frames.items():
        write_mp4(frames, out_dir / f"images_{robot}.mp4", args.fps)              # imageio writer usage. :contentReference[oaicite:5]{index=5}

    # Write text files (one file per field)
    save_txt(out_dir / "is_first.txt",    np.array(is_first, dtype=np.bool_))
    save_txt(out_dir / "is_last.txt",     np.array(is_last, dtype=np.bool_))
    save_txt(out_dir / "is_terminal.txt", np.array(is_terminal, dtype=np.bool_))
    save_txt(out_dir / "reward.txt",      np.array(reward, dtype=np.float32))
    save_txt(out_dir / "discount.txt",    np.array(discount, dtype=np.float32))
    save_lang_txt(out_dir / "language_instruction.txt", language)
    if state:
        save_txt(out_dir / "state.txt", np.vstack(state), fmt="%.6f")

    # Per-robot kinematics
    for robot, kins in per_robot_kin.items():
        rdir = out_dir / f"robot_{robot}"
        if kins["joints"]:
            save_txt(rdir / "joints.txt", np.vstack([np.ravel(x).astype(np.float32) for x in kins["joints"]]))
        if kins["ee_pose"]:
            save_txt(rdir / "ee_pose.txt", np.vstack([np.ravel(x).astype(np.float32) for x in kins["ee_pose"]]))
        if kins["base_position"]:
            save_txt(rdir / "base_position.txt", np.vstack([np.ravel(x).astype(np.float32) for x in kins["base_position"]]))
        if kins["base_orientation"]:
            # base_orientation is scalar per step
            save_txt(rdir / "base_orientation.txt", np.array([np.float32(np.ravel(x)[0]) for x in kins["base_orientation"]]))
        if kins["ee_error"]:
            save_txt(rdir / "ee_error.txt", np.vstack([np.ravel(x).astype(np.float32) for x in kins["ee_error"]]))

    print(f"Done. Wrote first episode to: {out_dir}")

if __name__ == "__main__":
    main()


'''
python /home/guanhuaji/rlds_dataset_builder/utaustin_mutex_rlds/dump_first_episode.py --dataset utaustin_mutex_rlds --split train --out_dir ./episode_0_dump --fps 30
'''