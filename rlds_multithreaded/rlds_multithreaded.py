# rlds_multithreaded.py
# Complete TFDS builder using MultiThreadedDatasetBuilder and RLDS_DATASET_CONFIGS.

from typing import Iterator, Tuple, Any, List, Dict

import os
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds

from example_dataset.conversion_utils import MultiThreadedDatasetBuilder
from config import RLDS_DATASET_CONFIGS, ROBOT_JOINT_NUMBERS

ROBOTS = ["xarm7", "sawyer", "ur5e", "widowX", "jaco", "kuka_iiwa", "kinova3", "google_robot"]

try:
    ScalarFeature = tfds.features.Scalar  # Older TFDS may not have Scalar
except AttributeError:
    ScalarFeature = None

def _parts(path: str) -> List[str]:
    """Convert '/steps/observation/image' -> ['observation', 'image']."""
    return [p for p in path.strip("/").split("/")[1:]]

def _ensure_feat(step_feats: Dict[str, Any], parts: List[str], leaf_feature: Any) -> None:
    cur = step_feats
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = leaf_feature

def _ensure_steps_out(steps_out: Dict[str, Any], parts: List[str]) -> None:
    cur = steps_out
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur.setdefault(parts[-1], [])

def _get(step_dict: Dict[str, Any], parts: List[str]) -> Any:
    cur = step_dict
    for p in parts:
        cur = cur[p]
    if isinstance(cur, (bytes, np.bytes_)):
        return cur.decode("utf-8", errors="ignore")
    return cur

def _load_video_rgb(path: Path, h: int, w: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    frames = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if bgr.shape[:2] != (h, w):
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            frames.append(bgr[..., ::-1])  # BGR -> RGB
    finally:
        cap.release()
    return frames

def _load_npz(npz_path: Path) -> Dict[str, np.ndarray]:
    d = dict(np.load(str(npz_path), allow_pickle=True))
    return {
        "pos":      d["replay_positions"].astype(np.float32),
        "quat":     d["replay_quats"].astype(np.float32),
        "grip":     d["gripper_state"].astype(np.float32).reshape(-1),
        "jnts":     d["joint_positions"].astype(np.float32),
        "base_t":   d["translation"][0].astype(np.float32),
        "base_r":   d["rotation"][0].astype(np.float32),
        "tgt_pos":  d["target_positions"].astype(np.float32),
        "tgt_quat": d["target_quats"].astype(np.float32),
    }

def _emit_robot_blocks_for_step(robot: str, kin: Dict[str, np.ndarray], t: int) -> Dict[str, np.ndarray]:
    J = ROBOT_JOINT_NUMBERS[robot]
    j = np.asarray(kin["jnts"][t], np.float32)
    if j.shape[0] != J:
        j = j[:J]
    g = np.asarray(kin["grip"][t], np.float32).reshape(())
    joints = np.concatenate([j, [g]], axis=0).astype(np.float32)
    base_r_scalar = np.asarray(kin["base_r"], np.float32).ravel()[0]
    return {
        "joints":           joints,
        "ee_pose":          np.concatenate([kin["pos"][t], kin["quat"][t]]).astype(np.float32),
        "base_position":    kin["base_t"].astype(np.float32),
        "base_orientation": np.float32(base_r_scalar),
        "ee_error":         np.concatenate([kin["tgt_pos"][t] - kin["pos"][t],
                                            kin["tgt_quat"][t] - kin["quat"][t]]).astype(np.float32),
    }

def _build_episode_pair(
    idx: int,
    ds_dir: str,
    robots: List[str],
    src_builder: tfds.core.DatasetBuilder,
    read_cfg: tfds.ReadConfig,
    cfg: Dict[str, Any],
    ps_list: List[List[str]],
) -> Tuple[str, Dict[str, Any]]:
    """
    Assemble one episode by merging online RLDS fields (KEEP) with local overlays/kinematics.
    """
    cv2.setNumThreads(0)

    # --- 1) Online slice (kept fields) ---
    steps_online: Dict[str, Any] = {}
    for ps in ps_list:
        _ensure_steps_out(steps_online, ps)

    ep_slice = src_builder.as_dataset(
        split=f"train[{idx}:{idx+1}]",
        shuffle_files=False,
        read_config=read_cfg,
    )
    try:
        ep_online = next(iter(ep_slice))
    except StopIteration:
        # No source episode: still emit an empty episode with metadata
        key = f"train_{idx}"
        return key, {"episode_metadata": {"episode_index": idx, "task": ""}, "steps": steps_online}

    for s in ep_online["steps"].as_numpy_iterator():
        for ps in ps_list:
            v = _get(s, ps)
            cur = steps_online
            for p in ps[:-1]:
                cur = cur[p]
            cur[ps[-1]].append(v)

    # --- 2) Local overlays + kinematics ---
    ep_dir = Path(ds_dir) / str(idx)
    H, W = cfg["image_size"]

    robot_img: Dict[str, List[np.ndarray]] = {}
    robot_kin: Dict[str, Dict[str, np.ndarray]] = {}
    T: int | None = None

    for r in robots:
        vid = ep_dir / f"{r}_overlay_{idx}_algo_final.mp4"
        npz = ep_dir / f"{r}_replay_info_{idx}.npz"
        if not (vid.exists() and npz.exists()):
            continue
        try:
            frames = _load_video_rgb(vid, H, W)
            kin = _load_npz(npz)
        except Exception:
            continue
        if len(frames) == 0 or kin["pos"].shape[0] == 0:
            continue
        T = len(frames) if T is None else min(T, len(frames), kin["pos"].shape[0])
        robot_img[r], robot_kin[r] = frames, kin

    # --- 3) Align lengths with online data ---
    ref_parts = ps_list[0]
    cur = steps_online
    for p in ref_parts[:-1]:
        cur = cur[p]
    T_online = len(cur[ref_parts[-1]])
    if T is None:
        T = T_online
    else:
        T = min(T_online, T)

    # Trim online-kept fields to T
    for ps in ps_list:
        c = steps_online
        for p in ps[:-1]:
            c = c[p]
        c[ps[-1]] = c[ps[-1]][:T]

    # Build per-robot image + kinematic sequences
    per_robot_imgs: Dict[str, List[np.ndarray]] = {}
    per_robot_blocks: Dict[str, Dict[str, List[np.ndarray]]] = {}
    for r, frames in robot_img.items():
        per_robot_imgs[r] = frames[:T]
        step_list = [_emit_robot_blocks_for_step(r, robot_kin[r], t) for t in range(T)]
        per_robot_blocks[r] = {
            k: [d[k] for d in step_list]
            for k in ("joints", "ee_pose", "base_position", "base_orientation", "ee_error")
        }

    # --- 4) Merge under observation/* ---
    steps = steps_online
    obs = steps.setdefault("observation", {})
    obs.setdefault("images", {})
    for r, imgs in per_robot_imgs.items():
        obs["images"][r] = imgs
    for r, blocks in per_robot_blocks.items():
        obs[r] = blocks

    key = f"train_{idx}"
    example = {"episode_metadata": {"episode_index": idx, "task": ""}, "steps": steps}
    return key, example

def parse_episode_dirs(paths: List[str]) -> Iterator[Tuple[str, Any]]:
    """
    Convert a list of episode directories into (key, example) pairs.
    Each 'paths' item is .../<dataset>/train/<episode_idx>
    """
    dataset_name = os.environ.get("SRC_DATASET", "utaustin_mutex")
    version = os.environ.get("SRC_VERSION", "0.1.0")

    cfg = RLDS_DATASET_CONFIGS[dataset_name]
    KEEP = [m["rlds_path"] for m in cfg["rlds_features"]]
    ps_list = [_parts(p) for p in KEEP]

    storage_root = os.environ.get("RLDS_STORAGE", "gs://gresearch/robotics")
    src = tfds.builder_from_directory(
        builder_dir=f"{storage_root}/{dataset_name}/{version}"
    )
    read_cfg = tfds.ReadConfig(interleave_cycle_length=1, shuffle_seed=None)

    for ep_dir in paths:
        p = Path(ep_dir)
        if not (p.is_dir() and p.name.isdigit()):
            continue
        yield _build_episode_pair(
            int(p.name), str(p.parent), ROBOTS, src, read_cfg, cfg, ps_list
        )

class RldsMultithreaded(MultiThreadedDatasetBuilder):
    """
    Use environment variables to control behavior:
      - SRC_DATASET: which dataset key from RLDS_DATASET_CONFIGS (default 'utaustin_mutex')
      - TRG_ROOT:    root of local replay outputs (default '/home/abinayadinesh/rovi_aug_extension_full')
      - START_EP:    optional start episode index (inclusive) for slicing local dirs
      - END_EP:      optional end episode index (exclusive)
      - RLDS_STORAGE and SRC_VERSION control the source TFDS builder_from_directory
    """

    VERSION = tfds.core.Version("1.0.0")
    RELEASE_NOTES = {"1.0.0": "Initial release."}

    # MultiThreadedDatasetBuilder knobs
    N_WORKERS = 10
    MAX_PATHS_IN_MEMORY = 100
    PARSE_FCN = parse_episode_dirs

    def _info(self) -> tfds.core.DatasetInfo:
        dataset_name = os.environ.get("SRC_DATASET", "utaustin_mutex")
        cfg = RLDS_DATASET_CONFIGS[dataset_name]
        H, W = cfg["image_size"]

        # (1) Features for online-kept RLDS fields
        step_feats_dict: Dict[str, Any] = {}
        for m in cfg["rlds_features"]:
            ps = _parts(m["rlds_path"])
            dtype = str(m.get("dtype", "float32")).lower()
            shape = tuple(m.get("shape", ()))
            if dtype == "video":
                _ensure_feat(step_feats_dict, ps, tfds.features.Image(shape=shape or (H, W, 3)))
            elif dtype in ("string", "text"):
                _ensure_feat(step_feats_dict, ps, tfds.features.Text())
            else:
                np_dtype = np.dtype(dtype) if dtype in ("float32", "float64", "int32", "int64", "bool", "uint8") else np.float32
                if shape in ((),):
                    feature = ScalarFeature(dtype=np_dtype) if ScalarFeature else tfds.features.Tensor(shape=(), dtype=np_dtype)
                else:
                    feature = tfds.features.Tensor(shape=shape or (), dtype=np_dtype)
                _ensure_feat(step_feats_dict, ps, feature)

        # (2) Local per-robot overlays & kinematics blocks
        step_feats_dict.setdefault("observation", {})
        step_feats_dict["observation"].setdefault("images", {})
        for r in ROBOTS:
            step_feats_dict["observation"]["images"][r] = tfds.features.Image(shape=(H, W, 3))
        for r in ROBOTS:
            step_feats_dict["observation"][r] = tfds.features.FeaturesDict({
                "joints":           tfds.features.Tensor(shape=(ROBOT_JOINT_NUMBERS[r] + 1,), dtype=np.float32),
                "ee_pose":          tfds.features.Tensor(shape=(7,), dtype=np.float32),
                "base_position":    tfds.features.Tensor(shape=(3,), dtype=np.float32),
                "base_orientation": (ScalarFeature(dtype=np.float32)
                                     if ScalarFeature else tfds.features.Tensor(shape=(), dtype=np.float32)),
                "ee_error":         tfds.features.Tensor(shape=(7,), dtype=np.float32),
            })

        step_feats = tfds.features.FeaturesDict(step_feats_dict)

        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset(step_feats),
                "episode_metadata": tfds.features.FeaturesDict({
                    "episode_index": (ScalarFeature(dtype=np.int32)
                                      if ScalarFeature else tfds.features.Tensor(shape=(), dtype=np.int32)),
                    "task": tfds.features.Text(),
                }),
            }),
            description=f"Merged online ({dataset_name}) + local overlays/kinematics per episode.",
        )

    def _split_paths(self) -> Dict[str, List[str]]:
        """Return split -> list of episode directories to process."""
        dataset_name = os.environ.get("SRC_DATASET", "utaustin_mutex")
        data_root = os.environ.get("TRG_ROOT", "/home/abinayadinesh/rovi_aug_extension_full")
        ds_dir = os.path.join(data_root, dataset_name, "train")

        # Collect numeric episode directories
        eps = [p for p in Path(ds_dir).iterdir() if p.is_dir() and p.name.isdigit()]
        eps = sorted(eps, key=lambda x: int(x.name))

        # Optional slicing via env vars START_EP / END_EP
        start_ep = os.environ.get("START_EP")
        end_ep = os.environ.get("END_EP")
        s = int(start_ep) if start_ep is not None and str(start_ep).strip() != "" else None
        e = int(end_ep) if end_ep is not None and str(end_ep).strip() != "" else None
        if s is not None or e is not None:
            eps = eps[s or 0 : e]

        return {"train": [str(p) for p in eps]}
