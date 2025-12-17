from typing import Iterator, Tuple, Any

import glob
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_hub as hub
import numpy as np
import os
import cv2
from pathlib import Path
import re

rlds_to_lerobot = {
    "toto": [
        "/steps/observation/image",
        "/steps/observation/natural_language_instruction",
        "/steps/observation/state",
    ],
    "nyu_franka_play_dataset_converted_externally_to_rlds": [
        "/steps/observation/image",
        "/steps/language_instruction",
        "/steps/observation/state"
    ],
    "utaustin_mutex": [
        "/steps/observation/image",
        "/steps/language_instruction",
        "/steps/observation/state"
    ],
    "berkeley_autolab_ur5": [
        "/steps/observation/image",
        "/steps/observation/language_instruction",
        "/steps/observation/robot_state",
    ],
    "kaist_nonprehensile_converted_externally_to_rlds": [
        "/steps/observation/image",
        "/steps/language_instruction",
        "/steps/observation/robot_state",
    ],
    "iamlab_cmu_pickup_insert_converted_externally_to_rlds": [
        "/steps/observation/image",
        "/steps/language_instruction",
        "/steps/observation/state",
    ],
    "fractal20220817_data": [
        "/steps/observation/image",
        "/steps/observation/language_instruction",
        "/steps/observation/base_pose_tool_reached",
    ],
    "viola": [
        "/steps/observation/agentview_rgb",
        "/steps/observation/natural_language_instruction",
        "/steps/observation/ee_states",
    ],
    "taco_play": [
        "/steps/observation/rgb_static",
        "/steps/observation/natural_language_instruction",
        "/steps/observation/robot_obs",
    ],
    "bridge": [
        "/steps/observation/image",
        "/steps/language_instruction",
        "/steps/observation/state",
    ],
    "ucsd_kitchen_dataset_converted_externally_to_rlds": [
        "/steps/observation/image",
        "/steps/language_instruction",
        "/steps/observation/state",
    ],
    "utokyo_xarm_pick_and_place_converted_externally_to_rlds": [
        "/steps/observation/image",
        "/steps/language_instruction",
        "/steps/observation/end_effector_pose",
    ],
    "jaco_play": [
        "/steps/observation/rgb_static",
        "/steps/observation/natural_language_instruction",
        "/steps/observation/end_effector_cartesian_pos",
    ],
    "austin_sailor_dataset_converted_externally_to_rlds": [
        "/steps/observation/image",
        "/steps/language_instruction",
        "/steps/observation/state",
    ],
    "language_table": [
        "/steps/observation/rgb",
        "/steps/language_instruction",
        "/steps/observation/effector_translation",
    ]
}

STATE_DIM_LOOKUP = {
    "toto": 7,
    "nyu_franka_play_dataset_converted_externally_to_rlds": 13,
    "utaustin_mutex": 24,
    "berkeley_autolab_ur5": 15,
    "kaist_nonprehensile_converted_externally_to_rlds": 21,
    "iamlab_cmu_pickup_insert_converted_externally_to_rlds": 20,
    "fractal20220817_data": 7,
    "viola": 16,
    "taco_play": 15,
    "bridge": 7,
    "ucsd_kitchen_dataset_converted_externally_to_rlds": 21,
    "utokyo_xarm_pick_and_place_converted_externally_to_rlds": 6,
    "jaco_play": 7,
    "austin_sailor_dataset_converted_externally_to_rlds": 8,
    "language_table": 7,
}

ORIGINAL_ROBOT = {
    "toto": "panda",
    "nyu_franka_play_dataset_converted_externally_to_rlds": "panda",
    "utaustin_mutex": "panda",
    "berkeley_autolab_ur5": "ur5e",
    "kaist_nonprehensile_converted_externally_to_rlds": "panda",
    "iamlab_cmu_pickup_insert_converted_externally_to_rlds": "panda",
    "fractal20220817_data": "google_robot",
    "viola": "panda",
    "taco_play": "panda",
    "bridge": "widowX",
    "ucsd_kitchen_dataset_converted_externally_to_rlds": "xarm7",
    "utokyo_xarm_pick_and_place_converted_externally_to_rlds": "xarm7",
    "jaco_play": "jaco",
    "austin_sailor_dataset_converted_externally_to_rlds": "panda",
}

IMAGE_SIZE = {
    "berkeley_autolab_ur5": (480, 640),
    "kaist_nonprehensile_converted_externally_to_rlds": (480, 640),
    "toto": (480, 640),
    "taco_play": (150, 200),
    "iamlab_cmu_pickup_insert_converted_externally_to_rlds": (360, 640),
    "utaustin_mutex": (128, 128),
    "austin_sailor_dataset_converted_externally_to_rlds": (128, 128),
    "austin_buds_dataset_converted_externally_to_rlds": (128, 128),
    "nyu_franka_play_dataset_converted_externally_to_rlds": (128, 128),
    "viola": (224, 224),
    "bridge": (480, 640),
    "ucsd_kitchen_dataset_converted_externally_to_rlds": (480, 640),
    "fractal20220817_data": (256, 320),
    "utokyo_xarm_pick_and_place_converted_externally_to_rlds": (224, 224),
    "jaco_play": (224, 224),
}

ROBOT_JOINT_NUMBERS = {
    "panda": 7,
    "ur5e": 6,
    "widowX": 6,
    "xarm7": 7,
    "jaco": 6,
    "kuka_iiwa": 7,
    "kinova3": 7,
    "sawyer": 7,
    "google_robot": 7,
}

ROBOTS = ["xarm7", "sawyer", "ur5e", "widowX", "jaco", "kuka_iiwa", "kinova3", "google_robot"]

def joints_plus_gripper(robot: str) -> int:
    return ROBOT_JOINT_NUMBERS[robot] + 1

# 1) put this near your other helpers
def _build_episode_pair(idx, ds_dir, robots, src_builder, read_cfg, KEEP, ps_list):
    # --- online slice (kept fields) ---
    cv2.setNumThreads(0)
    steps_online = {}
    for ps in ps_list:
        _ensure_steps_out(steps_online, ps)
    ep_slice = src_builder.as_dataset(split=f"train[{idx}:{idx+1}]",
                                    shuffle_files=False, read_config=read_cfg)
    ep_online = next(iter(ep_slice))
    for s in ep_online["steps"].as_numpy_iterator():
        for ps in ps_list:
            v = _get(s, ps); cur = steps_online
            for p in ps[:-1]: cur = cur[p]
            cur[ps[-1]].append(v)

    # --- local overlays + kin (exactly your current logic) ---
    ep_dir = Path(ds_dir) / str(idx)
    H, W = IMAGE_SIZE[os.environ.get("SRC_DATASET", "utaustin_mutex")]
    robot_img, robot_kin, T = {}, {}, None
    for r in robots:
        vid = ep_dir / f"{r}_overlay_{idx}_algo_final.mp4"
        npz = ep_dir / f"{r}_replay_info_{idx}.npz"
        frames = _load_video_rgb(vid, H, W)
        kin    = _load_npz(npz)
        T = len(frames) if T is None else min(T, len(frames), kin["pos"].shape[0])
        robot_img[r], robot_kin[r] = frames, kin

    per_robot_imgs = {r: [robot_img[r][t] for t in range(T)] for r in robots}
    per_robot_blocks = {}
    for r in robots:
        step_list = [_emit_robot_blocks_for_step(r, robot_kin[r], t) for t in range(T)]
        per_robot_blocks[r] = {k: [d[k] for d in step_list]
                            for k in ("joints","ee_pose","base_position","base_orientation","ee_error")}

    # (optional) align lengths if codecs dropped frames; no-op when they match
    ref_parts = ps_list[0]; cur = steps_online
    for p in ref_parts[:-1]: cur = cur[p]
    T_online = len(cur[ref_parts[-1]])
    T = min(T_online, T)
    for ps in ps_list:
        c = steps_online
        for p in ps[:-1]: c = c[p]
        c[ps[-1]] = c[ps[-1]][:T]
    for r in robots:
        per_robot_imgs[r] = per_robot_imgs[r][:T]
        for k in per_robot_blocks[r]:
            per_robot_blocks[r][k] = per_robot_blocks[r][k][:T]

    # merge
    steps = steps_online
    obs = steps.setdefault("observation", {})
    obs.setdefault("images", {})
    for r in robots:
        obs["images"][r] = per_robot_imgs[r]
        obs[r] = per_robot_blocks[r]

    key = f"train_{idx}"
    example = {"episode_metadata": {"episode_index": idx, "task": ""}, "steps": steps}
    return (key, example)

# (keep these to preserve structure; used below)
def make_robot_blocks(robots, *, h: int, w: int, state_dim: int):
    images_dict = {r: tfds.features.Image(shape=(h, w, 3)) for r in robots}
    kin_blocks = {}
    for r in robots:
        kin_blocks[r] = tfds.features.FeaturesDict({
            "joints":           tfds.features.Tensor(shape=(joints_plus_gripper(r),), dtype=np.float32),
            "ee_pose":          tfds.features.Tensor(shape=(7,), dtype=np.float32),
            "base_position":    tfds.features.Tensor(shape=(3,), dtype=np.float32),
            "base_orientation": tfds.features.Scalar(dtype=np.float32),
            "ee_error":         tfds.features.Tensor(shape=(7,), dtype=np.float32),
        })
    return images_dict, kin_blocks

def _load_video_rgb(path, h, w):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")
    frames = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok: break
            if bgr.shape[:2] != (h, w):
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            frames.append(bgr[..., ::-1])
    finally:
        cap.release()
    return frames

def _load_npz(npz_path):
    d = dict(np.load(str(npz_path), allow_pickle=True))
    return {
        "pos":   d["replay_positions"].astype(np.float32),
        "quat":  d["replay_quats"].astype(np.float32),
        "grip":  d["gripper_state"].astype(np.float32).reshape(-1),
        "jnts":  d["joint_positions"].astype(np.float32),
        "base_t": d["translation"][0].astype(np.float32),
        "base_r": d["rotation"][0].astype(np.float32),
        "tgt_pos":  d["target_positions"].astype(np.float32),
        "tgt_quat": d["target_quats"].astype(np.float32),
    }

def _ee_err(pos, quat, tgt_pos, tgt_quat):
    return np.concatenate([tgt_pos - pos, tgt_quat - quat], -1).astype(np.float32)

def _emit_robot_blocks_for_step(robot, kin, t):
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

# --- helpers for building kept-online features ---
def _parts(path: str):
    return [p for p in path.strip("/").split("/")[1:]]

def _ensure_feat(step_feats, parts, leaf_feature):
    cur = step_feats
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = leaf_feature

def _ensure_steps_out(steps_out, parts):
    cur = steps_out
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur.setdefault(parts[-1], [])

def _get(step_dict, parts):
    cur = step_dict
    for p in parts:
        cur = cur[p]
    if isinstance(cur, (bytes, np.bytes_)):
        return cur.decode("utf-8", errors="ignore")
    return cur

class UtaustinMutexRlds(tfds.core.GeneratorBasedBuilder):
    """Merged dataset: online + local per episode."""
    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {'1.0.0': 'Initial release.'}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _info(self) -> tfds.core.DatasetInfo:
        dataset_name = os.environ.get("SRC_DATASET", "utaustin_mutex")
        cfg = RLDS_TO_LEROBOT_DATASET_CONFIGS.get(dataset_name)
        if cfg is None:
            raise ValueError(f"Unknown dataset '{dataset_name}' in RLDS_TO_LEROBOT_DATASET_CONFIGS")

        H, W = cfg["image_size"]

        step_feats_dict = {}

        # Build features for the fields you keep online (from RLDS paths)
        for m in cfg["rlds_to_lerobot_mappings"]:
            rlds_path = m["rlds_path"]                  # e.g. "/steps/observation/image"
            dtype     = str(m.get("dtype", "float32")).lower()
            shape     = tuple(m.get("shape", ()))       # e.g. (128, 128, 3) or (24,)

            ps = _parts(rlds_path)                      # strip "/steps", e.g. ["observation", "image"]

            if dtype == "video":
                # Per-step image (RLDS uses a single image per step, not a whole sequence object)
                img_shape = shape if shape else (H, W, 3)
                _ensure_feat(step_feats_dict, ps, tfds.features.Image(shape=img_shape))

            elif dtype == "string":
                _ensure_feat(step_feats_dict, ps, tfds.features.Text())

            else:
                # Numeric tensors
                np_dtype = np.dtype(dtype) if dtype in ("float32","float64","int32","int64","bool","uint8") else np.float32
                if shape == () or shape == ():
                    # Scalar fallback for TFDS versions without Scalar
                    try:
                        feature = tfds.features.Scalar(dtype=np_dtype)
                    except AttributeError:
                        feature = tfds.features.Tensor(shape=(), dtype=np_dtype)
                else:
                    feature = tfds.features.Tensor(shape=shape, dtype=np_dtype)
                _ensure_feat(step_feats_dict, ps, feature)
        # (2) Local features (per-robot overlays + kinematics), under observation/*
        # ensure 'observation' exists
        step_feats_dict.setdefault("observation", {})
        # per-robot images
        step_feats_dict["observation"].setdefault("images", {})
        for r in ROBOTS:
            step_feats_dict["observation"]["images"][r] = tfds.features.Image(shape=(H, W, 3))
        # per-robot kinematics blocks
        for r in ROBOTS:
            step_feats_dict["observation"][r] = tfds.features.FeaturesDict({
                "joints":           tfds.features.Tensor(shape=(joints_plus_gripper(r),), dtype=np.float32),
                "ee_pose":          tfds.features.Tensor(shape=(7,), dtype=np.float32),
                "base_position":    tfds.features.Tensor(shape=(3,), dtype=np.float32),
                "base_orientation": tfds.features.Scalar(dtype=np.float32),
                "ee_error":         tfds.features.Tensor(shape=(7,), dtype=np.float32),
            })

        step_feats = tfds.features.FeaturesDict(step_feats_dict)

        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset(step_feats),
                "episode_metadata": tfds.features.FeaturesDict({
                    "episode_index": tfds.features.Scalar(dtype=np.int32),
                    "task": tfds.features.Text(),
                }),
            }),
            description=f"Merged online ({dataset_name}) + local overlays/kinematics per episode.",
        )

    def _split_generators(self, dl_manager):
        data_root = os.environ.get("TRG_ROOT", "/home/abinayadinesh/rovi_aug_extension_full")
        ds_dir = os.path.join(data_root, os.environ.get("SRC_DATASET", "utaustin_mutex"), "train")
        return {"train": self._generate_examples(ds_dir=ds_dir, robots=ROBOTS)}



    # 2) replace your current _generate_examples with this Beam-aware version
    def _generate_examples(self, ds_dir, robots, beam=None):
        dataset_name = os.environ.get("SRC_DATASET", "utaustin_mutex")
        version = os.environ.get("SRC_VERSION", "0.1.0")
        KEEP = rlds_to_lerobot.get(dataset_name, [
            "/steps/observation/image",
            "/steps/language_instruction",
            "/steps/observation/state",
        ])
        ps_list = [_parts(p) for p in KEEP]

        src = tfds.builder_from_directory(builder_dir=f"gs://gresearch/robotics/{dataset_name}/{version}")
        read_cfg = tfds.ReadConfig(interleave_cycle_length=1, shuffle_seed=None)

        # episode indices from local dirs
        ep_ids = [int(p.name) for p in sorted(Path(ds_dir).iterdir(), key=lambda x: int(x.name)) if p.is_dir()]
        LIMIT = 20                      # or make it an env var; see below
        ep_ids = ep_ids[:LIMIT]

        print("Using Beam for _generate_examples")
        import apache_beam as beam_lib
        beam = tfds.core.lazy_imports.apache_beam
        return (                                         # ← return a root PTransform
            beam.Create(ep_ids)                          # no `PBegin | ...`
            | "BuildExamples" >> beam.Map(
                _build_episode_pair, ds_dir, robots, src, read_cfg, KEEP, ps_list
            )
        )
        # fallback single-process path
        # for idx in ep_ids:
        #     yield _build_episode_pair(idx, ds_dir, robots, src, read_cfg, KEEP, ps_list)

