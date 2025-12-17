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
        "/steps/observation/language_instruction",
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
    "widowX": 6,   # note: will normalize to 'widowx'
    "xarm7": 7,
    "jaco": 6,
    "kuka_iiwa": 7,
    "kinova3": 7,
    "sawyer": 7,
    "google_robot": 7,
}

H, W = 128, 128              # utaustin_mutex in your mapping
ROBOTS = ["xarm7", "sawyer", "ur5e"]

ROBOT_JOINT_NUMBERS_LC = {k.lower(): v for k, v in ROBOT_JOINT_NUMBERS.items()}

def _canon_robot(name: str) -> str:
    return str(name).strip().lower()
def _joints_plus_gripper(robot: str) -> int:
    return ROBOT_JOINT_NUMBERS_LC[_canon_robot(robot)] + 1

# keep existing helpers (unused here) to avoid structural changes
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
            frames.append(bgr[..., ::-1])  # RGB uint8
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
    J = ROBOT_JOINT_NUMBERS[robot.lower()]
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

# ────────────────────────────────────────────────────────────────────────────────
# NEW: tiny helpers to keep ONLY requested fields from GCS
# ────────────────────────────────────────────────────────────────────────────────
def _parts(path: str):
    return [p for p in path.strip("/").split("/")[1:]]  # drop leading 'steps'

def _ensure_feat(step_feats, parts, leaf_feature):
    # step_feats is a plain Python dict, not a FeaturesDict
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
    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {'1.0.0': 'Initial release.'}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _info(self) -> tfds.core.DatasetInfo:
        dataset_name = os.environ.get("SRC_DATASET", "utaustin_mutex")
        H, W = IMAGE_SIZE.get(dataset_name, (128, 128))
        STATE_DIM = STATE_DIM_LOOKUP.get(dataset_name, 0)
        KEEP = rlds_to_lerobot.get(dataset_name, [
            "/steps/observation/image",
            "/steps/language_instruction",
            "/steps/observation/state",
        ])

        # Build a plain nested dict first
        step_feats_dict = {}
        for path in KEEP:
            ps = _parts(path)
            leaf = ps[-1]
            if leaf == "image":
                _ensure_feat(step_feats_dict, ps, tfds.features.Image(shape=(H, W, 3)))
            elif leaf == "state":
                _ensure_feat(step_feats_dict, ps, tfds.features.Tensor(shape=(STATE_DIM,), dtype=np.float32))
            elif leaf == "language_instruction":
                _ensure_feat(step_feats_dict, ps, tfds.features.Text())
            else:
                _ensure_feat(step_feats_dict, ps, tfds.features.Tensor(shape=(), dtype=np.float32))

        # Now wrap once for TFDS
        step_feats = tfds.features.FeaturesDict(step_feats_dict)

        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset(step_feats),
            }),
            description=f"Subset of {dataset_name} with only: {KEEP}",
        )

    def _split_generators(self, dl_manager):
        # Keep signature/structure; arguments are ignored in generator.
        data_root = os.environ.get("TRG_ROOT", "/home/abinayadinesh/rovi_aug_extension_full")
        ds_dir = os.path.join(data_root, "utaustin_mutex", "train")
        return {"train": self._generate_examples(ds_dir=ds_dir, robots=ROBOTS)}

    def _generate_examples(self, ds_dir, robots):
        # Read episodes directly from GCS prepared dataset; keep only requested fields.
        dataset_name = os.environ.get("SRC_DATASET", "utaustin_mutex")
        version = os.environ.get("SRC_VERSION", "0.1.0")
        split = os.environ.get("SRC_SPLIT", "train")
        KEEP = rlds_to_lerobot.get(dataset_name, [
            "/steps/observation/image",
            "/steps/language_instruction",
            "/steps/observation/state",
        ])
        ps_list = [_parts(p) for p in KEEP]

        # Reconstruct source builder from GCS and iterate episodes deterministically. :contentReference[oaicite:1]{index=1}
        src = tfds.builder_from_directory(builder_dir=f"gs://gresearch/robotics/{dataset_name}/{version}")
        read_cfg = tfds.ReadConfig(interleave_cycle_length=1, shuffle_seed=None)
        ep_ds = src.as_dataset(split=split, shuffle_files=False, read_config=read_cfg)

        emitted = 0
        for idx, ep in enumerate(ep_ds):
            steps_out = {}
            for ps in ps_list:
                _ensure_steps_out(steps_out, ps)

            for s in ep["steps"].as_numpy_iterator():
                for ps in ps_list:
                    v = _get(s, ps)
                    cur = steps_out
                    for p in ps[:-1]:
                        cur = cur[p]
                    cur[ps[-1]].append(v)

            yield f"{split}_{idx}", {"steps": steps_out}
            emitted += 1
            if emitted >= 5:
                return
