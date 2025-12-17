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
        "/steps/observation/state",
    ],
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

# ────────────────────────────────────────────────────────────────────────────────
# Feature blocks: build robot-specific shapes
# ────────────────────────────────────────────────────────────────────────────────
def make_robot_blocks(robots, *, h: int, w: int, state_dim: int):
    """Return (images_dict, kin_blocks) for the per-robot features in _info()."""
    images_dict = {r: tfds.features.Image(shape=(h, w, 3)) for r in robots}
    kin_blocks = {}
    for r in robots:
        kin_blocks[r] = tfds.features.FeaturesDict({
            "joints":           tfds.features.Tensor(shape=(joints_plus_gripper(r),), dtype=np.float32),
            "ee_pose":          tfds.features.Tensor(shape=(7,), dtype=np.float32),
            "base_position":    tfds.features.Tensor(shape=(3,), dtype=np.float32),
            # choose scalar or (1,) consistently; here we pick scalar:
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
    """Return one step dict for a single robot. Shapes must match _info()."""
    # robot-specific arm DOF (lowercase keys)
    J = ROBOT_JOINT_NUMBERS[robot.lower()]
    j = np.asarray(kin["jnts"][t], np.float32)
    if j.shape[0] != J:
        j = j[:J]  # trim if needed; or assert

    g = np.asarray(kin["grip"][t], np.float32).reshape(())  # scalar gripper
    joints = np.concatenate([j, [g]], axis=0).astype(np.float32)  # (J+1,)

    base_r_scalar = np.asarray(kin["base_r"], np.float32).ravel()[0]  # Scalar in _info()

    return {
        "joints":           joints,  # (J+1,)
        "ee_pose":          np.concatenate([kin["pos"][t], kin["quat"][t]]).astype(np.float32),  # (7,)
        "base_position":    kin["base_t"].astype(np.float32),  # (3,)
        "base_orientation": np.float32(base_r_scalar),         # scalar
        "ee_error":         np.concatenate([kin["tgt_pos"][t] - kin["pos"][t],
                                            kin["tgt_quat"][t] - kin["quat"][t]]).astype(np.float32),  # (7,)
    }

class UtaustinMutexRlds(tfds.core.GeneratorBasedBuilder):
    """DatasetBuilder for example dataset."""

    VERSION = tfds.core.Version('1.0.0')
    RELEASE_NOTES = {
      '1.0.0': 'Initial release.',
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _info(self) -> tfds.core.DatasetInfo:
        # Dataset- and robot-specific constants for this builder
        dataset_name = "utaustin_mutex"
        H, W = IMAGE_SIZE[dataset_name]
        STATE_DIM = STATE_DIM_LOOKUP[dataset_name]
        ROBOTS = ["xarm7", "sawyer", "ur5e"]   # the robots you export

        # Per-robot image streams (overlay frames)
        per_robot_imgs = {r: tfds.features.Image(shape=(H, W, 3)) for r in ROBOTS}

        # Per-robot kinematics blocks with robot-specific joint sizes
        per_robot_kin = {}
        for r in ROBOTS:
            per_robot_kin[r] = tfds.features.FeaturesDict({
                # J (arm) + 1 (gripper) for THIS robot
                "joints":           tfds.features.Tensor(shape=(_joints_plus_gripper(r),), dtype=np.float32),
                "ee_pose":          tfds.features.Tensor(shape=(7,),  dtype=np.float32),
                "base_position":    tfds.features.Tensor(shape=(3,),  dtype=np.float32),
                "base_orientation": tfds.features.Scalar(dtype=np.float32),
                "ee_error":         tfds.features.Tensor(shape=(7,),  dtype=np.float32),
            })

        # RLDS step schema (flags + language + observations)
        step_features = tfds.features.FeaturesDict({
            "is_first":    tfds.features.Scalar(dtype=np.bool_),
            "is_last":     tfds.features.Scalar(dtype=np.bool_),
            "is_terminal": tfds.features.Scalar(dtype=np.bool_),
            "reward":      tfds.features.Scalar(dtype=np.float32),
            "discount":    tfds.features.Scalar(dtype=np.float32),
            "language_instruction": tfds.features.Text(),
            "observation": tfds.features.FeaturesDict({
                # Original RLDS/canonical frame + state
                "image":  tfds.features.Image(shape=(H, W, 3)),
                "state":  tfds.features.Tensor(shape=(STATE_DIM,), dtype=np.float32),
                # Your overlays per robot
                "images": tfds.features.FeaturesDict(per_robot_imgs),
                # Kinematics per robot
                **per_robot_kin,
            }),
        })

        # Top-level: nested steps dataset + per-episode metadata
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset(step_features),
                "episode_metadata": tfds.features.FeaturesDict({
                    "task": tfds.features.Text(),
                    "episode_index": tfds.features.Scalar(dtype=np.int32),
                }),
            }),
            description="RLDS export of utaustin_mutex with multi-robot overlays/kinematics",
        )


    def _split_generators(self, dl_manager):
        data_root = os.environ.get("TRG_ROOT", "/home/abinayadinesh/rovi_aug_extension_full")
        ds_dir = os.path.join(data_root, "utaustin_mutex", "train")
        return {
            "train": self._generate_examples(ds_dir=ds_dir, robots=ROBOTS),
        }

    def _generate_examples(self, ds_dir, robots):
        # dataset-level constants (match your _info())
        dataset_name = "utaustin_mutex"
        H, W        = IMAGE_SIZE[dataset_name]
        STATE_DIM   = STATE_DIM_LOOKUP[dataset_name]
        emitted = 0

        for ep_dir in sorted(Path(ds_dir).iterdir()):
            if not ep_dir.is_dir():
                continue
            m = re.search(r"(\d+)$", str(ep_dir))
            if not m:
                continue
            ep = int(m.group(1))

            # 1) Load overlays & kinematics per robot
            robot_img, robot_kin = {}, {}
            T = None
            for r in robots:
                vid = ep_dir / f"{r}_overlay_{ep}_algo_final.mp4"
                npz = ep_dir / f"{r}_replay_info_{ep}.npz"
                frames = _load_video_rgb(vid, H, W)         # list of (H,W,3) uint8
                kin    = _load_npz(npz)                     # dict with pos/quat/jnts/grip/base_t/base_r/tgt_*
                if T is None:
                    T = len(frames)
                else:
                    T = min(T, len(frames), kin["pos"].shape[0])  # keep lengths aligned
                robot_img[r] = frames
                robot_kin[r] = kin

            # (optional) assert equal length across robots after alignment
            for r in robots:
                assert len(robot_img[r]) >= T and robot_kin[r]["pos"].shape[0] >= T

            # 2) Canonical per-step fields (RLDS flags + reward/discount)
            is_first    = [t == 0 for t in range(T)]
            is_last     = [t == T - 1 for t in range(T)]
            is_terminal = is_last[:]  # same here
            reward      = [np.float32(1.0 if t == T - 1 else 0.0) for t in range(T)]
            discount    = [np.float32(1.0) for _ in range(T)]

            # Language & canonical image/state (use an overlay as canonical image if you don’t fetch original RLDS)
            language_instruction = [""] * T
            orig_imgs  = [robot_img[robots[0]][t] for t in range(T)]                          # (H,W,3) uint8
            orig_state = [np.zeros((STATE_DIM,), np.float32) for _ in range(T)]               # (STATE_DIM,)

            # 3) Per-robot images (dict of lists)
            per_robot_imgs = {r: [robot_img[r][t] for t in range(T)] for r in robots}         # (H,W,3)

            # 4) Per-robot kinematics (dict of lists), using your helper
            per_robot_blocks = {}
            for r in robots:
                step_list = [_emit_robot_blocks_for_step(r, robot_kin[r], t) for t in range(T)]
                # transpose list-of-dicts -> dict-of-lists for TFDS encoding
                per_robot_blocks[r] = {
                    k: [d[k] for d in step_list]
                    for k in ("joints", "ee_pose", "base_position", "base_orientation", "ee_error")
                }

                # sanity checks vs _info() shapes
                J = ROBOT_JOINT_NUMBERS[r.lower()]
                assert np.asarray(per_robot_blocks[r]["joints"][0]).shape == (J + 1,)
                assert np.asarray(per_robot_blocks[r]["ee_pose"][0]).shape == (7,)
                assert np.asarray(per_robot_blocks[r]["base_position"][0]).shape == (3,)
                assert np.asarray(per_robot_blocks[r]["base_orientation"][0]).shape == ()  # Scalar in _info()
                assert np.asarray(per_robot_blocks[r]["ee_error"][0]).shape == (7,)

            # 5) Assemble dict-of-lists for nested steps (what tfds.features.Dataset wants)
            steps = {
                "is_first": is_first,
                "is_last": is_last,
                "is_terminal": is_terminal,
                "reward": reward,
                "discount": discount,
                "language_instruction": language_instruction,
                "observation": {
                    "image":  orig_imgs,                     # (H,W,3) per step
                    "state":  orig_state,                    # (STATE_DIM,) per step
                    "images": per_robot_imgs,                # {robot: [(H,W,3), ...]}
                    **per_robot_blocks,                      # {robot: {field: [..]}}
                },
            }

            yield f"train_{ep}", {
                "episode_metadata": {"task": "", "episode_index": ep},
                "steps": steps,  # dict-of-lists -> encoded into nested Dataset
            }
            emitted += 1
            if emitted >= 5:
                return