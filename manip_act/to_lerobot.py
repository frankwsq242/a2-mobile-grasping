"""Convert recorded grasp demos (``record_demos.py`` / ``isaac_record.py`` .npz) to a LeRobot dataset for ACT.

    $LEROBOT_PY -m manip_act.to_lerobot $ATEC_DATA/act/isaac_demos $ATEC_DATA/act/lerobot/rind_isaac_front_wrist
    $LEROBOT_PY -m manip_act.to_lerobot $ATEC_DATA/act/isaac_demos $ATEC_DATA/act/lerobot/rind_isaac_front --cams camera

Needs only numpy + lerobot (0.7), not MuJoCo or Isaac. One row per 20 ms control step: the 7-D state, the 7-D
``send_arm`` command and, per camera, the newest frame the robot had at that step (``<cam>_idx``; steps before
the first frame arrived repeat the first frame). Failed expert episodes are dropped; recovery demos start at
``cut`` (the step the deliberate miss is detected), so the miss itself is never imitated.
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

KEYS = {"camera": "observation.images.front", "wrist_camera": "observation.images.wrist"}
NAMES = [f"arm_joint{i}" for i in range(1, 7)] + ["gripper_m"]
TASK = "pick up the watermelon rind"


def resize_rgb(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """H x W x 3 uint8 -> h x w x 3 (bilinear, aspect not kept). The policy server applies the same resize to live
    frames when a camera's recorded shape differs from what the policy was trained on (``--same_size``)."""
    if img.shape[:2] == (h, w):
        return img
    from PIL import Image
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="folder with epNNN.npz + meta.json")
    ap.add_argument("dst", help="LeRobot dataset root (created; must not exist)")
    ap.add_argument("--cams", default="camera,wrist_camera", help="comma list of recorded cameras to include")
    ap.add_argument("--max_episodes", type=int, default=0, help="keep at most this many successful episodes (0 = all)")
    ap.add_argument("--same_size", action="store_true",
                    help="resize every camera to the last one's size (policies that stack cameras, e.g. multi_task_dit)")
    ap.add_argument("--fast", default="", help="video codec for streaming encoding, e.g. h264 (default: LeRobot's AV1)")
    args = ap.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    meta = json.load(open(os.path.join(args.src, "meta.json")))
    cams = args.cams.split(",")
    files = sorted(glob.glob(os.path.join(args.src, "ep*.npz")))
    first = np.load(files[0])
    features = {"observation.state": {"dtype": "float32", "shape": (7,), "names": NAMES},
                "action": {"dtype": "float32", "shape": (7,), "names": NAMES}}
    size = {c: first[c].shape[1:3] for c in cams}
    if args.same_size:
        size = {c: size[cams[-1]] for c in cams}
    for c in cams:
        h, w = size[c]
        features[KEYS[c]] = {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channel"]}
    fast = {}
    if args.fast:  # the default (AV1, one episode at a time) runs ~3 min per episode on one core
        from lerobot.configs.video import RGBEncoderConfig
        fast = dict(rgb_encoder=RGBEncoderConfig(vcodec=args.fast), streaming_encoding=True, encoder_threads=4)
    ds = LeRobotDataset.create(repo_id="local/" + os.path.basename(os.path.normpath(args.dst)), fps=meta["fps"],
                               features=features, root=args.dst, robot_type="a2_airbot_g2", use_videos=True,
                               image_writer_threads=4, **fast)
    kept = []
    for f in files:
        z = np.load(f)
        if not bool(z["success"]):
            continue
        d = {k: z[k] for k in z.files}  # decompress once: each z[key] access decompresses the whole array again
        start = int(d["cut"]) if "cut" in d else 0  # recovery demos: drop the deliberate miss
        for k in range(start, len(d["state"])):
            frame = {"observation.state": d["state"][k], "action": d["action"][k], "task": TASK}
            for c in cams:
                frame[KEYS[c]] = resize_rgb(d[c][max(int(d[f"{c}_idx"][k]), 0)], *size[c])
            ds.add_frame(frame)
        ds.save_episode()
        kept.append(os.path.basename(f))
        print(f"{os.path.basename(f)}: {len(d['state']) - start} frames (from step {start})", flush=True)
        if args.max_episodes and len(kept) >= args.max_episodes:
            break
    ds.finalize()
    json.dump({"source": os.path.abspath(args.src), "backend": meta.get("backend"), "cams": cams, "episodes": kept},
              open(os.path.join(args.dst, "converted_from.json"), "w"), indent=1)
    print(f"kept {len(kept)} / {len(files)} episodes -> {args.dst}", flush=True)


if __name__ == "__main__":
    main()
