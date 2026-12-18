"""Serve a trained LeRobot policy to the Isaac evaluation over a local socket (separate process).

The policy needs LeRobot 0.7 (Python 3.12, its own torch); Isaac runs in another venv (Python 3.11). So the
policy runs here and ``isaac_eval_policy.py`` sends observations and gets actions back, as the policy would run on
its own computer on the robot. Messages carry only Python builtins (raw bytes + shapes), so the two sides'
numpy versions do not matter.

    $LEROBOT_PY -m manip_act.policy_server --checkpoint .../pretrained_model --socket /tmp/policy.sock

Protocol (multiprocessing.connection, AF_UNIX): ("reset",) -> "ok";
("act", {"state": (bytes, shape), "images": {"camera": (bytes, shape), ...}}) -> (action list[7], ms, queried);
("info",) -> dict; ("close",).
"""
from __future__ import annotations

import argparse
import time
from multiprocessing.connection import Listener

import numpy as np
import torch

from manip_act.to_lerobot import resize_rgb

TASK = "pick up the watermelon rind"
CAM_KEYS = {"camera": "observation.images.front", "wrist_camera": "observation.images.wrist"}


def load(checkpoint: str, n_action_steps: int):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import make_pre_post_processors
    from lerobot.policies.factory import get_policy_class

    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = "cuda"
    if n_action_steps:
        cfg.n_action_steps = n_action_steps
    policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg).to("cuda").eval()
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=checkpoint,
                                         preprocessor_overrides={"device_processor": {"device": "cuda"}})
    return cfg, policy, pre, post


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--socket", default="/tmp/policy.sock")
    ap.add_argument("--n_action_steps", type=int, default=0, help="override (0 = as trained)")
    args = ap.parse_args()
    cfg, policy, pre, post = load(args.checkpoint, args.n_action_steps)
    used = [k for k in CAM_KEYS.values() if k in cfg.input_features]
    chunk = getattr(cfg, "chunk_size", None) or getattr(cfg, "horizon", None)  # ACT: chunk_size; diffusion / DiT: horizon
    print(f"policy {cfg.type} chunk {chunk} exec {cfg.n_action_steps} cameras {used}", flush=True)
    with Listener(args.socket, family="AF_UNIX") as listener:
        print("READY", flush=True)
        with listener.accept() as conn:
            while True:
                msg = conn.recv()
                if msg[0] == "close":
                    break
                if msg[0] == "info":
                    conn.send({"type": cfg.type, "chunk_size": chunk, "n_action_steps": cfg.n_action_steps,
                               "cameras": used})
                    continue
                if msg[0] == "reset":
                    policy.reset(); pre.reset(); post.reset()
                    conn.send("ok")
                    continue
                obs = msg[1]
                b, shape = obs["state"]
                batch = {"observation.state": torch.from_numpy(np.frombuffer(b, np.float32).reshape(shape).copy()),
                         "task": TASK}
                for cam, key in CAM_KEYS.items():
                    if key in used:
                        b, shape = obs["images"][cam]
                        img = np.frombuffer(b, np.uint8).reshape(shape)  # H, W, 3 uint8 as recorded
                        img = resize_rgb(img, *cfg.input_features[key].shape[1:3])  # datasets made with --same_size
                        batch[key] = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0
                queue = getattr(policy, "_action_queue", None)  # ACT
                if queue is None:
                    queue = (getattr(policy, "_queues", None) or {}).get("action", [])  # diffusion / DiT
                queried = len(queue) == 0
                t = time.perf_counter()
                with torch.inference_mode():
                    a = post(policy.select_action(pre(batch)))
                ms = (time.perf_counter() - t) * 1000
                conn.send((a.reshape(-1).float().cpu().tolist(), ms, queried))


if __name__ == "__main__":
    main()
