"""Record scripted-expert grasp demos for ACT: one compressed .npz per episode (MuJoCo only, no LeRobot needed).

    MUJOCO_GL=egl python -m manip_act.record_demos --episodes 50 --out outputs/manip_act/demos

What the policy will see and do, at the 50 Hz control rate (one row per 20 ms step, recorded BEFORE the command):
- ``state``  (T, 7): arm_joint1..6 (rad) + gripper opening (m, = arm_joint7 + arm_joint8), from ``joint_state()``
- ``action`` (T, 7): the ``send_arm(q[6], gripper)`` command the expert sent at that step
- images: each camera stores only the frames it actually captured (front 15 Hz, wrist 30 Hz) plus, per step, the
  index of the newest frame (``<cam>_idx``): exactly what ``image(cam)`` returned at that step. ``to_lerobot.py``
  expands them to 50 Hz.
Privileged item pose is stored for analysis only (``item_pose``); it is never a policy input.
Per step also ``phase`` / ``attempt`` (the expert's state machine, for analysis). Recovery demos (``--recovery``):
the first attempt misses on purpose; ``cut`` is the step where the miss is detected (gripper closed on nothing),
the converter keeps only the steps from there. Failed episodes are kept on disk but flagged (``success``); the
converter drops them.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from .expert import MAX_EPISODE_S, PHASE_IDS, ScriptedGrasp
from .ik import ArmIK
from .run_expert import sample_item
from .sim_robot import CONTROL_DT, SimArmRobot  # noqa: F401  (SimArmRobot: the MuJoCo backend)

CAMS = ("camera", "wrist_camera")
RECORD_SIZE = {"camera": (640, 360), "wrist_camera": (320, 240)}  # (w, h) stored; larger frames are subsampled


def _shrink(rgb: np.ndarray, size) -> np.ndarray:
    f = rgb.shape[1] // size[0]
    return np.ascontiguousarray(rgb[::f, ::f]) if f > 1 else rgb


def miss_offset(rng, pose):
    """Aim error for a recovery demo: 7.5-9 cm across the gripper's closing direction (both fingers land beside
    the rind and close on nothing), to the side that keeps the aim nearer the body's centre line."""
    _, y, yaw = pose
    axis = np.array([-np.sin(yaw), np.cos(yaw)])
    d = rng.uniform(0.075, 0.09) * (-1.0 if y * axis[1] > 0 else 1.0)
    return float(d * axis[0]), float(d * axis[1]), 0.0


def record_episode(rob, expert: ScriptedGrasp, pose, miss=None) -> dict:
    """One expert episode (until it holds the item or runs out of attempts, at most ``MAX_EPISODE_S``) on any
    backend with ``reset(pose)``, ``step()``, ``item_pose()``, ``ground_z()``, ``item_height()``,
    ``grasp_success()`` (SimArmRobot in MuJoCo, IsaacGraspTwin in Isaac). Time counts from the episode start."""
    rob.reset(pose)
    t0 = rob.now()
    js = rob.joint_state()
    truth = lambda: {"pose": rob.item_pose(), "ground": rob.ground_z(), "lift": rob.item_height()}  # noqa: E731
    expert.start(truth, js.pos[12:18], js.pos[18] + js.pos[19], miss=miss)
    reachable = expert.reachable
    state, action, phase, attempt = [], [], [], []
    frames = {c: [] for c in CAMS}
    idx = {c: [] for c in CAMS}
    stamps = {c: [] for c in CAMS}
    for _ in range(int(round(MAX_EPISODE_S / CONTROL_DT))):
        js = rob.joint_state()
        grip = js.pos[18] + js.pos[19]
        q, g, name = expert.act(rob.now() - t0, grip)
        if expert.done:
            break
        state.append(np.r_[js.pos[12:18], grip])
        for c in CAMS:
            img = rob.image(c)
            if img is None:  # no frame delivered yet (Isaac: stream latency): -1, the converter repeats the first
                idx[c].append(-1)
                continue
            if not stamps[c] or img.stamp - t0 != stamps[c][-1]:
                frames[c].append(_shrink(img.rgb, RECORD_SIZE[c]))
                stamps[c].append(img.stamp - t0)  # stamps relative to the episode start, like the actions
            idx[c].append(len(frames[c]) - 1)
        action.append(np.r_[q, g])
        phase.append(PHASE_IDS[name])
        attempt.append(expert.attempt)
        rob.send_arm(q, g)
        rob.step()
    ok = rob.grasp_success()
    cut = 0 if expert.cut_t is None else int(round(expert.cut_t / CONTROL_DT))
    out = {"state": np.array(state, np.float32), "action": np.array(action, np.float32),
           "phase": np.array(phase, np.int8), "attempt": np.array(attempt, np.int8),
           "item_pose": np.array(pose, np.float32), "success": np.array(ok), "reachable": np.array(reachable),
           "lift_m": np.array(rob.item_height(), np.float32), "miss": np.array(miss if miss else (0, 0, 0), np.float32),
           "cut": np.array(cut), "events": np.array([f"{t:.2f} {e}" for t, e in expert.events])}
    for c in CAMS:
        out[c] = np.stack(frames[c]) if frames[c] else np.zeros((0, *RECORD_SIZE[c][::-1], 3), np.uint8)
        out[f"{c}_idx"] = np.array(idx[c], np.int32)
        out[f"{c}_stamp"] = np.array(stamps[c], np.float32)
    return out


def record_many(rob, expert: ScriptedGrasp, episodes: int, seed: int, out: str, backend: str,
                recovery: float = 0.0, on_episode=None, edge_yaw: float = 0.0) -> dict:
    """Record ``episodes`` demos with item poses drawn from ``seed``; a fraction ``recovery`` of them misses on
    purpose on the first attempt (recovery demos). ``edge_yaw`` (deg, 0 = off): redraw the yaw within
    edge_yaw..90 deg of either sign. Joint 6 cannot follow a half-symmetric item around a full half turn (+-3.01 rad),
    so the expert's wrist jumps by half a turn near yaw +-85 deg: ACT smooths across the jump unless demos are dense
    there (cw run: 6 / 12 failures at |yaw| > 60 deg with ~4 demos beyond 80 deg). Writes epNNN.npz + meta.json to ``out``."""
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows, t0 = [], time.time()
    for ep in range(episodes):
        pose = sample_item(rng)
        if edge_yaw:
            pose = (pose[0], pose[1], float(rng.choice([-1.0, 1.0]) * np.radians(rng.uniform(edge_yaw, 90.0))))
        miss = miss_offset(rng, pose) if rng.random() < recovery else None
        data = record_episode(rob, expert, pose, miss)
        np.savez_compressed(os.path.join(out, f"ep{ep:03d}.npz"), **data)
        rows.append({"episode": ep, "item": [round(float(v), 4) for v in pose], "success": bool(data["success"]),
                     "recovery": miss is not None, "attempts": int(data["attempt"].max()) + 1 if len(data["attempt"]) else 0,
                     "steps": len(data["state"]), "cut": int(data["cut"]), "lift_m": round(float(data["lift_m"]), 4),
                     "front_frames": len(data["camera"]), "wrist_frames": len(data["wrist_camera"]),
                     "reachable": bool(data["reachable"]), "events": [str(e) for e in data["events"]]})
        print(json.dumps(rows[-1]), f"{time.time() - t0:.0f}s", flush=True)
        if on_episode is not None:
            on_episode(ep, data)
    meta = {"backend": backend, "fps": round(1 / CONTROL_DT), "seed": seed, "recovery": recovery,
            "state_names": [f"arm_joint{i}" for i in range(1, 7)] + ["gripper_m"],
            "action_names": [f"arm_joint{i}" for i in range(1, 7)] + ["gripper_m"],
            "phases": list(PHASE_IDS), "success": sum(r["success"] for r in rows), "episodes": rows}
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(f"success {meta['success']} / {len(rows)}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1, help="run_expert's success check used seed 0; keep eval seeds apart")
    ap.add_argument("--recovery", type=float, default=0.3, help="fraction of episodes that miss on purpose first")
    ap.add_argument("--consistent_wrist", action="store_true", help="see isaac_record.py")
    ap.add_argument("--out", default="outputs/manip_act/demos")
    args = ap.parse_args()
    rob = SimArmRobot()
    record_many(rob, ScriptedGrasp(ArmIK(rob.m), consistent_wrist=args.consistent_wrist), args.episodes, args.seed,
                args.out, "mujoco", args.recovery)
    rob.close()


if __name__ == "__main__":
    main()
