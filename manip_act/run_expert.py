"""Run the scripted grasp expert in the simplified scene, report the success rate, save preview videos.

    MUJOCO_GL=egl python -m manip_act.run_expert --episodes 20 --videos 2 --out outputs/manip_act/expert

Video layout: top = side view (for us) | wrist camera; bottom = A2 front camera.
"""
from __future__ import annotations

import argparse
import json
import os

import imageio
import mujoco
import numpy as np

from .expert import MAX_EPISODE_S, ScriptedGrasp
from .ik import ArmIK
from .sim_robot import CONTROL_DT, SimArmRobot

# item placements the expert can reach top-down (manip_act/README.md, "Reach")
X_RANGE, Y_RANGE = (0.38, 0.48), (-0.10, 0.10)


def sample_item(rng):
    return rng.uniform(*X_RANGE), rng.uniform(*Y_RANGE), rng.uniform(-np.pi / 2, np.pi / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--videos", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/manip_act/expert")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rob = SimArmRobot()
    expert = ScriptedGrasp(ArmIK(rob.m))
    side = mujoco.Renderer(rob.m, 360, 640)
    cam = mujoco.MjvCamera()
    cam.lookat, cam.distance, cam.azimuth, cam.elevation = [0.3, 0.0, -0.2], 1.4, 150, -15
    rng = np.random.default_rng(args.seed)
    rows = []
    for ep in range(args.episodes):
        pose = sample_item(rng)
        rob.reset(pose)
        truth = lambda: {"pose": rob.item_pose(), "ground": rob.ground_z(), "lift": rob.item_height()}  # noqa: E731
        expert.start(truth, rob.joint_state().pos[12:18], 0.0)
        reachable = expert.reachable
        frames = []
        for k in range(int(round(MAX_EPISODE_S / CONTROL_DT))):
            js = rob.joint_state()
            q, g, _ = expert.act(rob.now(), js.pos[18] + js.pos[19])
            if expert.done:
                break
            rob.send_arm(q, g)
            rob.step()
            if ep < args.videos and k % 2 == 0:
                side.update_scene(rob.d, cam)
                wrist = rob.image("wrist_camera").rgb
                top = np.concatenate([side.render(), np.pad(wrist, ((60, 60), (0, 0), (0, 0)))], 1)
                front = np.pad(rob.image("camera").rgb, ((0, 0), (0, top.shape[1] - 640), (0, 0)))
                frames.append(np.concatenate([top, front], 0))
        ok = rob.grasp_success()
        rows.append({"episode": ep, "item": [round(float(v), 4) for v in pose], "reachable": bool(reachable),
                     "attempts": expert.attempt + 1,
                     "lift_m": round(rob.item_height(), 4), "success": bool(ok)})
        print(json.dumps(rows[-1]), flush=True)
        if frames:
            imageio.mimsave(os.path.join(args.out, f"expert_ep{ep:02d}.mp4"), frames, fps=25, macro_block_size=8)
    rate = float(np.mean([r["success"] for r in rows]))
    json.dump({"success_rate": rate, "episodes": rows}, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(f"success {sum(r['success'] for r in rows)} / {len(rows)}", flush=True)
    side.close()
    rob.close()


if __name__ == "__main__":
    main()
