"""Scripted grasp demos in Isaac (A2 twin standing on ft2, AIRBOT + G2, wrist camera ASSUMED, real rind mesh).

Same episode loop, item poses and .npz layout as the MuJoCo recorder (``record_demos.py``), so the converter and
ACT training take either. Run from final_env/:

    $ISAAC_PY -m manip_act.isaac_record --headless --enable_cameras --episodes 50 --videos 3 --out $ATEC_DATA/act/isaac_demos
    $ISAAC_PY -m manip_act.isaac_record --headless --enable_cameras --episodes 3 --ideal --out /tmp/check   # no noise

Generated data stays outside the repo (``$ATEC_DATA``). Video: side view | wrist camera, A2 front camera below.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=50)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--videos", type=int, default=2, help="write a preview video for the first N episodes")
ap.add_argument("--recovery", type=float, default=0.3, help="fraction of episodes that miss on purpose first")
ap.add_argument("--consistent_wrist", action="store_true",
                help="arm posture a function of the item pose (ArmIK.solve_near): no 180 deg posture flips between demos")
ap.add_argument("--edge_yaw", type=float, default=0.0, help="deg: draw item yaws in edge_yaw..90 (record_many)")
ap.add_argument("--ideal", action="store_true", help="no sensor noise / latency (TwinNoise.ideal())")
ap.add_argument("--policy", default="results/a2_policy/policy_a2_ft2.onnx", help="leg policy (A2_PRO.leg_policy)")
ap.add_argument("--out", default=os.path.join(os.environ.get("ATEC_DATA", "data"), "act/isaac_demos"))
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

FINAL_ENV = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, FINAL_ENV)

import imageio  # noqa: E402
import numpy as np  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from a2_twin.isaac.twin import DECIM, TWIN_DT  # noqa: E402
from a2_twin.platform.sensor_model import TwinNoise  # noqa: E402
from manip_act.expert import ScriptedGrasp  # noqa: E402
from manip_act.ik import ArmIK  # noqa: E402
from manip_act.isaac_robot import IsaacGraspTwin, grasp_scene_cfg  # noqa: E402
from manip_act.record_demos import record_many  # noqa: E402
from manip_act.scene import build  # noqa: E402


def _pad(img, h, w):
    out = np.zeros((h, w, 3), np.uint8)
    out[:img.shape[0], :img.shape[1]] = img[:h, :w]
    return out


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TWIN_DT, render_interval=DECIM, device=args.device))
    scene = InteractiveScene(grasp_scene_cfg())
    sim.reset()
    noise = TwinNoise.ideal() if args.ideal else TwinNoise()
    rob = IsaacGraspTwin(sim, scene, os.path.join(FINAL_ENV, args.policy), noise=noise, seed=args.seed)
    expert = ScriptedGrasp(ArmIK(build().compile()), consistent_wrist=args.consistent_wrist)

    video = {"on": args.videos > 0, "frames": [], "k": 0}
    plain_step, plain_reset = rob.step, rob.reset

    def step():
        plain_step()
        video["k"] += 1
        if video["on"] and video["k"] % 2 == 0:
            blank = np.zeros((1, 1, 3), np.uint8)
            wrist, front = rob.image("wrist_camera"), rob.image("camera")
            top = np.concatenate([rob.view(), _pad(wrist.rgb if wrist else blank, 360, 320)], 1)
            bottom = _pad(front.rgb[::2, ::2] if front else blank, 360, 960)
            video["frames"].append(np.concatenate([top, bottom], 0))

    def reset(pose):
        plain_reset(pose)
        video["k"] = 0
        z, ground = rob.item_pose()[2], rob.ground_z()
        print(f"item at rest: origin {z - ground:+.4f} m above the ground (body frame), body tilt check "
              f"ground_z {ground:.3f}", flush=True)

    rob.step, rob.reset = step, reset

    def on_episode(ep, data):
        if video["frames"]:
            imageio.mimsave(os.path.join(args.out, f"isaac_ep{ep:02d}.mp4"), video["frames"], fps=25, macro_block_size=8)
        video["frames"] = []
        video["on"] = ep + 1 < args.videos

    meta = record_many(rob, expert, args.episodes, args.seed, args.out, "isaac" + ("_ideal" if args.ideal else ""),
                       recovery=args.recovery, on_episode=on_episode, edge_yaw=args.edge_yaw)
    print("RESULT", meta["success"], "/", args.episodes, flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # app.close() hangs here after a camera run and keeps ~5 GB of GPU memory; everything is written
