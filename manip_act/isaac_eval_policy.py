"""Closed-loop evaluation of a learned grasp policy (ACT now, any LeRobot policy later) in the Isaac grasp scene.

The policy runs in its own process (``policy_server.py``, LeRobot venv) and only sees what the robot has: the
newest front / wrist frames (front subsampled to 640 x 360 as recorded) and the 7-D state; its 7-D action goes to
``send_arm``. Item poses come from a seed the demos never used. Same scene, noise and success test as the demos.

    $ISAAC_PY -m manip_act.isaac_eval_policy --headless --enable_cameras \
        --checkpoint $ATEC_DATA/act/train/act_rind_front_wrist/checkpoints/last/pretrained_model \
        --episodes 50 --videos 5 --out $ATEC_DATA/act/eval/front_wrist

Per episode: success (as the demos), max lift, grasp attempts (gripper commanded closed), time to the first lift,
policy queries and inference time. Video: side view | wrist camera, front camera below, a status line on top.
"""
import argparse
import os
import subprocess
import sys
import time

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--controller", choices=("policy", "modular", "modular2"), default="policy",
                help="policy: a learned LeRobot policy (--checkpoint); modular: look -> segment -> IK (modular.py); "
                     "modular2: RGB-D keypoints, checked plan, camera verify (grasp_v2.py, needs --wrist d435i)")
ap.add_argument("--wrist", choices=("legacy", "d435i"), default="legacy", help="wrist camera model (scene.py)")
ap.add_argument("--item", default="watermelon_rind", help="target item: watermelon_rind | red_paper_bag")
ap.add_argument("--bag_pose", choices=("standing", "lying", "mixed"), default="standing")
ap.add_argument("--xy", choices=("zone", "wide"), default="zone",
                help="zone: x 0.38-0.48, |y| <= 0.08 (as before); wide: x 0.28-0.62, |y| <= 0.20 (needs REPOSITION)")
ap.add_argument("--near_d", type=float, default=0.18, help="--clutter: distractors at least this far from the target, m")
ap.add_argument("--max_repos", type=int, default=2, help="modular2: REPOSITION replies the emulated navigation follows")
ap.add_argument("--log_dir", default="", help="per-episode debug json (events, plans, verify) - default <out>/episodes")
ap.add_argument("--checkpoint", default="", help="LeRobot pretrained_model folder (--controller policy)")
ap.add_argument("--episodes", type=int, default=50)
ap.add_argument("--seed", type=int, default=100, help="item poses: the demos used seeds 1 / 2; keep apart")
ap.add_argument("--max_s", type=float, default=12.0, help="episode length, s")
ap.add_argument("--videos", type=int, default=3)
ap.add_argument("--n_action_steps", type=int, default=0, help="override the policy's (0 = as trained)")
ap.add_argument("--ideal", action="store_true")
ap.add_argument("--clutter", action="store_true", help="domain randomisation: lighting, ground patches, distractors")
ap.add_argument("--calib_mm", type=float, default=0.0, help="modular: wrist-camera mount error the robot believes in")
ap.add_argument("--calib_deg", type=float, default=0.0)
ap.add_argument("--lerobot_py", default="/root/act/.venv/bin/python")
ap.add_argument("--policy", default="results/a2_policy/policy_a2_ft2.onnx", help="leg policy")
ap.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
os.environ["ATEC_WRIST_CAM"] = args.wrist  # read by manip_act.scene at import (below)
app = AppLauncher(args).app

FINAL_ENV = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, FINAL_ENV)

import json  # noqa: E402
import math  # noqa: E402
from multiprocessing.connection import Client  # noqa: E402

import imageio  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image as PILImage, ImageDraw  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from a2_twin.isaac.twin import DECIM, TWIN_DT  # noqa: E402
from a2_twin.platform.sensor_model import TwinNoise  # noqa: E402
from manip_act.ik import ArmIK  # noqa: E402
from manip_act.isaac_robot import IsaacGraspTwin, grasp_scene_cfg  # noqa: E402
from manip_act.modular import ModularGrasp  # noqa: E402
from manip_act.perception import RindLocator  # noqa: E402
from manip_act.scene import build  # noqa: E402
from manip_act.record_demos import RECORD_SIZE, _shrink  # noqa: E402
from manip_act.run_expert import sample_item  # noqa: E402
from manip_act.grasp_v2 import GraspV2  # noqa: E402
from manip_act.perception_v2 import KeypointLocator  # noqa: E402

CONTROL_DT = 0.02


def start_server(sock):
    if os.path.exists(sock):
        os.remove(sock)
    cmd = [args.lerobot_py, "-m", "manip_act.policy_server", "--checkpoint", args.checkpoint, "--socket", sock,
           "--n_action_steps", str(args.n_action_steps)]
    log = open(os.path.join(args.out, "policy_server.log"), "w")
    proc = subprocess.Popen(cmd, cwd=FINAL_ENV, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(300):
        if os.path.exists(sock):
            break
        if proc.poll() is not None:
            raise RuntimeError("policy server died: see policy_server.log")
        time.sleep(1)
    time.sleep(0.5)
    return proc, Client(sock, family="AF_UNIX")


def pack(a):
    a = np.ascontiguousarray(a)
    return a.tobytes(), a.shape


def frame(rob, status):
    blank = np.zeros((1, 1, 3), np.uint8)
    wrist, front = rob.image("wrist_camera"), rob.image("camera")
    pad = lambda img, h, w: np.pad(img[:h, :w], ((0, h - min(h, img.shape[0])), (0, w - min(w, img.shape[1])), (0, 0)))  # noqa: E731
    w_img = (wrist.rgb[::2, ::2] if wrist.rgb.shape[1] > 320 else wrist.rgb) if wrist else blank
    top = np.concatenate([rob.view(), pad(w_img, 360, 320)], 1)
    bottom = pad(front.rgb[::2, ::2] if front else blank, 360, 960)
    img = PILImage.fromarray(np.concatenate([top, bottom], 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 960, 22], fill=(0, 0, 0))
    d.text((6, 5), status, fill=(255, 255, 255))
    return np.asarray(img)


def main():
    os.makedirs(args.out, exist_ok=True)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=TWIN_DT, render_interval=DECIM, device=args.device))
    scene = InteractiveScene(grasp_scene_cfg(item=args.item, clutter=args.clutter))
    sim.reset()
    rob = IsaacGraspTwin(sim, scene, os.path.join(FINAL_ENV, args.policy),
                         noise=TwinNoise.ideal() if args.ideal else TwinNoise(), seed=args.seed, clutter=args.clutter,
                         item=args.item, clutter_min_d=args.near_d)
    if args.controller == "policy":
        proc, conn = start_server(os.path.join("/tmp", f"policy_{os.getpid()}.sock"))
        conn.send(("info",))
        info = conn.recv()
    elif args.controller == "modular":
        model = build().compile()
        ctl = ModularGrasp(ArmIK(model), RindLocator(model, args.calib_mm, args.calib_deg, args.seed))
        info = {"type": "modular", "wrist": args.wrist}
    else:
        model = build().compile()
        ctl = GraspV2(model, KeypointLocator(model, args.calib_mm, args.calib_deg, args.seed), target=args.item)
        info = {"type": "modular2", "wrist": args.wrist, "item": args.item}
    log_dir = args.log_dir or os.path.join(args.out, "episodes")
    os.makedirs(log_dir, exist_ok=True)
    print("policy", info, flush=True)
    rng = np.random.default_rng(args.seed)
    rng_nav = np.random.default_rng([args.seed, 99])  # own stream: item poses stay identical across controllers
    rows, t_start = [], time.time()
    for ep in range(args.episodes):
        pose = sample_item(rng)
        if args.xy == "wide":  # draw from the wide area instead (same rng stream length per episode)
            pose = (float(rng.uniform(0.28, 0.62)), float(rng.uniform(-0.20, 0.20)), pose[2])
        lying = args.item == "red_paper_bag" and (args.bag_pose == "lying" or (args.bag_pose == "mixed" and rng.random() < 0.5))
        rob.reset(pose, lying=lying)
        repos = []
        if args.controller == "policy":
            conn.send(("reset",)); conn.recv()
        else:
            ctl.loc.new_calibration()
            if args.controller == "modular2":
                ctl.dump_dir = os.path.join(log_dir, f"ep{ep:03d}_frames")
            ctl.start(rob)
        all_events, all_plans, all_verify, all_est = [], [], [], []
        t0 = rob.now()
        frames, ms, queries, closes, lift_max, first_lift = [], [], 0, 0, 0.0, None
        g_prev = None
        body_log = []  # (t, x, y, z, roll, pitch, yaw, gripper cmd): how much the standing body sways (logging only)
        a = None
        first_truth, first_ground = rob.item_pose(), rob.ground_z()  # evaluation only: to score the perception
        for k in range(int(round(args.max_s / CONTROL_DT))):
            if args.controller == "policy":
                js = rob.joint_state()
                state = np.r_[js.pos[12:18], js.pos[18] + js.pos[19]].astype(np.float32)
                imgs = {}
                for c in ("camera", "wrist_camera"):
                    im = rob.image(c)
                    imgs[c] = pack(_shrink(im.rgb, RECORD_SIZE[c]) if im is not None
                                   else np.zeros((*RECORD_SIZE[c][::-1], 3), np.uint8))
                conn.send(("act", {"state": pack(state), "images": imgs}))
                a, t_ms, queried = conn.recv()
            else:
                if ctl.done and args.controller == "modular2" and ctl.result.get("status") == "REPOSITION" \
                        and len(repos) < args.max_repos:
                    # emulated navigation: move by the requested amount, hand back, the skill starts over
                    dx, dy, _ = ctl.result["reposition"]
                    repos.append([round(rob.now() - t0, 2), dx, dy])
                    all_events += [f"{t:.2f} {e}" for t, e in ctl.events]; all_plans += ctl.plans_log
                    all_verify += ctl.verify_log; all_est += ctl.estimates
                    # the walk lands +-3 cm / +-5 deg off (1 sigma 1.5 cm / 2.5 deg; ASSUMED until measured with nav)
                    err = (float(rng_nav.normal(0, 0.015)), float(rng_nav.normal(0, 0.015)), float(rng_nav.normal(0, math.radians(2.5))))
                    repos[-1] += [round(v, 3) for v in err]
                    rob.shift_item(dx, dy, nav_err=err)
                    ctl.start(rob)
                if ctl.done:  # finished (held, or out of attempts): keep the last command
                    a, t_ms, queried = a, 0.0, False
                else:
                    t = time.perf_counter()
                    n_est = len(ctl.estimates)
                    q, g, _ = ctl.act()
                    a, t_ms, queried = list(q) + [g], (time.perf_counter() - t) * 1000, len(ctl.estimates) > n_est
            ms.append(t_ms); queries += int(queried)
            if g_prev is not None and g_prev > 0.03 >= a[6]:
                closes += 1  # gripper commanded from open to closed: one grasp attempt
            g_prev = a[6]
            rob.send_arm(np.array(a[:6]), float(a[6]))
            rob.step()
            if k % 5 == 0:
                rp = rob.robot.data.root_pos_w[0].cpu().numpy(); w, x, y, z = rob.robot.data.root_quat_w[0].cpu().numpy()
                body_log.append([round(rob.now() - t0, 2), *np.round(rp, 4).tolist(),
                                 round(math.degrees(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))), 2),
                                 round(math.degrees(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))), 2),
                                 round(math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))), 2),
                                 round(float(a[6]), 3)])
            h = rob.item_height()
            lift_max = max(lift_max, h)
            if first_lift is None and h > 0.05:
                first_lift = round(rob.now() - t0, 2)
            if ep < args.videos and k % 2 == 0:
                frames.append(frame(rob, f"ep {ep}  t {rob.now() - t0:5.2f} s  grip cmd {a[6] * 1000:4.0f} mm  "
                                         f"attempts {closes}  lift {h * 100:4.1f} cm  queries {queries}"))
        # D435i runs (old and new pipeline alike): lowest point rose >= 5 cm under the gripper; legacy: the rind test
        ok = rob.lift_success() if args.wrist == "d435i" else rob.grasp_success()
        extra = {}
        if args.wrist == "d435i":  # why the judge said what it said (logging only)
            pw = rob.item.data.root_pos_w[0].cpu().numpy()
            judge = {"rise_m": round(rob.item_height() - getattr(rob, "height0", 0.0), 3),
                     "lowest_m": round(rob.item_lowest(), 3),
                     "xy_to_tcp_m": round(float(np.linalg.norm(pw[:2] - rob.tcp_world()[:2])), 3)}
        if args.controller == "modular":
            est = [(t, e) for t, e in ctl.estimates if e is not None]
            if est:
                xy, dyaw = ModularGrasp.error(est[0][1], first_truth)
                extra = {"perc_xy_err_mm": round(xy * 1000, 1), "perc_yaw_err_deg": round(dyaw, 1),
                         "perc_ground_err_mm": round((est[0][1]["ground"] - first_ground) * 1000, 1)}
            extra["events"] = [f"{t:.2f} {e}" for t, e in ctl.expert.events]
        if args.controller == "modular2":
            all_events += [f"{t:.2f} {e}" for t, e in ctl.events]; all_plans += ctl.plans_log
            all_verify += ctl.verify_log; all_est += ctl.estimates
            est = [(t, e) for t, e in all_est if e is not None]
            if est and not repos:
                xy, dyaw = ModularGrasp.error(est[0][1], first_truth)
                extra = {"perc_xy_err_mm": round(xy * 1000, 1), "perc_yaw_err_deg": round(dyaw, 1),
                         "perc_ground_err_mm": round((est[0][1]["ground"] - first_ground) * 1000, 1)}
            extra.update({"status": ctl.result.get("status"), "repositions": repos, "events": all_events,
                          "pose_class": est[0][1]["pose_class"] if est else None})
            json.dump({"episode": ep, "item": args.item, "lying": lying, "truth": [round(float(v), 4) for v in first_truth],
                       "estimates": all_est, "plans": all_plans, "verify": all_verify, "events": all_events,
                       "result": ctl.result, "repositions": repos, "success": bool(ok), "judge": judge, "body": body_log},
                      open(os.path.join(log_dir, f"ep{ep:03d}.json"), "w"), indent=1, default=str)
        extra["lying"] = lying
        extra["item_true"] = [round(float(v), 4) for v in first_truth]
        if args.clutter:
            extra["clutter"] = rob.clutter_info
        rows.append({**extra, "episode": ep, "item": [round(float(v), 4) for v in pose], "success": bool(ok),
                     "lift_max_m": round(lift_max, 4), "final_lift_m": round(rob.item_height(), 4),
                     "attempts": closes, "first_lift_s": first_lift, "queries": queries,
                     "infer_ms_p50": round(float(np.median(ms)), 2), "infer_ms_max": round(float(np.max(ms)), 1)})
        print(json.dumps(rows[-1]), f"{time.time() - t_start:.0f}s", flush=True)
        if frames:
            imageio.mimsave(os.path.join(args.out, f"eval_ep{ep:02d}.mp4"), frames, fps=25, macro_block_size=8)
    n = len(rows)
    summary = {"checkpoint": args.checkpoint, "policy": info, "seed": args.seed, "episodes": n,
               "success": sum(r["success"] for r in rows),
               "lifted_once": sum(r["lift_max_m"] > 0.05 for r in rows),
               "attempted": sum(r["attempts"] > 0 for r in rows),
               "retried": sum(r["attempts"] > 1 for r in rows), "rows": rows}
    json.dump(summary, open(os.path.join(args.out, "eval.json"), "w"), indent=1)
    print("RESULT", summary["success"], "/", n, "lifted_once", summary["lifted_once"], "attempted",
          summary["attempted"], "retried", summary["retried"], flush=True)
    if args.controller == "policy":
        conn.send(("close",))
        proc.wait(timeout=30)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)  # app.close() hangs after a camera run (see isaac_record.py)
