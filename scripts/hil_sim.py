"""HIL simulator side (PC, CPU only): the A2 Pro in MuJoCo with exactly the training physics, real time.

The model is compiled by mjlab from the training config (same MJCF, actuators, armature, solver), flat ground, with
the final's AIRBOT Play + G2 on the back (folded, held by its own servos; ``--no_arm`` for the bare A2).
Every 5 ms physics step it sends a LowState to the robot computer and applies the newest LowCmd (PD targets and
gains, as Unitree's motor drivers do). Before the first command it holds the default standing pose; if commands
stop for ``--cmd_timeout`` it switches to damping, like a robot whose controller died.

``--extra_delay_ms`` / ``--extra_jitter_ms`` hold incoming commands back (network / driver delay injection
without root). Logs round-trip times (state sent -> command computed from it applied), tracking and falls.

    PYTHONPATH=training python scripts/hil_sim.py --robot 10.77.0.27 --seconds 60 --out outputs/hil/run1
"""
import argparse
import json
import math
import os
import socket
import sys
import time
from collections import deque

import mujoco
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "training"))

from a2_twin.hil.protocol import CMD_PORT, CMD_SIZE, MODE_DAMP, STATE_PORT, LowCmd, LowState  # noqa: E402
from a2_twin.platform.a2_policy import SDK_TO_POLICY, default_joint_pos  # noqa: E402
from a2_twin.platform.timing import RealtimePacer  # noqa: E402
from a2_twin.robots.a2 import A2, JOINTS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--robot", default="10.77.0.27", help="robot computer (Jetson) address")
ap.add_argument("--seconds", type=float, default=60.0)
ap.add_argument("--cmd_timeout", type=float, default=0.1)
ap.add_argument("--extra_delay_ms", type=float, default=0.0)
ap.add_argument("--extra_jitter_ms", type=float, default=0.0)
ap.add_argument("--viewer", action="store_true", help="MuJoCo passive viewer (needs a display)")
ap.add_argument("--no_arm", action="store_true", help="the A2 without its AIRBOT Play + G2")
ap.add_argument("--out", default="outputs/hil/run")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()


def build_model() -> mujoco.MjModel:
    from mjlab.scene import Scene

    from a2_supermimic.env_cfg import a2_velocity_env_cfg

    cfg = a2_velocity_env_cfg(terrain=False, play=True, arm=not args.no_arm)
    m = Scene(cfg.scene, device="cpu").compile()
    o, mc = m.opt, cfg.sim.mujoco
    o.timestep = mc.timestep
    o.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{mc.integrator.upper()}")
    o.cone = getattr(mujoco.mjtCone, f"mjCONE_{mc.cone.upper()}")
    o.solver = getattr(mujoco.mjtSolver, f"mjSOL_{mc.solver.upper()}")
    o.iterations, o.ls_iterations, o.tolerance, o.impratio = mc.iterations, mc.ls_iterations, mc.tolerance, mc.impratio
    return m


def main():
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    m = build_model()
    d = mujoco.MjData(m)
    dt = m.opt.timestep
    # SDK motor i -> joint name -> qpos / dof address and actuator id
    sdk_joints = [JOINTS[k] for k in SDK_TO_POLICY]
    jid = [m.joint("robot/" + n).id for n in sdk_joints]
    qadr = np.array([m.jnt_qposadr[j] for j in jid])
    vadr = np.array([m.jnt_dofadr[j] for j in jid])
    act = np.array([m.actuator("robot/" + n).id for n in sdk_joints])
    kp0, kd0 = m.actuator_gainprm[act, 0].copy(), -m.actuator_biasprm[act, 2].copy()
    default_sdk = default_joint_pos()[SDK_TO_POLICY]
    base = m.body("robot/base_link").id
    imu_site = m.site("robot/imu").id
    d.qpos[2] = A2.stand_height + 0.02
    d.qpos[3:7] = (1, 0, 0, 0)
    d.qpos[qadr] = default_sdk
    mujoco.mj_forward(m, d)

    def set_pd(q, kp, kd):
        m.actuator_gainprm[act, 0] = kp
        m.actuator_biasprm[act, 1] = -kp
        m.actuator_biasprm[act, 2] = -kd
        d.ctrl[act] = q

    set_pd(default_sdk, kp0, kd0)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("0.0.0.0", CMD_PORT))
    rx.setblocking(False)
    viewer = None
    if args.viewer:
        from mujoco import viewer as mj_viewer
        viewer = mj_viewer.launch_passive(m, d)
    sent_wall = {}  # state seq -> wall time sent
    held = deque()  # (release wall time, cmd): injected delay
    pacer = RealtimePacer()
    seq = 0
    last_cmd, last_cmd_wall, first_cmd_t = None, None, None
    rtt, cmd_ages, log = [], [], []
    falls, mode_damp_t, stale_events, was_stale = [], 0.0, 0, False
    acc = np.zeros(3)
    prev_v = np.zeros(3)
    t = 0.0
    while t < args.seconds:
        now = time.perf_counter()
        while True:  # all arrived commands
            try:
                b, _ = rx.recvfrom(4096)
            except BlockingIOError:
                break
            if len(b) != CMD_SIZE:
                continue
            c = LowCmd.unpack(b)
            delay = (args.extra_delay_ms + abs(rng.normal(0, args.extra_jitter_ms))) / 1000 if args.extra_delay_ms or \
                args.extra_jitter_ms else 0.0
            held.append((now + delay, c))
        while held and held[0][0] <= now:
            c = held.popleft()[1]
            if last_cmd is None or c.seq > last_cmd.seq:
                last_cmd, last_cmd_wall = c, now
                if first_cmd_t is None:
                    first_cmd_t = t
                if c.state_seq in sent_wall:
                    rtt.append(now - sent_wall[c.state_seq])
        stale = last_cmd is not None and now - last_cmd_wall > args.cmd_timeout
        if stale and not was_stale:
            stale_events += 1
        was_stale = stale
        if last_cmd is None:
            set_pd(default_sdk, kp0, kd0)  # standing, waiting for the controller
        elif stale or last_cmd.mode == MODE_DAMP:
            set_pd(d.qpos[qadr], np.zeros(12), np.full(12, 2.0))
            mode_damp_t += dt
        else:
            set_pd(last_cmd.q, last_cmd.kp, last_cmd.kd)
        mujoco.mj_step(m, d)
        t += dt
        # IMU (ideal here; the realism layer belongs to the robot side's sensors) and motors, SDK order
        R = d.xmat[base].reshape(3, 3)
        v_w = d.qvel[0:3].copy()  # free joint: linear velocity in the world frame
        acc = (v_w - prev_v) / dt
        prev_v = v_w
        st = LowState(seq, t, time.perf_counter(), d.xquat[base].astype(np.float32),
                      d.qvel[3:6].astype(np.float32),  # free joint angular velocity is in the body frame
                      (R.T @ (acc + np.array([0, 0, 9.81]))).astype(np.float32),
                      d.qpos[qadr].astype(np.float32), d.qvel[vadr].astype(np.float32),
                      d.actuator_force[act].astype(np.float32))
        sent_wall[seq] = st.wall
        sent_wall.pop(seq - 400, None)
        tx.sendto(st.pack(), (args.robot, STATE_PORT))
        seq += 1
        if seq % 4 == 0:
            v_b = R.T @ v_w
            tilt = math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1))))
            cv = last_cmd.cmd_vel if last_cmd is not None else np.zeros(3)
            active = last_cmd is not None and not stale and last_cmd.mode != MODE_DAMP  # the robot side in control
            log.append((t, *cv, v_b[0], v_b[1], d.qvel[5], d.qpos[2], tilt, active))
            if active and tilt > 60 and (not falls or t - falls[-1] > 3.0):
                falls.append(t)
        if viewer is not None and seq % 8 == 0:
            viewer.sync()
        pacer.wait(t)
    L = np.array(log)
    np.save(os.path.join(args.out, "track.npy"), L)
    # tracking while in control and moving, 1 s after each command change (the policy needs time to respond)
    changed = np.r_[True, np.any(np.diff(L[:, 1:4], axis=0) != 0, axis=1)]
    settle = np.zeros(len(L), bool)
    for i in np.flatnonzero(changed):
        settle[i:i + 25] = True
    moving = (L[:, 9] > 0) & (L[:, 1] > 0.25) & ~settle
    rt = np.array(rtt) * 1000 if rtt else np.zeros(1)
    res = {"seconds": args.seconds, "first_command_at_s": first_cmd_t, "commands_applied": len(rtt),
           "round_trip_ms_p50_p95_p99_max": [round(float(np.percentile(rt, p)), 2) for p in (50, 95, 99, 100)],
           "extra_delay_ms": args.extra_delay_ms, "extra_jitter_ms": args.extra_jitter_ms,
           "stale_events": stale_events, "damping_s": round(mode_damp_t, 2), "falls_at_s": [round(x, 2) for x in falls], "in_control_s": round(float(L[:, 9].sum()) * 4 * dt, 1),
           "vx_tracking_err_mps": round(float(np.mean(np.abs(L[moving, 4] - L[moving, 1]))), 3) if moving.any() else None,
           "wz_tracking_err_rps": round(float(np.mean(np.abs(L[moving, 6] - L[moving, 3]))), 3) if moving.any() else None,
           "distance_m": round(float(np.hypot(*d.qpos[:2])), 2), "pacing": pacer.stats(t),
           "arm": None if args.no_arm else "AIRBOT Play + G2 (folded)", "mass_kg": round(float(m.body_mass.sum()), 2)}
    with open(os.path.join(args.out, "sim.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("HIL_SIM", json.dumps(res), flush=True)


main()
