"""HIL robot side (Jetson): the A2 Pro deploy loop, exactly what will run on the robot except the transport.

Every 20 ms (absolute deadlines): take the newest LowState, run the leg policy (LegPolicyRunner, ONNX on the
CPU), send a LowCmd with the PD targets and gains. Velocity commands come from a scripted profile (stand,
straight, turns, slow, stop) within the policy's trained range.

Safety, as on the robot: no state for ``--state_timeout`` -> damping; tilt over 60 deg -> damping (latched);
non-finite targets -> damping; targets clipped to +-1 rad around the default pose.

    venv/bin/python scripts/hil_robot.py --sim 10.77.0.1 --seconds 60 --out hil_logs/run1
    --cpu_load 12   # also burn 12 cores (stress)
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from a2_twin.hil.protocol import MODE_DAMP, MODE_RUN, LowCmd  # noqa: E402
from a2_twin.hil.transport import robot_link  # noqa: E402
from a2_twin.platform.a2_policy import LegPolicyRunner, from_sdk, projected_gravity, to_sdk  # noqa: E402
from a2_twin.platform.profiles import A2_PRO  # noqa: E402
from a2_twin.robots.a2 import A2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--sim", default="10.77.0.1", help="simulator (PC) address")
ap.add_argument("--policy", default=A2_PRO.leg_policy)
ap.add_argument("--seconds", type=float, default=60.0)
ap.add_argument("--state_timeout", type=float, default=0.05)
ap.add_argument("--cpu_load", type=int, default=0, help="busy processes to start (stress)")
ap.add_argument("--threads", type=int, default=1, help="onnxruntime intra-op threads")
ap.add_argument("--exit_after_stale", type=float, default=0.0,
                help="end the run once no state has arrived for this long (s) after the start (0 = run --seconds)")
ap.add_argument("--cmd_from_sim", action="store_true",
                help="velocity commands from the simulator's route harness (LowState.nav_cmd) instead of PROFILE")
ap.add_argument("--transport", choices=("udp", "dds"), default="udp",
                help="dds: Unitree rt/lowstate / rt/lowcmd over CycloneDDS, as on the robot (a2_twin/hil/transport.py)")
ap.add_argument("--dds_iface", default="", help="network interface for DDS (Jetson HIL: eno1; robot: eth0)")
ap.add_argument("--dds_domain", type=int, default=0)
ap.add_argument("--out", default="hil_logs/run")
args = ap.parse_args()

# (start s, vx, vy, wz): the stack's velocity commands, inside v4's trained range
PROFILE = [(0.0, 0.0, 0.0, 0.0), (2.0, 0.6, 0.0, 0.0), (10.0, 0.6, 0.0, 0.4), (16.0, 0.6, 0.0, -0.4),
           (22.0, 0.3, 0.0, 0.0), (28.0, 0.9, 0.0, 0.0), (34.0, 0.6, 0.15, 0.0), (38.0, 0.0, 0.0, 0.0),
           (41.0, 0.6, 0.0, 0.2), (55.0, 0.0, 0.0, 0.0)]
KP = np.tile([100.0, 100.0, 150.0], 4).astype(np.float32)  # SDK order: per leg hip, thigh, calf
KD = np.tile([4.0, 4.0, 6.0], 4).astype(np.float32)


def velocity_at(t: float) -> np.ndarray:
    cur = PROFILE[0]
    for p in PROFILE:
        if t >= p[0]:
            cur = p
    return np.array(cur[1:], np.float32)


def burn(stop):
    x = 0.0
    while not stop.is_set():
        x = math.sin(x + 1.0)


def main():
    os.makedirs(args.out, exist_ok=True)
    stop = mp.Event()
    hogs = [mp.Process(target=burn, args=(stop,), daemon=True) for _ in range(args.cpu_load)]
    for h in hogs:
        h.start()
    import onnxruntime as ort

    runner = LegPolicyRunner(args.policy)
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    runner.session = ort.InferenceSession(args.policy, so, providers=["CPUExecutionProvider"])
    link = robot_link(args.transport, sim=args.sim, domain=args.dds_domain, iface=args.dds_iface)
    default_sdk = to_sdk(runner.default).astype(np.float32)
    period = A2.control_dt
    state, state_wall = None, None
    started, latched_damp, damp_reason = None, False, ""
    seq = 0
    infer, jitter, cycle_used, send_t = [], [], [], []
    stale_cycles = 0
    t0 = time.perf_counter()
    next_t = t0
    while time.perf_counter() - t0 < args.seconds + 5.0:
        now = time.perf_counter()
        if now < next_t:  # sleep to ~0.5 ms before the deadline, then spin
            if next_t - now > 0.0007:
                time.sleep(next_t - now - 0.0005)
            while time.perf_counter() < next_t:
                pass
        wake = time.perf_counter()
        jitter.append(wake - next_t)
        next_t += period
        s = link.poll()  # newest state since the last cycle
        if s is not None and (state is None or s.seq > state.seq):
            state, state_wall = s, wake
        if state is None:
            continue  # simulator not up yet
        if started is None:
            started = wake
            runner.reset()
        t = wake - started
        if t > args.seconds:
            break
        age = wake - state_wall  # since the newest state was read (a stalled simulator / link shows up here)
        cmd_vel = state.nav_cmd.astype(np.float32) if args.cmd_from_sim else velocity_at(t)
        mode = MODE_RUN
        if args.exit_after_stale > 0 and age > args.exit_after_stale:
            break  # the simulator has finished
        if age > args.state_timeout:
            stale_cycles += 1
            mode = MODE_DAMP
        gravity = projected_gravity(state.quat)
        if not latched_damp and gravity[2] > -math.cos(math.radians(60)):
            latched_damp, damp_reason = True, f"tilt at {t:.2f} s"
        q = from_sdk(state.q)
        dq = from_sdk(state.dq)
        c0 = time.perf_counter()
        target = runner.step(cmd_vel, state.gyro, state.quat, q, dq, hint=state.hint if runner.extra else None)
        infer.append(time.perf_counter() - c0)
        if not np.all(np.isfinite(target)):
            latched_damp, damp_reason = True, f"non-finite target at {t:.2f} s"
        target = np.clip(target, runner.default - 1.0, runner.default + 1.0)
        if latched_damp:
            mode = MODE_DAMP
        cmd = LowCmd(seq, state.seq, time.perf_counter(), to_sdk(target).astype(np.float32) if mode == MODE_RUN
                     else default_sdk, KP, KD, cmd_vel, mode)
        s0 = time.perf_counter()
        link.send(cmd)
        send_t.append(time.perf_counter() - s0)
        seq += 1
        cycle_used.append(time.perf_counter() - wake)
    stop.set()
    ms = lambda a, p: round(1000 * float(np.percentile(np.abs(a), p)), 3)  # noqa: E731
    res = {"cycles": seq, "rate_hz": round(seq / max(1e-9, time.perf_counter() - (started or t0)), 2),
           "inference_ms_p50_p99_max": [ms(infer, 50), ms(infer, 99), ms(infer, 100)] if infer else None,
           "cycle_work_ms_p50_p99_max": [ms(cycle_used, 50), ms(cycle_used, 99), ms(cycle_used, 100)] if cycle_used else None,
           "wake_jitter_ms_p50_p99_max": [ms(jitter, 50), ms(jitter, 99), ms(jitter, 100)],
           "send_ms_p50_p99_max": [ms(send_t, 50), ms(send_t, 99), ms(send_t, 100)] if send_t else None,
           "transport": args.transport, "stale_cycles": stale_cycles, "damping": damp_reason or None, "cpu_load": args.cpu_load,
           "ort_threads": args.threads, "policy": os.path.basename(args.policy)}
    with open(os.path.join(args.out, "robot.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("HIL_ROBOT", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
