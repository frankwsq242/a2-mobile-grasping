"""Robot abstraction (a2_twin/platform): profiles, the A2 leg-policy runner, the kinematic test robot."""
import math
import os

import numpy as np
import pytest

from a2_twin.platform import A2_PRO, A2W_PRO, get_profile
from a2_twin.platform.a2_policy import (FRAME, LegPolicyRunner, default_joint_pos, from_sdk, projected_gravity,
                                           to_sdk)
from a2_twin.platform.kinematic import KinematicRobot
from a2_twin.robots.a2 import A2, JOINTS

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ONNX = os.path.join(ROOT, "results/a2_policy/policy_v4.onnx")


def test_profiles():
    assert get_profile("a2_pro") is A2_PRO and get_profile("a2w_pro") is A2W_PRO
    with pytest.raises(KeyError):
        get_profile("go2")
    for p in (A2_PRO, A2W_PRO):
        assert set(p.sensors) == {"camera", "front_lidar", "rear_lidar"}
        for lo, hi in p.cmd_limits.values():
            assert lo <= 0.0 <= hi
    assert A2_PRO.sensors["front_lidar"] == A2.front_lidar
    assert A2_PRO.locomotion == "leg_policy" and A2W_PRO.locomotion == "sport_mode"
    assert len(A2W_PRO.wheel_joints) == 4 and not A2_PRO.wheel_joints


def test_default_pose_and_sdk_order():
    q = default_joint_pos()
    assert q[JOINTS.index("FL_hip_joint")] == -0.1 and q[JOINTS.index("RR_hip_joint")] == 0.1
    assert np.all(q[1::3] == 0.9) and np.all(q[2::3] == -1.8)
    names = np.array(JOINTS)
    assert list(to_sdk(names)[:3]) == ["FR_hip_joint", "FR_thigh_joint", "FR_calf_joint"]
    assert list(to_sdk(names)[6:9]) == ["RR_hip_joint", "RR_thigh_joint", "RR_calf_joint"]
    x = np.arange(12.0)
    assert np.array_equal(from_sdk(to_sdk(x)), x)


def test_projected_gravity():
    assert np.allclose(projected_gravity((1, 0, 0, 0)), (0, 0, -1))
    # pitched nose-down by 30 deg: gravity has a forward (+x) component in the body frame
    a = math.radians(30)
    g = projected_gravity((math.cos(a / 2), 0, math.sin(a / 2), 0))
    assert np.allclose(g, (math.sin(a), 0, -math.cos(a)))
    # yaw does not change it
    assert np.allclose(projected_gravity((math.cos(0.7), 0, 0, math.sin(0.7))), (0, 0, -1))


@pytest.mark.skipif(not os.path.exists(ONNX), reason="policy ONNX not in results/")
def test_leg_policy_runner():
    pytest.importorskip("onnxruntime")
    r = LegPolicyRunner(ONNX)
    assert r.history == 5
    q0, z = default_joint_pos(), np.zeros(12)
    still = r.observation((0.0, 0.0, 0.0), (0, 0, 0), (1, 0, 0, 0), q0, z)
    assert still.shape == (FRAME,) and np.allclose(still[9:11], 0.0)  # no gait phase while standing
    walk = r.observation((0.6, 0.0, 0.0), (0, 0, 0), (1, 0, 0, 0), q0, z)
    assert np.allclose(walk[9:11], (0.0, 1.0))  # clock 0: sin 0, cos 1
    target = r.step((0.6, 0.0, 0.0), (0, 0, 0), (1, 0, 0, 0), q0, z)
    assert np.allclose(r.buf, r.buf[0])  # first frame fills every slot
    assert target.shape == (12,) and np.all(np.abs(target - q0) < 3.0)
    for _ in range(10):  # closed loop on a frozen robot: the targets stay finite
        target = r.step((0.6, 0.0, 0.0), (0, 0, 0), (1, 0, 0, 0), q0, z)
    assert np.all(np.isfinite(target)) and r.clock == pytest.approx(11 * A2.control_dt)
    assert np.allclose(target, q0 + A2.action_scale * r.last_action, atol=1e-6)
    prev = r.last_action.copy()
    r.step((0.6, 0.0, 0.0), (0, 0, 0), (1, 0, 0, 0), q0, z)
    assert np.allclose(r.buf[-1, 35:47], prev)  # the newest frame's last-action slot is the previous output
    r.reset()
    assert r.buf is None and r.clock == 0.0 and not r.last_action.any()


def test_kinematic_robot_follows_and_clips():
    rob = KinematicRobot(A2_PRO, noise=None)
    sent = rob.send_velocity(5.0, 1.0, -3.0)
    assert sent == (1.0, 0.25, -0.8)  # A2 Pro limits: what policy v6c tracks well
    assert rob.send_velocity(-1.0, 0, 0)[0] == -0.15
    assert rob.send_velocity(float("nan"), 0, 0) == (0.0, 0.0, 0.0)
    for _ in range(100):  # 2 s straight at 0.5 m/s
        rob.send_velocity(0.5, 0.0, 0.0)
        rob.step(0.02)
    od = rob.odometry()
    assert od.source == "sim" and 0.7 < od.x < 1.0 and abs(od.y) < 1e-6
    rob.reset_odometry()
    assert rob.odometry().x == 0.0


def test_kinematic_robot_stops_on_stale_command_and_arm():
    rob = KinematicRobot(A2W_PRO, noise=None)
    rob.send_velocity(0.8, 0.0, 0.0)
    for _ in range(100):  # no new command for 2 s: the 0.5 s timeout stops it
        rob.step(0.02)
    assert abs(rob.vel[0]) < 0.05
    with pytest.raises(RuntimeError):
        rob.send_arm(np.zeros(6), 0.0)  # the A2W profile has no arm (yet)
    a2 = KinematicRobot(A2_PRO)
    a2.send_arm(np.zeros(6), 1.0)
    assert a2.arm_target["gripper"] == A2_PRO.arm.gripper_max
    with pytest.raises(ValueError):
        a2.send_arm(np.zeros(8), 0.0)


def test_compute_accounting_charges_planner_time():
    from a2_twin.platform.timing import ComputeAccounting

    fast = KinematicRobot(A2_PRO, noise=None)
    slow = KinematicRobot(A2_PRO, noise=None, compute=ComputeAccounting(fixed=0.3))
    for rob in (fast, slow):
        for _ in range(100):  # 2 s straight, then the stack decides to turn
            rob.send_velocity(0.6, 0.0, 0.0)
            rob.step(0.02)
        t_decide = rob.now()
        rob.send_velocity(0.6, 0.0, 0.5)
        rob.step(0.02)
        assert rob.now() >= t_decide + (0.3 if rob is slow else 0.02) - 1e-9
        while rob.vel[2] < 0.25:
            rob.step(0.02)
        rob.turn_started = rob.now() - t_decide
    # the 300 ms planner starts turning ~0.3 s later and has driven ~0.18 m further straight by then
    assert slow.turn_started - fast.turn_started == pytest.approx(0.3, abs=0.03)
    assert slow.compute.stats()["n"] == 100  # the very first command (before any step) is not charged


def test_compute_accounting_measures_wall_time():
    from a2_twin.platform.timing import ComputeAccounting

    wall = [0.0]
    acc = ComputeAccounting(scale=3.0, clock=lambda: wall[0])
    assert acc.command_time(1.0) == 1.0  # before the first release: immediate
    acc.released(1.0)
    wall[0] = 0.05  # the stack thought for 50 ms on this PC; 3x slower on the Jetson
    assert acc.command_time(1.0) == pytest.approx(1.15) and acc.busy_until == pytest.approx(1.15)
    assert ComputeAccounting(scale=0.0).command_time(2.0) == 2.0


def test_realtime_pacer():
    from a2_twin.platform.timing import RealtimePacer

    wall, slept = [100.0], []
    pacer = RealtimePacer(clock=lambda: wall[0], sleep=lambda s: slept.append(s))
    assert pacer.wait(0.0) == 0.0
    wall[0] += 0.005  # sim ran 20 ms in 5 ms of wall time: sleep 15 ms
    pacer.wait(0.02)
    assert slept[-1] == pytest.approx(0.015)
    wall[0] += 0.015 + 0.05  # next 20 ms of sim took 50 ms: behind
    assert pacer.wait(0.04) == pytest.approx(0.03)
    assert pacer.behind_steps == 1 and pacer.stats(0.04)["real_time_factor"] < 1.0


def test_a2_pro_leg_policy_file():
    from a2_twin.platform.profiles import A2_PRO
    path = os.path.join(ROOT, A2_PRO.leg_policy)
    assert os.path.isfile(path)
    runner = LegPolicyRunner(path)
    t = runner.step(np.array([-0.15, 0.25, 0.8], np.float32), np.zeros(3), np.array([1.0, 0, 0, 0]),
                    runner.default.copy(), np.zeros(12))
    assert t.shape == (12,) and np.all(np.isfinite(t))
    assert A2_PRO.cmd_limits["vx"][0] < 0  # v6c backs off


def test_airbot_arm_profile_and_gripper():
    from a2_twin.robots.a2 import G2_FINGER_MAX, g2_fingers
    assert A2_PRO.arm.model.startswith("AIRBOT") and A2_PRO.arm.gripper_max == 0.06
    assert g2_fingers(0.05) == (0.025, 0.025)
    assert g2_fingers(1.0) == (0.03, 0.03) and g2_fingers(-1.0) == (0.0, 0.0)
    assert 0.03 <= G2_FINGER_MAX
    rob = KinematicRobot(A2_PRO, noise=None)
    rob.send_arm(np.array([5.0, 5.0, -5.0, 0.0, 0.0, 0.0]), 0.5)  # outside the AIRBOT limits
    q = rob.arm_target["q"]
    assert np.allclose(q[:3], [2.0944, 0.17453, -0.087266]) and rob.arm_target["gripper"] == 0.06
