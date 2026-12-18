"""Per-robot numbers the upper stack needs (sensor mounts, size, command limits, arm), one profile per robot.

Navigation and perception code reads these instead of hard-coding a robot: the same code runs on the A2W Pro
(test robot, Hong Kong) and the A2 Pro (final). Change a number here, not in the stack.

A2 Pro: from a2_twin/robots/a2.py (URDF mounts, product sheet). A2W Pro: no URDF or spec sheet in hand
(2026-11-09); every A2W number is ASSUMED = A2 Pro until measured on the robot (check list in
docs/robot_interface.md).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional, Tuple

from ..robots.a2 import A2, AIRBOT_JOINT_LIMITS, ARM_JOINTS, G2_OPENING_MAX, JOINTS, SensorMount


@dataclass(frozen=True)
class ArmProfile:
    model: str
    mount: Tuple[float, float, float]  # arm base in the body frame, m
    joints: Tuple[str, ...]  # arm joints without the gripper
    gripper_max: float  # m, full opening
    limits: Optional[Tuple[Tuple[float, float], ...]] = None  # rad per joint; send_arm clips to these


@dataclass(frozen=True)
class RobotProfile:
    name: str
    locomotion: str  # "leg_policy": the team's ONNX policy; "sport_mode": the vendor's velocity controller
    size: Tuple[float, float, float]  # standing length, width, height, m (footprint for planning)
    mass: float  # kg
    sensors: Dict[str, SensorMount]  # "camera", "front_lidar", "rear_lidar"
    cmd_limits: Dict[str, Tuple[float, float]]  # what send_velocity clips to: vx, vy (m/s), wz (rad/s)
    max_step: float  # highest step (m) the locomotion is known to climb; the planner treats taller as a wall
    odometry_source: str  # what odometry() is built from
    leg_joints: Tuple[str, ...] = JOINTS
    wheel_joints: Tuple[str, ...] = ()
    arm: Optional[ArmProfile] = None
    cmd_timeout: float = 0.5  # s without a command -> the backend stops the robot
    leg_policy: str = ""  # ONNX leg policy (relative to final_env/) for locomotion == "leg_policy"
    lidar_hz: float = A2.lidar_hz
    camera_hz: float = A2.camera_hz
    camera_resolution: Tuple[int, int] = A2.camera_resolution
    camera_hfov_deg: float = A2.camera_hfov_deg
    notes: str = ""


_A2_SENSORS = {"camera": A2.camera, "front_lidar": A2.front_lidar, "rear_lidar": A2.rear_lidar}

PIPER = ArmProfile("AgileX PiPER (ASSUMED)", (0.10, 0.0, 0.095), ARM_JOINTS[:6], 0.07)
# the final's arm (lent by the organisers with the A2 Pro): 6 axes, 3.78 kg, 1.5 kg payload, 647 mm reach; G2 gripper
# 0-60 mm, 20 N. Joint limits J1 -180..120 deg, J2 -170..10, J3 -5..180, J4 / J6 +-172.5, J5 +-101. Mount ASSUMED.
AIRBOT = ArmProfile("AIRBOT Play + G2", (0.10, 0.0, 0.095), ARM_JOINTS[:6], G2_OPENING_MAX, AIRBOT_JOINT_LIMITS)

A2_PRO = RobotProfile(
    name="a2_pro",
    locomotion="leg_policy",
    size=(0.82, 0.44, 0.57),
    mass=A2.mass,
    sensors=_A2_SENSORS,
    # policy ft2 (2026-11-17): the v6c teacher's blind student, distilled under leg friction, then fine-tuned with PPO
    # with the action std floored at 0.2 (training/a2_supermimic/finetune.py, training/run_ft2.sh). Isaac seeded
    # sweep, 0-25 ms delay, two seed sets: stairs up (Section A 60-74 m) 100 / 100 (v6c 81 / 100), Section C
    # 100 / 100 (v6c 92 / 100); Isaac + Jetson HIL 18 / 18 (v6c 15 / 18) (docs/hil.md "ft2"). Commands as v6c
    # (vx -0.3-1.0, |vy| <= 0.3, |wz| <= 1.0); mjlab tracking (results/a2_policy/eval_ft2_nav.txt): back off ~50 %
    # (-0.3 -> -0.15), side-step ~73 %, turn ~86 %
    cmd_limits={"vx": (-0.15, 1.0), "vy": (-0.25, 0.25), "wz": (-0.8, 0.8)},
    # 15 cm stairs only so far (Isaac Sections A and C); v4 is the fallback above 15 cm
    max_step=0.15,
    odometry_source="leg",
    arm=AIRBOT,
    leg_policy="results/a2_policy/policy_a2_ft2.onnx",  # v6c is the previous; v4 (policy_v4.onnx) stays the stairs fallback
    notes="final robot; leg policy ft2 (results/a2_policy, docs/hil.md)",
)

A2W_PRO = replace(
    A2_PRO,
    name="a2w_pro",
    locomotion="sport_mode",
    # ASSUMED: same body and sensors as the A2 Pro, a wheel at each foot; sport mode accepts more than our
    # policy, capped here for the test week
    wheel_joints=tuple(f"{leg}_foot_joint" for leg in ("FL", "FR", "RL", "RR")),  # ASSUMED names
    cmd_limits={"vx": (-0.5, 1.0), "vy": (-0.3, 0.3), "wz": (-1.0, 1.0)},
    max_step=0.10,  # ASSUMED: unknown until tried; conservative
    odometry_source="sport_mode",
    arm=None,  # ASSUMED: unknown whether the test robot carries an arm
    notes="test robot (Hong Kong); every number ASSUMED = A2 Pro until measured",
)

PROFILES = {p.name: p for p in (A2_PRO, A2W_PRO)}


def get_profile(name: str) -> RobotProfile:
    try:
        return PROFILES[name]
    except KeyError:
        raise KeyError(f"unknown robot {name!r}; known: {sorted(PROFILES)}") from None
