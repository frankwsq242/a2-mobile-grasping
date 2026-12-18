"""Unitree A2 Pro: the team's robot (owner, 2026-11-06). Simulator-free numbers used by the Isaac config.

Sources:
- URDF + meshes: unitreerobotics/unitree_ros ``robots/a2_description`` (BSD-3, vendored in assets/robots/).
- Actuators, default pose, control rate, observation and action layout: unitreerobotics/unitree_rl_mjlab
  (``src/assets/robots/unitree_a2/a2_constants.py`` and ``deploy/robots/a2/config/policy/velocity/v0/params/
  deploy.yaml``, Apache-2.0). Training with the same layout lets a policy run on Unitree's deploy code unchanged.
- Product sheet (A2 Pro): dual 3D LiDAR (front + rear), HD front camera, ~37 kg with batteries,
  820 x 440 x 570 mm standing, 25 kg payload, ~5 m/s top speed.

A2 is a multi-legged robot: Section A checkpoints count x1.0 (GUIDE category rule).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Tuple

CATEGORY = "multi"  # multi-legged: > 2 load-bearing contacts
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = tuple(f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf"))
FEET = tuple(f"{leg}_foot" for leg in LEGS)
# Unitree SDK motor order (FR, FL, RR, RL) as used by deploy.yaml: sdk index of each JOINTS entry
SDK_ORDER = ("FR", "FL", "RR", "RL")


@dataclass(frozen=True)
class ActuatorGroup:
    joints: str  # regex
    stiffness: float  # N m / rad
    damping: float  # N m s / rad
    effort_limit: float  # N m
    velocity_limit: float  # rad / s (URDF)
    armature: float = 0.03


@dataclass(frozen=True)
class SensorMount:
    link: str  # parent link in the URDF
    pos: Tuple[float, float, float]  # in the base frame
    forward: Tuple[float, float, float]  # optical / scan axis in the base frame


@dataclass(frozen=True)
class A2Spec:
    urdf: str = "assets/robots/a2_description/urdf/a2.urdf"  # relative to final_env/
    mass: float = 37.0  # with batteries (product sheet; URDF base 19.7 kg + legs)
    stand_height: float = 0.34  # base height in the default pose, measured in Isaac (scripts/isaac_check_a2.py)
    default_joint_pos: Dict[str, float] = field(default_factory=lambda: {
        ".*thigh_joint": 0.9, ".*calf_joint": -1.8, ".*R_hip_joint": 0.1, ".*L_hip_joint": -0.1})
    actuators: Tuple[ActuatorGroup, ...] = (
        ActuatorGroup(".*_hip_joint", 100.0, 4.0, 120.0, 22.0),
        ActuatorGroup(".*_thigh_joint", 100.0, 4.0, 120.0, 22.0),
        ActuatorGroup(".*_calf_joint", 150.0, 6.0, 180.0, 14.67),
    )
    control_dt: float = 0.02  # 50 Hz policy (deploy.yaml step_dt)
    action_scale: float = 0.25  # joint position offsets around the default pose
    # deploy.yaml observation order (each term history 1): base angular velocity (3), projected gravity (3),
    # velocity command (3), gait phase sin/cos (period 0.6 s, 2), joint pos - default (12), joint vel (12),
    # last action (12) = 47. No base linear velocity, no global pose: proprioception only.
    policy_obs: Tuple[Tuple[str, int], ...] = (("base_ang_vel", 3), ("projected_gravity", 3),
                                               ("velocity_commands", 3), ("gait_phase", 2), ("joint_pos_rel", 12),
                                               ("joint_vel_rel", 12), ("last_action", 12))
    gait_period: float = 0.6
    command_ranges: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        "lin_vel_x": (-1.0, 2.0), "lin_vel_y": (-1.0, 1.0), "ang_vel_z": (-1.0, 1.0)})
    # sensors (URDF frames; the rear LiDAR is defined relative to the front one, resolved here)
    camera: SensorMount = SensorMount("camera_link", (0.3381, 0.0336, 0.0525), (1.0, 0.0, 0.0))
    front_lidar: SensorMount = SensorMount("front_lidar_link", (0.3377, 0.0, 0.0813), (1.0, 0.0, 0.0))
    rear_lidar: SensorMount = SensorMount("rear_lidar_link", (-0.2800, 0.0, 0.0873), (-1.0, 0.0, 0.0))
    camera_resolution: Tuple[int, int] = (1280, 720)  # ASSUMED (product sheet: "HD camera")
    camera_hfov_deg: float = 90.0  # ASSUMED
    # ASSUMED: hemispherical 3D LiDARs (Unitree L2 class: 360 deg around the scan axis x 96 deg), 10 Hz
    lidar_channels: int = 32
    lidar_hfov_deg: float = 96.0  # either side of the scan axis
    lidar_vfov_deg: Tuple[float, float] = (-60.0, 70.0)
    lidar_res_deg: float = 2.0
    lidar_max_range: float = 30.0
    lidar_hz: float = 10.0
    camera_hz: float = 15.0


A2 = A2Spec()


def obs_dim(spec: A2Spec = A2) -> int:
    return sum(n for _, n in spec.policy_obs)


# A2 Pro + AgileX PiPER 6-DoF arm on the back plate (the arm assumed before the final notice; policies up to v6c were trained with it; the
# online qualifier's B2Piper used it). URDF from scripts/make_a2_piper.py; the arm joints follow the 12 leg joints.
# The leg policy is decoupled from the arm: it sees the same 47 observations and drives only the legs.
ARM_JOINTS = tuple(f"arm_joint{i}" for i in range(1, 9))
A2_PIPER = replace(
    A2, urdf="assets/robots/a2_description/urdf/a2_piper.urdf", mass=A2.mass + 4.67,
    default_joint_pos={**A2.default_joint_pos, "arm_joint.*": 0.0},
    actuators=A2.actuators + (ActuatorGroup("arm_joint[1-3]", 80.0, 4.0, 30.0, 5.0, 0.01),
                              ActuatorGroup("arm_joint[4-6]", 20.0, 1.0, 10.0, 3.0, 0.005),
                              ActuatorGroup("arm_joint[78]", 200.0, 5.0, 10.0, 1.0, 0.0)))
# The final's configuration (ATEC2026 final notice, 2026-11-10): A2 Pro + AIRBOT Play 6-axis arm + G2 gripper,
# lent by the organisers. URDF from scripts/make_a2_airbot.py (model: DISCOVERSE, MIT); same joint names as PiPER
# (arm_joint1..6, fingers arm_joint7 / 8), but joints 2 and 3 turn the other way. Vendor torque limits.
A2_AIRBOT = replace(
    A2, urdf="assets/robots/a2_description/urdf/a2_airbot.urdf", mass=A2.mass + 4.39,
    default_joint_pos={**A2.default_joint_pos, "arm_joint.*": 0.0},
    actuators=A2.actuators + (ActuatorGroup("arm_joint[1-3]", 80.0, 4.0, 24.0, 3.14, 0.01),
                              ActuatorGroup("arm_joint[4-6]", 20.0, 1.0, 8.0, 3.14, 0.005),
                              ActuatorGroup("arm_joint[78]", 200.0, 5.0, 20.0, 0.1, 0.0)))
A2_ARM = A2_AIRBOT  # the robot with its arm, as in the final
# AIRBOT Play joint limits (rad, vendor sheet = the model) for arm_joint1..6, and the G2's fingers
AIRBOT_JOINT_LIMITS = ((-3.1416, 2.0944), (-2.9671, 0.17453), (-0.087266, 3.1416), (-3.0107, 3.0107),
                       (-1.7628, 1.7628), (-3.0107, 3.0107))
G2_OPENING_MAX = 0.06  # m between the fingers (vendor: 0-60 mm)
G2_FINGER_MAX = 0.0366  # m per finger joint in the model (arm_joint7 / arm_joint8, 0 = closed)


def g2_fingers(opening: float):
    """Gripper opening (m between the fingers) -> (arm_joint7, arm_joint8) targets: each finger moves half."""
    half = min(max(float(opening), 0.0), G2_OPENING_MAX) / 2
    return (min(half, G2_FINGER_MAX), min(half, G2_FINGER_MAX))
# random working poses (training/a2_supermimic/env_cfg.py ARM_POSE_RANGES["airbot"]); zero = folded on the back
ARM_POSE_RANGE = ((-1.5, 1.5), (-2.2, 0.0), (0.0, 2.4), (-1.2, 1.2), (-1.0, 1.0), (-1.5, 1.5), (0.0, 0.0366), (0.0, 0.0366))
