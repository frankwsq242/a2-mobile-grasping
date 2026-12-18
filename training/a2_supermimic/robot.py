"""Unitree A2 for mjlab: MJCF, actuators and collisions, matching Unitree's own A2 velocity task.

Values follow unitreerobotics/unitree_rl_mjlab (src/assets/robots/unitree_a2/a2_constants.py, Apache-2.0) and
the deploy interface in a2_twin/robots/a2.py: PD position actuators (hip/thigh 100 / 4, calf 150 / 6,
effort 120 / 180 N m, armature 0.03), default pose thigh 0.9 / calf -1.8 / hip +-0.1, action scale 0.25.
"""

from __future__ import annotations

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

A2_XML: Path = Path(__file__).parent / "robot" / "a2.xml"
assert A2_XML.exists()
# A2 + arm on the back; arm joints come after the legs. ARM picks the model: "airbot" = the final's AIRBOT Play + G2
# (scripts/make_a2_airbot.py, default), "piper" = AgileX PiPER (scripts/make_a2_piper.py, policies up to v6c).
ARM = "airbot"
A2_PIPER_XML: Path = Path(__file__).parent / "robot" / "a2_piper.xml"
A2_AIRBOT_XML: Path = Path(__file__).parent / "robot" / "a2_airbot.xml"
LEG_JOINT_EXPR = (".*_hip_joint", ".*_thigh_joint", ".*_calf_joint")
ARM_JOINTS = tuple(f"arm_joint{i}" for i in range(1, 9))

LEGS = ("FR", "FL", "RR", "RL")  # order of the limb points in the world-model state
FOOT_SITE_NAMES = LEGS
FOOT_GEOM_NAMES = tuple(f"{leg}_foot_collision" for leg in LEGS)
BASE_BODY = "base_link"
ACTION_SCALE = 0.25  # deploy.yaml


def get_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(A2_XML))


def get_piper_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(A2_PIPER_XML))


def get_airbot_spec() -> mujoco.MjSpec:
  return mujoco.MjSpec.from_file(str(A2_AIRBOT_XML))


A2_HIP = BuiltinPositionActuatorCfg(target_names_expr=(".*_hip_joint",), stiffness=100.0, damping=4.0,
                                    effort_limit=120.0, armature=0.03)
A2_THIGH = BuiltinPositionActuatorCfg(target_names_expr=(".*_thigh_joint",), stiffness=100.0, damping=4.0,
                                      effort_limit=120.0, armature=0.03)
A2_CALF = BuiltinPositionActuatorCfg(target_names_expr=(".*_calf_joint",), stiffness=150.0, damping=6.0,
                                     effort_limit=180.0, armature=0.03)

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.40),
  joint_pos={".*thigh_joint": 0.9, ".*calf_joint": -1.8, ".*R_hip_joint": 0.1, ".*L_hip_joint": -0.1},
  joint_vel={".*": 0.0},
)

_foot_regex = "^[FR][LR]_foot_collision$"
# Robot against terrain only (no self collisions), feet with their own friction (Unitree's FULL_COLLISION).
FULL_COLLISION = CollisionCfg(
  geom_names_expr=(".*_collision",),
  condim={_foot_regex: 3, ".*_collision": 1},
  priority={_foot_regex: 1, ".*": 0},
  friction={_foot_regex: (0.6,)},
  solimp={_foot_regex: (0.9, 0.95, 0.023)},
  contype=1,
  conaffinity=0,
)

A2_ARTICULATION = EntityArticulationInfoCfg(actuators=(A2_HIP, A2_THIGH, A2_CALF), soft_joint_pos_limit_factor=0.9)

# PiPER position servos (ASSUMED gains; the real arm runs its own joint controller)
PIPER_SHOULDER = BuiltinPositionActuatorCfg(target_names_expr=("arm_joint[1-3]",), stiffness=80.0, damping=4.0,
                                            effort_limit=30.0, armature=0.01)
PIPER_WRIST = BuiltinPositionActuatorCfg(target_names_expr=("arm_joint[4-6]",), stiffness=20.0, damping=1.0,
                                         effort_limit=10.0, armature=0.005)
PIPER_GRIPPER = BuiltinPositionActuatorCfg(target_names_expr=("arm_joint[78]",), stiffness=200.0, damping=5.0,
                                           effort_limit=10.0)
A2_PIPER_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(A2_HIP, A2_THIGH, A2_CALF, PIPER_SHOULDER, PIPER_WRIST, PIPER_GRIPPER), soft_joint_pos_limit_factor=0.9)
# AIRBOT Play position servos: vendor torque limits (J1-J3 24 N m, J4-J6 8 N m, G2 20 N), ASSUMED gains
AIRBOT_SHOULDER = BuiltinPositionActuatorCfg(target_names_expr=("arm_joint[1-3]",), stiffness=80.0, damping=4.0,
                                             effort_limit=24.0, armature=0.01)
AIRBOT_WRIST = BuiltinPositionActuatorCfg(target_names_expr=("arm_joint[4-6]",), stiffness=20.0, damping=1.0,
                                          effort_limit=8.0, armature=0.005)
AIRBOT_GRIPPER = BuiltinPositionActuatorCfg(target_names_expr=("arm_joint[78]",), stiffness=200.0, damping=5.0,
                                            effort_limit=20.0)
A2_AIRBOT_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(A2_HIP, A2_THIGH, A2_CALF, AIRBOT_SHOULDER, AIRBOT_WRIST, AIRBOT_GRIPPER), soft_joint_pos_limit_factor=0.9)
INIT_STATE_ARM = EntityCfg.InitialStateCfg(pos=INIT_STATE.pos, joint_pos={**INIT_STATE.joint_pos, "arm_joint.*": 0.0},
                                           joint_vel={".*": 0.0})


def get_a2_robot_cfg(arm: bool = False) -> EntityCfg:
  if arm:
    if ARM == "piper":
      return EntityCfg(init_state=INIT_STATE_ARM, collisions=(FULL_COLLISION,), spec_fn=get_piper_spec,
                       articulation=A2_PIPER_ARTICULATION)
    return EntityCfg(init_state=INIT_STATE_ARM, collisions=(FULL_COLLISION,), spec_fn=get_airbot_spec,
                     articulation=A2_AIRBOT_ARTICULATION)
  return EntityCfg(init_state=INIT_STATE, collisions=(FULL_COLLISION,), spec_fn=get_spec,
                   articulation=A2_ARTICULATION)
