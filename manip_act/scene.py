"""Simplified Section B grasp scene in MuJoCo, for learning ACT before moving to the Isaac twin.

The A2 Pro stands still (legs frozen in the default pose, base fixed) with the AIRBOT Play + G2 on its back; one item
lies on the ground in front of it. The world frame IS the A2 body frame (x forward, y left, z up, origin at the base
link), so positions here read the same as in ``RobotInterface``; the ground sits at ``z = -BASE_HEIGHT``.

Cameras:
- ``camera``: the A2 front camera, mount and resolution from ``robots/a2.py`` (HFOV 90 deg ASSUMED, level).
- ``wrist_camera``: NOT on the real robot today (the AIRBOT kit has none). ASSUMED mount on the gripper, looking
  along the fingers. Modelled so we can measure what it is worth before asking the organisers for one.

Built with ``mujoco.MjSpec`` from the same URDF Isaac uses (``assets/robots/a2_description/urdf/a2_airbot.urdf``),
so arm kinematics, masses and joint limits match the twin. Nothing generated is committed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import mujoco
import numpy as np

from a2_twin.robots.a2 import A2, G2_FINGER_MAX

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
URDF = os.path.join(ROOT, "assets/robots/a2_description/urdf/a2_airbot.urdf")

BASE_HEIGHT = 0.34  # m, base link above the ground in the default stance (measured)
LEG_DEFAULT = {"hip": 0.1, "thigh": 0.9, "calf": -1.8}  # rad; hip sign flips on the right legs
ARM = tuple(f"arm_joint{i}" for i in range(1, 7))
FINGERS = ("arm_joint7", "arm_joint8")
TCP_IN_LINK6 = (0.0, 0.0, 0.22)  # m, between the finger pads; the fingers point along link6 +z, close along x
# servo gains: stiff position control like the vendor's, torque-limited to the vendor sheet (24 / 8 N m, 20 N)
ARM_KP = (300.0, 300.0, 300.0, 80.0, 80.0, 40.0)
ARM_KV = (20.0, 20.0, 20.0, 4.0, 4.0, 2.0)
ARM_TORQUE = (24.0, 24.0, 24.0, 8.0, 8.0, 8.0)
FINGER_KP, FINGER_KV, FINGER_FORCE = 1500.0, 30.0, 20.0
# Wrist camera. ATEC_WRIST_CAM=legacy (default, what the ACT demos were recorded with): a small 70 deg colour camera
# above the gripper looking at the TCP. ATEC_WRIST_CAM=d435i (owner 2026-11-23: the real wrist camera is a RealSense
# D435i): 640 x 480 colour + aligned depth, 55 x 43 deg (bench intrinsics, d435.py). Its narrow view is blocked by the
# gripper from the legacy spot, so it sits beside the gripper and looks past the fingertips (mount searched in MuJoCo:
# 90 % of the item zone visible from the high look pose, no own-robot pixels; ASSUMED until measured on the robot).
WRIST_CAM_KIND = os.environ.get("ATEC_WRIST_CAM", "legacy")
if WRIST_CAM_KIND == "d435i":
    WRIST_CAM_IN_LINK6 = (0.0, 0.08, 0.09)  # m, ASSUMED
    WRIST_CAM_AIM_IN_LINK6 = (0.0, 0.08, 0.47)  # optical axis through this point (TCP + 8 cm sideways + 25 cm along)
    WRIST_CAM_RES = (640, 480)
    WRIST_CAM_FOVY = 43.0  # deg (bench fy = 608.6 px at 480 rows)
else:
    WRIST_CAM_IN_LINK6 = (0.0, 0.07, 0.09)  # m, ASSUMED: above the gripper, looking at the TCP
    WRIST_CAM_AIM_IN_LINK6 = (0.0, 0.0, 0.28)  # TCP + 6 cm along the fingers
    WRIST_CAM_RES = (320, 240)  # ASSUMED (w, h); a typical small USB / RealSense-style stream
    WRIST_CAM_FOVY = 70.0  # deg, ASSUMED


@dataclass(frozen=True)
class Item:
    """A box-shaped stand-in for a Section B target (full sizes, m; mass kg; RGBA)."""
    name: str
    size: tuple
    mass: float
    rgba: tuple


# watermelon rind: 20 cm long, 5-6 cm wide (GUIDE), 3.5 cm thick (as the sim asset); lies skin down
RIND = Item("rind", (0.20, 0.055, 0.035), 0.15, (0.2, 0.55, 0.2, 1.0))


def _cam_xyaxes(forward, right_hint):
    """MuJoCo camera axes (image x right, image y up) for a camera looking along ``forward``."""
    f = np.asarray(forward, float); f /= np.linalg.norm(f)
    x = np.asarray(right_hint, float); x -= f * (x @ f); x /= np.linalg.norm(x)
    y = np.cross(-f, x)
    return np.r_[x, y]


def build(item: Item = RIND) -> mujoco.MjSpec:
    s = mujoco.MjSpec.from_file(URDF)
    s.option.timestep = 0.002
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10.0  # firmer friction for grasping
    s.compiler.degree = False
    s.compiler.discardvisual = False  # keep the legs: their geoms lose collisions below and would be dropped
    s.visual.global_.offwidth, s.visual.global_.offheight = A2.camera_resolution

    # the legs never move here: drop their collisions (the arm keeps its own) and pin them with stiff servos
    for g in s.geoms:
        body = g.parent.name if g.parent is not None else ""
        if not body.startswith("arm_") or body == "arm_base_link":  # the mount is fused into the world body and
            g.contype = g.conaffinity = 0                               # would otherwise jam arm_link1

    wb = s.worldbody
    s.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                  rgb1=[0.42, 0.40, 0.36], rgb2=[0.47, 0.45, 0.41], width=512, height=512)
    s.add_material(name="ground", textures=["", "grid"], texrepeat=[8, 8], reflectance=0.0)
    wb.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1], pos=[0, 0, -BASE_HEIGHT],
                material="ground", friction=[1.0, 0.005, 0.0001])
    wb.add_light(pos=[0.6, 0.0, 2.0], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8], castshadow=True)
    wb.add_light(pos=[-1.0, 1.0, 2.0], dir=[0.5, -0.5, -1], diffuse=[0.3, 0.3, 0.3], castshadow=False)

    body = wb.add_body(name="item", pos=[0.45, 0.0, -BASE_HEIGHT + item.size[2] / 2])
    body.add_freejoint(name="item_free")
    body.add_geom(name="item", type=mujoco.mjtGeom.mjGEOM_BOX, size=[v / 2 for v in item.size], mass=item.mass,
                  rgba=list(item.rgba), friction=[1.2, 0.01, 0.0002], condim=4)

    # front camera: mount from robots/a2.py, looking along body +x, image right = body -y
    w, h = A2.camera_resolution
    fovy = np.degrees(2 * np.arctan(np.tan(np.radians(A2.camera_hfov_deg / 2)) * h / w))
    wb.add_camera(name="camera", pos=list(A2.camera.pos), xyaxes=list(_cam_xyaxes((1, 0, 0), (0, -1, 0))),
                  fovy=float(fovy), resolution=[w, h])

    link6 = s.body("arm_link6")
    link6.add_site(name="tcp", pos=list(TCP_IN_LINK6), size=[0.006, 0, 0], rgba=[1, 0, 0, 0.0])
    look = np.asarray(WRIST_CAM_AIM_IN_LINK6) - np.asarray(WRIST_CAM_IN_LINK6)
    link6.add_camera(name="wrist_camera", pos=list(WRIST_CAM_IN_LINK6), xyaxes=list(_cam_xyaxes(look, (1, 0, 0))),
                     fovy=WRIST_CAM_FOVY, resolution=list(WRIST_CAM_RES))

    for leg in ("FL", "FR", "RL", "RR"):
        for part, q in LEG_DEFAULT.items():
            q = -q if (part == "hip" and leg[1] == "R") else q
            j = f"{leg}_{part}_joint"
            s.add_actuator(name=j, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                           gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                           gainprm=[2000.0] + [0] * 9, biasprm=[0, -2000.0, -50.0] + [0] * 7)
    for j, kp, kv, tau in zip(ARM, ARM_KP, ARM_KV, ARM_TORQUE):
        s.joint(j).armature = 0.02
        s.joint(j).damping = [0.5, 0, 0]
        s.add_actuator(name=j, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                       biastype=mujoco.mjtBias.mjBIAS_AFFINE, gainprm=[kp] + [0] * 9,
                       biasprm=[0, -kp, -kv] + [0] * 7, forcerange=[-tau, tau], forcelimited=True,
                       ctrlrange=list(s.joint(j).range), ctrllimited=True)
    for j in FINGERS:
        s.joint(j).armature = 0.01
        s.add_actuator(name=j, target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
                       biastype=mujoco.mjtBias.mjBIAS_AFFINE, gainprm=[FINGER_KP] + [0] * 9,
                       biasprm=[0, -FINGER_KP, -FINGER_KV] + [0] * 7,
                       forcerange=[-FINGER_FORCE, FINGER_FORCE], forcelimited=True,
                       ctrlrange=[0.0, G2_FINGER_MAX], ctrllimited=True)
    for g in s.geoms:  # grippy finger pads
        if g.parent is not None and g.parent.name in ("arm_g2_left_link", "arm_g2_right_link"):
            g.friction = [1.5, 0.01, 0.0002]
            g.condim = 4
    return s


def legs_default(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Put the legs in the default stance and hold them there (their servos take ``data.ctrl``)."""
    for leg in ("FL", "FR", "RL", "RR"):
        for part, q in LEG_DEFAULT.items():
            q = -q if (part == "hip" and leg[1] == "R") else q
            j = f"{leg}_{part}_joint"
            data.qpos[model.joint(j).qposadr[0]] = q
            data.ctrl[model.actuator(j).id] = q
