"""Unitree A2 Pro in Isaac Lab: articulation (from the vendored URDF) and its on-board sensors.

Used by ``manip_act/isaac_robot.py`` (``grasp_scene_cfg``): robot + front camera + front/rear LiDAR + IMU + foot contacts.

Only robot-mounted sensors are added: no global pose or map sensor (local localisation only, see
a2_twin.localization). The LiDARs are ray casters against the static ground mesh, so they see the terrain and
fixed objects but not movable props.
"""
from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg, ImuCfg, RayCasterCfg, patterns
from isaaclab.sim.converters import UrdfConverterCfg

from ..robots.a2 import A2, A2Spec

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FOOT_FRICTION = (0.9, 0.8)  # ASSUMED rubber feet


def a2_articulation_cfg(spec: A2Spec = A2, prim_path: str = "{ENV_REGEX_NS}/Robot") -> ArticulationCfg:
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UrdfFileCfg(
            asset_path=os.path.join(ROOT, spec.urdf), fix_base=False, merge_fixed_joints=False,
            make_instanceable=False, activate_contact_sensors=True,
            joint_drive=UrdfConverterCfg.JointDriveCfg(
                gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0)),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, spec.stand_height + 0.05),
                                                   joint_pos=dict(spec.default_joint_pos), joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=0.9,
        actuators={g.joints.strip(".*_").replace("_joint", ""): ImplicitActuatorCfg(
            joint_names_expr=[g.joints], stiffness=g.stiffness, damping=g.damping, effort_limit_sim=g.effort_limit,
            velocity_limit_sim=g.velocity_limit, armature=g.armature) for g in spec.actuators},
    )


def _yaw_quat(yaw: float):
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def a2_sensor_cfgs(spec: A2Spec = A2, robot: str = "{ENV_REGEX_NS}/Robot", ground: str = "/World/ground",
                   camera: bool = True) -> dict:
    """Scene entries for the A2 Pro's sensors (names -> cfg)."""
    base = f"{robot}/base_link"
    lidar_pattern = patterns.LidarPatternCfg(
        channels=spec.lidar_channels, vertical_fov_range=spec.lidar_vfov_deg,
        horizontal_fov_range=(-spec.lidar_hfov_deg, spec.lidar_hfov_deg), horizontal_res=spec.lidar_res_deg)
    out = {
        "front_lidar": RayCasterCfg(prim_path=base, update_period=1.0 / spec.lidar_hz, ray_alignment="base",
                                    offset=RayCasterCfg.OffsetCfg(pos=spec.front_lidar.pos, rot=_yaw_quat(0.0)),
                                    pattern_cfg=lidar_pattern, max_distance=spec.lidar_max_range,
                                    mesh_prim_paths=[ground], debug_vis=False),
        "rear_lidar": RayCasterCfg(prim_path=base, update_period=1.0 / spec.lidar_hz, ray_alignment="base",
                                   offset=RayCasterCfg.OffsetCfg(pos=spec.rear_lidar.pos, rot=_yaw_quat(math.pi)),
                                   pattern_cfg=lidar_pattern, max_distance=spec.lidar_max_range,
                                   mesh_prim_paths=[ground], debug_vis=False),
        "imu": ImuCfg(prim_path=base, update_period=0.0),
        "feet_contact": ContactSensorCfg(prim_path=f"{robot}/.*_foot", history_length=3, track_air_time=True),
    }
    if camera:
        w, h = spec.camera_resolution
        aperture = 20.955
        focal = aperture / (2 * math.tan(math.radians(spec.camera_hfov_deg) / 2))
        out["front_camera"] = CameraCfg(
            prim_path=f"{base}/front_cam", update_period=1.0 / spec.camera_hz, width=w, height=h,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=aperture,
                                             clipping_range=(0.05, 500.0)),
            offset=CameraCfg.OffsetCfg(pos=spec.camera.pos, rot=(1.0, 0.0, 0.0, 0.0), convention="world"))
    return out


def add_a2(cfg, spawn_pos, spawn_yaw: float, spec: A2Spec = A2, camera: bool = True):
    """Put the A2 Pro and its sensors into a scene cfg, standing at ``spawn_pos`` (ground point) facing ``spawn_yaw``."""
    rob = a2_articulation_cfg(spec)
    rob.init_state.pos = (float(spawn_pos[0]), float(spawn_pos[1]), float(spawn_pos[2]) + spec.stand_height + 0.05)
    rob.init_state.rot = _yaw_quat(spawn_yaw)
    cfg.robot = rob
    for name, s in a2_sensor_cfgs(spec, camera=camera).items():
        setattr(cfg, name, s)
    return cfg
