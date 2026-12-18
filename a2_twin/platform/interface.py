"""The one boundary between the team's upper stack and a robot (owner, 2026-11-09).

Two robots, one stack: the team tests on an A2W Pro (wheel-legged) in Hong Kong and competes with an A2 Pro
(legged). Perception, localisation, navigation, the scene graph, Section B detection and the arm all talk to a
robot only through ``RobotInterface``: read sensors and odometry, send a body velocity (vx, vy, wz), send arm
targets. Below it each robot has its own backend:

- A2 Pro: the team's leg policy (``a2_policy.LegPolicyRunner``, ONNX, 50 Hz) turns the velocity into joint targets.
- A2W Pro: Unitree's own sport mode takes the velocity directly (``unitree.SportModeRobot``).
- Simulation: ``kinematic.KinematicRobot`` (no physics, for unit tests of navigation code); the Isaac harness
  drives the A2 policy the same way.

Frames: body frame x forward, y left, z up (REP-103). Odometry is the planar pose in the frame of the robot at the
last ``reset_odometry`` (local only: no global pose exists on the course, see a2_twin/localization.py).
Sensor data is in the sensor's own frame; ``profile`` gives each sensor's mount in the body frame.
"""
from __future__ import annotations

import abc
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .profiles import RobotProfile


@dataclass(frozen=True)
class Imu:
    stamp: float  # s
    quat: tuple  # body orientation (w, x, y, z), gravity-aligned, yaw from the IMU's own start
    ang_vel: tuple  # body frame, rad/s
    lin_acc: tuple  # body frame, m/s^2 (includes gravity)


@dataclass(frozen=True)
class JointState:
    stamp: float
    names: tuple  # legs in policy order first, then wheels (A2W) or the arm joints and fingers (A2 Pro twin)
    pos: np.ndarray  # rad
    vel: np.ndarray  # rad/s
    effort: Optional[np.ndarray] = None  # N m


@dataclass(frozen=True)
class Odometry:
    stamp: float
    x: float  # m, in the frame of the last reset
    y: float
    yaw: float  # rad
    vx: float  # body-frame velocity, m/s
    vy: float
    wz: float  # rad/s
    source: str  # what produced it: "leg", "wheel", "sport_mode", "lio", "sim" ...


@dataclass(frozen=True)
class PointCloud:
    stamp: float
    sensor: str  # "front_lidar" / "rear_lidar": a key of profile.sensors
    xyz: np.ndarray  # (N, 3) in the sensor frame at each point's own measurement time, m
    intensity: Optional[np.ndarray] = None  # (N,)
    t_offset: Optional[np.ndarray] = None  # (N,) s after ``stamp`` (sweep start) each point was measured: deskew


@dataclass(frozen=True)
class Image:
    stamp: float
    sensor: str  # "camera": a key of profile.sensors
    rgb: np.ndarray  # (H, W, 3) uint8


class RobotInterface(abc.ABC):
    """What the upper stack may use. Every backend implements all of it (sensors it lacks return None)."""

    def __init__(self, profile: RobotProfile):
        self.profile = profile
        self.last_command = (0.0, 0.0, 0.0)

    # --- time and state ---------------------------------------------------------------------------------
    @abc.abstractmethod
    def now(self) -> float:
        """Robot clock, s (the stamps of every message use it)."""

    @abc.abstractmethod
    def imu(self) -> Imu: ...

    @abc.abstractmethod
    def joint_state(self) -> JointState: ...

    @abc.abstractmethod
    def odometry(self) -> Odometry:
        """The backend's own odometry (leg / wheel / sport-mode estimate). The stack's LIO may refine it."""

    @abc.abstractmethod
    def reset_odometry(self) -> None:
        """Start a new local frame at the current pose (start of a run, after a manual reset)."""

    # --- exteroception ------------------------------------------------------------------------------------
    @abc.abstractmethod
    def point_cloud(self, sensor: str) -> Optional[PointCloud]:
        """Latest scan of ``sensor`` (None before the first one)."""

    @abc.abstractmethod
    def image(self, sensor: str = "camera") -> Optional[Image]: ...

    # --- commands -----------------------------------------------------------------------------------------
    def send_velocity(self, vx: float, vy: float, wz: float) -> tuple:
        """Body-frame velocity command, clipped to the profile's limits; returns what was sent.
        Keep sending it (>= 10 Hz): backends stop the robot when commands go stale (``profile.cmd_timeout``)."""
        lim = self.profile.cmd_limits
        cmd = (float(np.clip(vx, *lim["vx"])), float(np.clip(vy, *lim["vy"])), float(np.clip(wz, *lim["wz"])))
        if not all(map(math.isfinite, cmd)):
            cmd = (0.0, 0.0, 0.0)
        self._send_velocity(*cmd)
        self.last_command = cmd
        return cmd

    @abc.abstractmethod
    def _send_velocity(self, vx: float, vy: float, wz: float) -> None: ...

    def stop(self) -> None:
        """Stand still (zero velocity); the robot keeps balancing."""
        self.send_velocity(0.0, 0.0, 0.0)

    @abc.abstractmethod
    def emergency_damp(self) -> None:
        """Safety: motors to damping (the robot lies down). Last resort only."""

    # --- arm (optional) -----------------------------------------------------------------------------------
    @property
    def has_arm(self) -> bool:
        return self.profile.arm is not None

    def send_arm(self, joint_pos, gripper: float) -> None:
        """Arm joint position targets (profile.arm.joints order, rad) and gripper opening (m)."""
        if not self.has_arm:
            raise RuntimeError(f"{self.profile.name} has no arm")
        q = np.asarray(joint_pos, float)
        if q.shape != (len(self.profile.arm.joints),):
            raise ValueError(f"expected {len(self.profile.arm.joints)} arm joints, got {q.shape}")
        if self.profile.arm.limits is not None:
            lo, hi = np.array(self.profile.arm.limits).T
            q = np.clip(q, lo, hi)
        self._send_arm(q, float(np.clip(gripper, 0.0, self.profile.arm.gripper_max)))

    def _send_arm(self, joint_pos: np.ndarray, gripper: float) -> None:
        raise NotImplementedError(f"{type(self).__name__} has no arm backend yet")

    def close(self) -> None:
        """Release the robot (stop first)."""
        self.stop()
