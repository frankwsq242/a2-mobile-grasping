"""A physics-free robot for unit-testing navigation code against ``RobotInterface``.

The body follows the clipped velocity command exactly (first-order lag ``tau``), odometry is LocalOdometry with
its drift model, and sensors come from optional callbacks (e.g. a ray-cast of a test map). ``step(dt)`` advances
time; nothing runs in the background. Compute accounting (a2_twin/platform/timing.py) is off by default so
unit tests stay deterministic; pass ``compute=ComputeAccounting(fixed=0.3)`` to see what a 300 ms planner does.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Optional

import numpy as np

from ..localization import LocalOdometry, OdometryNoise
from .interface import Image, Imu, JointState, Odometry, PointCloud, RobotInterface
from .profiles import RobotProfile
from .sensor_model import DelayLine
from .timing import ComputeAccounting


class KinematicRobot(RobotInterface):
    def __init__(self, profile: RobotProfile, pose=(0.0, 0.0, 0.0), tau: float = 0.2,
                 noise: Optional[OdometryNoise] = OdometryNoise(), seed: int = 0,
                 lidar: Optional[Callable[[str, tuple], np.ndarray]] = None,
                 camera: Optional[Callable[[tuple], np.ndarray]] = None,
                 compute: Optional[ComputeAccounting] = None):
        super().__init__(profile)
        self.compute = compute if compute is not None else ComputeAccounting(scale=0.0)
        self.t = 0.0
        self.pose = list(map(float, pose))  # true world pose (x, y, yaw): for tests only, not in the interface
        self.vel = np.zeros(3)  # true body velocity (vx, vy, wz)
        self.tau = tau
        self.odom = LocalOdometry(noise=noise or OdometryNoise(0, 0, 0, 0, 0), seed=seed)
        self._lidar, self._camera = lidar, camera
        self._cmd = DelayLine((np.zeros(3), -math.inf))  # (command, sim time it takes effect)
        self.damped = False

    def step(self, dt: float) -> None:
        """Advance ``dt``, and further while the stack is still 'computing'."""
        self._advance(dt)
        while self.t + 1e-9 < self.compute.busy_until:
            self._advance(dt)
        self.compute.released(self.t)

    def _advance(self, dt: float) -> None:
        cmd, cmd_t = self._cmd.read(self.t)
        if self.t - cmd_t > self.profile.cmd_timeout or self.damped:
            cmd = np.zeros(3)
        self.vel += (cmd - self.vel) * min(1.0, dt / self.tau)
        x, y, yaw = self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        self.pose = [x + (c * self.vel[0] - s * self.vel[1]) * dt, y + (s * self.vel[0] + c * self.vel[1]) * dt,
                     (yaw + self.vel[2] * dt + math.pi) % (2 * math.pi) - math.pi]
        self.odom.step(dt, self.vel[:2], self.vel[2])
        self.t += dt

    def now(self) -> float:
        return self.t

    def imu(self) -> Imu:
        yaw = self.pose[2]
        return Imu(self.t, (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)), (0.0, 0.0, float(self.vel[2])),
                   (0.0, 0.0, 9.81))

    def joint_state(self) -> JointState:
        names = self.profile.leg_joints + self.profile.wheel_joints
        return JointState(self.t, names, np.zeros(len(names)), np.zeros(len(names)))

    def odometry(self) -> Odometry:
        return Odometry(self.t, *self.odom.pose, *map(float, self.vel), source="sim")

    def reset_odometry(self) -> None:
        self.odom.reset()

    def point_cloud(self, sensor: str) -> Optional[PointCloud]:
        if self._lidar is None or sensor not in self.profile.sensors:
            return None
        return PointCloud(self.t, sensor, self._lidar(sensor, tuple(self.pose)))

    def image(self, sensor: str = "camera") -> Optional[Image]:
        if self._camera is None:
            return None
        return Image(self.t, sensor, self._camera(tuple(self.pose)))

    def _send_velocity(self, vx: float, vy: float, wz: float) -> None:
        eff = self.compute.command_time(self.t)
        self._cmd.write(eff, (np.array([vx, vy, wz]), eff))

    def emergency_damp(self) -> None:
        self.damped = True

    def _send_arm(self, joint_pos: np.ndarray, gripper: float) -> None:
        self.arm_target: Dict[str, float] = {"q": joint_pos, "gripper": gripper}
