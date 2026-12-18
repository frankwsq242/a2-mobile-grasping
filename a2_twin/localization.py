"""Local localisation only (owner, 2026-11-06): the trail is a closed ring, so a robot follows the trail and
the paths with local perception and odometry; no RTK / GNSS and no global map pose.

``LocalOdometry`` is what a policy may use as "where am I": the pose relative to where the run (or the last
manual reset) started, integrated from leg-odometry velocity and the gyro, with drift. ASSUMED error model of
an A2-class legged odometry: velocity scale error +-3 %, velocity noise 0.05 m/s, gyro bias +-0.001 rad/s
drifting 0.0002 rad/s per sqrt(s), gyro noise 0.005 rad/s. After 100 m that is 2-9 m of position (median 4 m)
error: fine for the next few metres, useless as a position on a 1 km ring, which is why the benchmark never
gives a policy the world pose.

Policy inputs allowed by the benchmark (see docs/benchmark.md): proprioception (joint states, IMU),
on-board cameras and LiDARs, this odometry, and the velocity command / task state the team's own stack
produces. Not allowed: world-frame pose, section/region ids, prop poses, any simulator ground truth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class OdometryNoise:
    vel_scale: float = 0.03
    vel_noise: float = 0.05  # m/s per sample
    gyro_bias: float = 0.001  # rad/s initial bias range (calibrated MEMS IMU at start-up)
    gyro_bias_walk: float = 0.0002  # rad/s per sqrt(s)
    gyro_noise: float = 0.005  # rad/s per sample


@dataclass
class LocalOdometry:
    """Planar pose (x, y, yaw) in the frame of the robot at the last ``reset``."""
    noise: OdometryNoise = field(default_factory=OdometryNoise)
    seed: int = 0
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    distance: float = 0.0  # path length travelled since reset (from the measured velocity)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self._draw_errors()

    def _draw_errors(self):
        n = self.noise
        self._scale = 1.0 + self.rng.uniform(-n.vel_scale, n.vel_scale, 2)
        self._bias = float(self.rng.uniform(-n.gyro_bias, n.gyro_bias))

    def reset(self, redraw: bool = False) -> None:
        """Start a new local frame at the robot's current pose (start of run or after a manual reset)."""
        self.x = self.y = self.yaw = self.distance = 0.0
        if redraw:
            self._draw_errors()

    def step(self, dt: float, lin_vel_body, yaw_rate: float) -> tuple:
        """Integrate one step from the *true* body-frame velocity (vx, vy) and yaw rate; returns (x, y, yaw)."""
        n = self.noise
        v = np.asarray(lin_vel_body, float)[:2] * self._scale + self.rng.normal(0.0, n.vel_noise, 2)
        self._bias += self.rng.normal(0.0, n.gyro_bias_walk * math.sqrt(dt))
        w = yaw_rate + self._bias + self.rng.normal(0.0, n.gyro_noise)
        yaw_mid = self.yaw + 0.5 * w * dt
        c, s = math.cos(yaw_mid), math.sin(yaw_mid)
        self.x += (c * v[0] - s * v[1]) * dt
        self.y += (s * v[0] + c * v[1]) * dt
        self.yaw = (self.yaw + w * dt + math.pi) % (2 * math.pi) - math.pi
        self.distance += float(np.linalg.norm(v)) * dt
        return self.x, self.y, self.yaw

    @property
    def pose(self) -> tuple:
        return self.x, self.y, self.yaw


def relative_pose(start_xy_yaw, now_xy_yaw) -> tuple:
    """Ground truth of what LocalOdometry estimates: ``now`` expressed in the frame of ``start`` (for evaluation)."""
    x0, y0, h0 = start_xy_yaw
    x1, y1, h1 = now_xy_yaw
    c, s = math.cos(-h0), math.sin(-h0)
    dx, dy = x1 - x0, y1 - y0
    return c * dx - s * dy, s * dx + c * dy, (h1 - h0 + math.pi) % (2 * math.pi) - math.pi


def yaw_from_quat(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
