"""Sensor realism for the digital twin: rates, latency, jitter, dropped frames, noise and bias, LiDAR sweep
distortion, camera motion blur. Simulator-free (numpy); the Isaac twin (a2_twin/isaac/twin.py) feeds it ideal
samples and the upper stack only ever sees what comes out.

Every number in ``TwinNoise`` is ASSUMED (2026-11-09: no robot measured yet): a range, drawn once per run by
``TwinNoise.sample``, wide enough to cover what an A2-class robot is likely to show. Narrow the ranges with the
logs from the A2W Pro (docs/robot_interface.md, "calibrating the twin"). ``TwinNoise.ideal()`` turns it all off.

Time: the simulator clock is the robot clock. A message carries ``stamp`` = when the data was captured (plus a
per-sensor stamp error, i.e. imperfect time sync) and becomes visible to the stack at stamp + latency; delivery
keeps capture order. LiDAR stamps are the sweep start and every point has its own time offset in the sweep.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

Range = Tuple[float, float]


def _draw(rng: np.random.Generator, r: Range) -> float:
    return float(rng.uniform(*r)) if r[1] > r[0] else float(r[0])


@dataclass(frozen=True)
class StreamCfg:
    rate_hz: float
    latency: Range  # mean capture-to-delivery delay, drawn per run, s
    jitter: float = 0.0  # std of the delay around the mean, s
    drop: float = 0.0  # probability a message is lost
    stamp_error: Range = (0.0, 0.0)  # constant stamp offset (time-sync error), drawn per run, s


@dataclass(frozen=True)
class ImuNoiseCfg:
    gyro_noise: float = 0.01  # rad/s per sample
    gyro_bias: float = 0.005  # rad/s, initial bias range (+-)
    gyro_bias_walk: float = 0.0002  # rad/s per sqrt(s)
    acc_noise: float = 0.05  # m/s^2 per sample
    acc_bias: float = 0.05  # m/s^2 (+-)


@dataclass(frozen=True)
class TwinNoise:
    """All ASSUMED; ranges are drawn once per run."""
    # control loop: state read -> policy -> motor command applied (Jetson + network + motor driver)
    control_latency: Range = (0.005, 0.020)
    control_jitter: float = 0.002
    joint_pos_noise: float = 0.002  # rad
    joint_vel_noise: float = 0.05  # rad/s
    imu_stream: StreamCfg = StreamCfg(200.0, (0.001, 0.003), 0.0005)
    imu: ImuNoiseCfg = ImuNoiseCfg()
    odom_stream: StreamCfg = StreamCfg(50.0, (0.005, 0.010), 0.001)
    lidar_stream: StreamCfg = StreamCfg(10.0, (0.020, 0.060), 0.005, 0.01, (0.0, 0.0))
    lidar_range_noise: float = 0.02  # m (1 sigma)
    lidar_point_dropout: float = 0.02  # share of returns lost (dark / wet surfaces, sun)
    lidar_sweep_distortion: bool = True  # points measured over the 100 ms sweep while the robot moves
    camera_stream: StreamCfg = StreamCfg(15.0, (0.060, 0.120), 0.010, 0.02, (-0.010, 0.010))
    camera_exposure: Range = (0.002, 0.020)  # s: motion blur length
    camera_gain: Range = (0.8, 1.2)  # brightness factor
    camera_pixel_noise: float = 2.0  # uint8 levels (1 sigma)

    @staticmethod
    def ideal() -> "TwinNoise":
        """No latency, no noise, no drops (rates kept)."""
        z = (0.0, 0.0)
        s = lambda c: StreamCfg(c.rate_hz, z)  # noqa: E731
        n = TwinNoise()
        return replace(n, control_latency=z, control_jitter=0.0, joint_pos_noise=0.0, joint_vel_noise=0.0,
                       imu_stream=s(n.imu_stream), imu=ImuNoiseCfg(0, 0, 0, 0, 0), odom_stream=s(n.odom_stream),
                       lidar_stream=s(n.lidar_stream), lidar_range_noise=0.0, lidar_point_dropout=0.0,
                       lidar_sweep_distortion=False, camera_stream=s(n.camera_stream), camera_exposure=z,
                       camera_gain=(1.0, 1.0), camera_pixel_noise=0.0)

    def sample(self, rng: np.random.Generator) -> "TwinDraw":
        return TwinDraw(control_latency=_draw(rng, self.control_latency),
                        camera_exposure=_draw(rng, self.camera_exposure), camera_gain=_draw(rng, self.camera_gain))


@dataclass(frozen=True)
class TwinDraw:
    """The per-run values (also logged with every run)."""
    control_latency: float
    camera_exposure: float
    camera_gain: float


@dataclass
class _Pending:
    deliver: float
    stamp: float
    payload: Any


class Stream:
    """One sensor stream: decides when to capture (``due``), delays and drops what is captured (``push``),
    hands out the newest delivered message (``poll``)."""

    def __init__(self, cfg: StreamCfg, rng: np.random.Generator, name: str = ""):
        self.cfg, self.rng, self.name = cfg, rng, name
        self.latency = _draw(rng, cfg.latency)
        self.stamp_error = _draw(rng, cfg.stamp_error)
        self.period = 1.0 / cfg.rate_hz
        self.next_capture = 0.0
        self._queue: List[_Pending] = []
        self._last_deliver = -math.inf
        self.latest: Optional[_Pending] = None
        self.sent = self.dropped = 0
        self.delays: List[float] = []  # deliver - true capture time, for statistics

    def due(self, t: float) -> bool:
        """True once per period: capture now."""
        if t + 1e-9 < self.next_capture:
            return False
        self.next_capture = max(self.next_capture + self.period, t)  # no catch-up bursts after a pause
        return True

    def push(self, capture_t: float, payload: Any) -> None:
        self.sent += 1
        if self.rng.random() < self.cfg.drop:
            self.dropped += 1
            return
        delay = max(0.0, self.latency + self.rng.normal(0.0, self.cfg.jitter) if self.cfg.jitter else self.latency)
        deliver = max(capture_t + delay, self._last_deliver)  # in capture order
        self._last_deliver = deliver
        self._queue.append(_Pending(deliver, capture_t + self.stamp_error, payload))
        self.delays.append(deliver - capture_t)

    def poll(self, now: float) -> Optional[_Pending]:
        while self._queue and self._queue[0].deliver <= now + 1e-9:
            self.latest = self._queue.pop(0)
        return self.latest

    def reset(self) -> None:
        self._queue.clear()
        self.latest = None
        self._last_deliver = -math.inf


class ImuModel:
    """White noise + random-walk gyro bias + constant accelerometer bias."""

    def __init__(self, cfg: ImuNoiseCfg, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.gyro_bias = rng.uniform(-cfg.gyro_bias, cfg.gyro_bias, 3) if cfg.gyro_bias else np.zeros(3)
        self.acc_bias = rng.uniform(-cfg.acc_bias, cfg.acc_bias, 3) if cfg.acc_bias else np.zeros(3)

    def apply(self, dt: float, gyro, acc) -> Tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        if c.gyro_bias_walk:
            self.gyro_bias = self.gyro_bias + self.rng.normal(0.0, c.gyro_bias_walk * math.sqrt(dt), 3)
        g = np.asarray(gyro, float) + self.gyro_bias + self.rng.normal(0.0, c.gyro_noise, 3)
        a = np.asarray(acc, float) + self.acc_bias + self.rng.normal(0.0, c.acc_noise, 3)
        return g, a


class PoseHistory:
    """Sensor (or body) poses over the last second, for sweep distortion and delayed reads."""

    def __init__(self, horizon: float = 1.0):
        self.horizon = horizon
        self.t: List[float] = []
        self.T: List[np.ndarray] = []

    def add(self, t: float, T: np.ndarray) -> None:
        self.t.append(t)
        self.T.append(np.asarray(T, float))
        while self.t and self.t[0] < t - self.horizon:
            self.t.pop(0)
            self.T.pop(0)

    def at(self, times: np.ndarray) -> np.ndarray:
        """Pose (4x4) of the nearest earlier sample for each time, (N, 4, 4)."""
        idx = np.clip(np.searchsorted(np.asarray(self.t), times, side="right") - 1, 0, len(self.t) - 1)
        return np.stack(self.T)[idx]


def sweep_offsets(points_sensor: np.ndarray, period: float) -> np.ndarray:
    """Time of each point within a sweep, from its azimuth (rotation counter-clockwise from -pi), s in [0, period)."""
    az = np.arctan2(points_sensor[:, 1], points_sensor[:, 0])
    return np.mod(az + math.pi, 2 * math.pi) / (2 * math.pi) * period * (1 - 1e-6)


def lidar_realism(hits_world: np.ndarray, sweep_end: float, sensor_poses: PoseHistory, cfg: TwinNoise,
                  rng: np.random.Generator, period: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """Ideal ray hits (world, all at ``sweep_end``) -> what the driver reports: points in the sensor frame at each
    point's own measurement time, range noise, lost returns. Returns (xyz (N, 3), time offset from the stamp
    (N,), stamp = sweep start)."""
    pts = hits_world[np.all(np.isfinite(hits_world), axis=1)]
    T_end = sensor_poses.at(np.array([sweep_end]))[0]
    inv = np.linalg.inv(T_end)
    local = pts @ inv[:3, :3].T + inv[:3, 3]
    t0 = sweep_end - period
    tau = sweep_offsets(local, period)
    if cfg.lidar_sweep_distortion and len(pts):
        Ts = sensor_poses.at(t0 + tau)  # sensor pose when each point was measured
        R, p = Ts[:, :3, :3], Ts[:, :3, 3]
        local = np.einsum("nji,nj->ni", R, pts - p)  # R^T (x - p)
    if cfg.lidar_range_noise and len(local):
        r = np.linalg.norm(local, axis=1, keepdims=True)
        local = local * (1.0 + rng.normal(0.0, cfg.lidar_range_noise, (len(local), 1)) / np.maximum(r, 1e-6))
    if cfg.lidar_point_dropout:
        keep = rng.random(len(local)) >= cfg.lidar_point_dropout
        local, tau = local[keep], tau[keep]
    return local.astype(np.float32), tau.astype(np.float32), t0


def _box_blur(img: np.ndarray, length: int, axis: int) -> np.ndarray:
    if length <= 1:
        return img
    pad = [(0, 0)] * img.ndim
    pad[axis] = (length // 2, length - 1 - length // 2)
    c = np.cumsum(np.pad(img, pad, mode="edge"), axis=axis, dtype=np.float32)
    c = np.concatenate([np.zeros_like(np.take(c, [0], axis=axis)), c], axis=axis)
    n = img.shape[axis]
    return (np.take(c, np.arange(length, n + length), axis=axis) - np.take(c, np.arange(0, n), axis=axis)) / length


def camera_realism(rgb: np.ndarray, ang_vel_cam: np.ndarray, focal_px: float, draw: TwinDraw, cfg: TwinNoise,
                   rng: np.random.Generator) -> np.ndarray:
    """Motion blur from the camera's rotation during the exposure (yaw -> horizontal, pitch -> vertical), gain
    and sensor noise. ``ang_vel_cam``: (x forward, y left, z up) body-aligned rates of the camera, rad/s."""
    img = rgb.astype(np.float32)
    e = draw.camera_exposure
    img = _box_blur(img, int(round(abs(ang_vel_cam[2]) * e * focal_px)), axis=1)
    img = _box_blur(img, int(round(abs(ang_vel_cam[1]) * e * focal_px)), axis=0)
    img = img * draw.camera_gain
    if cfg.camera_pixel_noise:
        img = img + rng.normal(0.0, cfg.camera_pixel_noise, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


class DelayLine:
    """Values that take effect ``delay`` s after they are written (the control loop's command path)."""

    def __init__(self, initial: Any):
        self._queue: List[Tuple[float, Any]] = []
        self.current = initial

    def write(self, effective_t: float, value: Any) -> None:
        self._queue.append((effective_t, value))

    def read(self, now: float) -> Any:
        while self._queue and self._queue[0][0] <= now + 1e-9:
            self.current = self._queue.pop(0)[1]
        return self.current


def describe(n: TwinNoise) -> dict:
    """Plain dict of a TwinNoise (for logs)."""
    out = {}
    for f in fields(n):
        v = getattr(n, f.name)
        out[f.name] = {g.name: getattr(v, g.name) for g in fields(v)} if hasattr(v, "__dataclass_fields__") else v
    return out
