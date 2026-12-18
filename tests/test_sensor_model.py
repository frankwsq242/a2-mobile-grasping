"""Digital-twin sensor realism (a2_twin/platform/sensor_model.py)."""
import math

import numpy as np

from a2_twin.platform.sensor_model import (DelayLine, ImuModel, ImuNoiseCfg, PoseHistory, Stream, StreamCfg,
                                              TwinDraw, TwinNoise, camera_realism, lidar_realism, sweep_offsets)


def test_stream_rate_latency_order_and_drops():
    rng = np.random.default_rng(0)
    s = Stream(StreamCfg(10.0, (0.05, 0.05), jitter=0.02, drop=0.1), rng)
    t, captured = 0.0, 0
    seen = []
    while t < 20.0:
        if s.due(t):
            s.push(t, t)
            captured += 1
        m = s.poll(t)
        if m is not None and (not seen or seen[-1] != m.payload):
            seen.append(m.payload)
        t = round(t + 0.005, 6)
    assert 199 <= captured <= 201  # 10 Hz
    assert 0.05 < s.dropped / s.sent < 0.15
    assert seen == sorted(seen)  # delivered in capture order
    assert abs(np.mean(s.delays) - 0.05) < 0.01 and min(s.delays) >= 0.0


def test_stream_delivers_after_latency():
    s = Stream(StreamCfg(10.0, (0.1, 0.1), stamp_error=(0.01, 0.01)), np.random.default_rng(0))
    assert s.due(0.0)
    s.push(0.0, "a")
    assert s.poll(0.05) is None
    m = s.poll(0.1)
    assert m.payload == "a" and m.stamp == 0.01


def test_ideal_is_ideal():
    n = TwinNoise.ideal()
    d = n.sample(np.random.default_rng(0))
    assert d.control_latency == 0.0 and d.camera_gain == 1.0
    imu = ImuModel(n.imu, np.random.default_rng(0))
    g, a = imu.apply(0.005, (0.1, 0.2, 0.3), (0, 0, 9.81))
    assert np.allclose(g, (0.1, 0.2, 0.3)) and np.allclose(a, (0, 0, 9.81))


def test_imu_bias_drifts():
    imu = ImuModel(ImuNoiseCfg(gyro_noise=0, gyro_bias=0.0, gyro_bias_walk=0.001, acc_noise=0, acc_bias=0),
                   np.random.default_rng(1))
    for _ in range(20000):  # 100 s
        g, _ = imu.apply(0.005, (0, 0, 0), (0, 0, 0))
    assert 0.0 < np.abs(g).max() < 0.05


def _pose(x, yaw):
    T = np.eye(4)
    T[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
    T[0, 3] = x
    return T


def test_lidar_sweep_distortion():
    # a wall of points at x = 5 (world); the sensor drives +x at 1 m/s through a 0.1 s sweep
    hist = PoseHistory()
    for k in range(41):
        hist.add(k * 0.005, _pose(k * 0.005, 0.0))
    ys = np.linspace(-1, 1, 21)
    wall = np.stack([np.full_like(ys, 5.0), ys, np.zeros_like(ys)], 1)
    behind = np.stack([np.full_like(ys, -5.0), ys, np.zeros_like(ys)], 1)
    pts = np.concatenate([wall, behind])
    cfg = TwinNoise.ideal()
    ideal, _, _ = lidar_realism(pts, 0.2, hist, cfg, np.random.default_rng(0), 0.1)
    assert np.allclose(ideal[:21, 0], 5.0 - 0.2, atol=1e-5)  # all seen from the sweep-end pose
    real, tau, t0 = lidar_realism(pts, 0.2, hist, TwinNoise(lidar_range_noise=0.0, lidar_point_dropout=0.0),
                                  np.random.default_rng(0), 0.1)
    assert t0 == 0.2 - 0.1 and real.shape == ideal.shape
    # the forward wall (azimuth ~0) is measured mid-sweep, the rear one (azimuth ~pi) at the start or end
    assert np.allclose(real[:21, 0], 5.0 - (t0 + tau[:21]), atol=0.006)
    assert np.all(tau >= 0) and np.all(tau < 0.1)
    assert np.allclose(sweep_offsets(np.array([[1.0, 0, 0]]), 0.1), 0.05)


def test_lidar_noise_and_dropout():
    hist = PoseHistory()
    hist.add(0.0, np.eye(4))
    pts = np.random.default_rng(0).uniform(-10, 10, (5000, 3))
    out, tau, _ = lidar_realism(np.concatenate([pts, np.full((10, 3), np.nan)]), 0.0, hist,
                                TwinNoise(lidar_sweep_distortion=False), np.random.default_rng(0), 0.1)
    assert 0.95 * 5000 < len(out) < 0.995 * 5000 and len(tau) == len(out)


def test_camera_blur_gain_noise():
    rng = np.random.default_rng(0)
    img = np.zeros((40, 60, 3), np.uint8)
    img[:, 30] = 255  # a vertical line
    n = TwinNoise(camera_pixel_noise=0.0)
    draw = TwinDraw(control_latency=0.0, camera_exposure=0.01, camera_gain=1.0)
    still = camera_realism(img, np.zeros(3), 600.0, draw, n, rng)
    assert np.array_equal(still, img)
    turning = camera_realism(img, np.array([0, 0, 1.0]), 600.0, draw, n, rng)
    assert (turning[20, :, 0] > 0).sum() == 6  # 1 rad/s * 10 ms * 600 px: smeared over 6 columns
    assert abs(int(turning[20, :, 0].astype(int).sum()) - 255) <= 6  # energy kept


def test_delay_line():
    d = DelayLine(0)
    d.write(0.010, 1)
    d.write(0.020, 2)
    assert d.read(0.005) == 0 and d.read(0.010) == 1 and d.read(0.5) == 2
