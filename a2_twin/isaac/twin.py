"""The A2 Pro digital twin in Isaac: physics + the leg policy + sensor realism, behind ``RobotInterface``.

The upper stack (navigation, perception) drives it exactly like the real robot: velocity in, sensors and odometry
out, all stamped in the robot clock, which here is simulation time (the twin runs slower than real time with
cameras on; anything time-based in the stack must use ``now()``, never the wall clock). ``step()`` advances one
control period (20 ms):

- the leg policy (``LegPolicyRunner``, the deployed ONNX) reads noisy joint states and the noisy IMU; its targets
  reach the motors ``control_latency`` later (Jetson + network + driver, drawn per run)
- IMU at 200 Hz, odometry at 50 Hz (leg odometry with LocalOdometry's drift), LiDARs at 10 Hz with sweep
  distortion, camera at 15 Hz with motion blur: each with its own latency, jitter, drops and stamp error
  (a2_twin/platform/sensor_model.py, every value ASSUMED until measured)
- the stack's own compute time (lockstep, default): the wall time between ``step()`` returning and the next
  ``send_velocity`` is charged to simulated time (x ``compute.scale`` for the target computer): the command acts
  that much later and the next ``step()`` returns only once the stack would have finished on the robot
- or real time (``run_realtime``): the twin is paced to the wall clock on the main thread while the stack runs
  concurrently in other threads / processes; every interface call is thread-safe

    cfg = MySceneCfg(...); add_a2(cfg, pos, yaw)   # any scene with a ground; camera=False for a blind twin
    sim = SimulationContext(SimulationCfg(dt=TWIN_DT, render_interval=DECIM)); scene = InteractiveScene(cfg)
    # the robot with the AIRBOT Play + G2 arm: add_a2(cfg, ..., spec=A2_ARM); it stays folded until send_arm
    sim.reset(); twin = IsaacTwin(sim, scene, A2_PRO, A2_PRO.leg_policy)
    while ...: twin.send_velocity(0.6, 0, 0.1); twin.step(); cloud = twin.point_cloud("front_lidar")
"""
from __future__ import annotations

import math
import threading
from typing import Callable, Dict, Optional

import numpy as np
import torch

from ..localization import LocalOdometry, OdometryNoise
from ..platform.a2_policy import LegPolicyRunner
from ..platform.interface import Image, Imu, JointState, Odometry, PointCloud, RobotInterface
from ..platform.profiles import RobotProfile
from ..platform.timing import ComputeAccounting, RealtimePacer
from ..platform.sensor_model import (DelayLine, ImuModel, PoseHistory, Stream, TwinNoise, camera_realism, describe,
                                     lidar_realism)
from ..robots.a2 import A2, ARM_JOINTS, JOINTS, g2_fingers

TWIN_DT = 1 / 200
DECIM = int(round(A2.control_dt / TWIN_DT))


def _quat_to_R(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _mount_T(mount) -> np.ndarray:
    T = np.eye(4)
    yaw = math.atan2(mount.forward[1], mount.forward[0])
    T[:3, :3] = [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
    T[:3, 3] = mount.pos
    return T


class IsaacTwin(RobotInterface):
    def __init__(self, sim, scene, profile: RobotProfile, policy_onnx: str, noise: TwinNoise = TwinNoise(),
                 seed: int = 0, odometry_noise: OdometryNoise = OdometryNoise(),
                 compute: Optional[ComputeAccounting] = None):
        super().__init__(profile)
        self.compute = compute if compute is not None else ComputeAccounting()
        self.lock = threading.RLock()
        self.sim, self.scene, self.noise = sim, scene, noise
        self.rng = np.random.default_rng(seed)
        self.draw = noise.sample(self.rng)
        # the control loop's noise (encoders, gyro, latency jitter) has its own stream, so switching sensors on or
        # off (camera, LiDARs) does not change what the leg policy sees
        self.ctrl_rng = np.random.default_rng([seed, 1])
        self.robot = scene["robot"]
        self.dev = sim.device
        self.idx = torch.tensor([self.robot.joint_names.index(j) for j in JOINTS], device=self.dev)
        # arm (AIRBOT Play: arm_joint1..6, G2 fingers arm_joint7 / 8) when the robot was spawned with it
        self.arm_names = tuple(j for j in ARM_JOINTS if j in self.robot.joint_names)
        self.arm_idx = (torch.tensor([self.robot.joint_names.index(j) for j in self.arm_names], device=self.dev)
                        if len(self.arm_names) == len(ARM_JOINTS) else None)
        self._arm = DelayLine(np.zeros(len(ARM_JOINTS)))  # folded, gripper closed
        self.policy = LegPolicyRunner(policy_onnx)
        self.t = 0.0
        self._targets = DelayLine(self.policy.default.copy())
        self._cmd = DelayLine((np.zeros(3), -math.inf))  # (command, sim time it takes effect)
        self._damped = False
        self.imu_model = ImuModel(noise.imu, self.rng)
        self.streams: Dict[str, Stream] = {"imu": Stream(noise.imu_stream, self.rng, "imu"),
                                           "odom": Stream(noise.odom_stream, self.rng, "odom")}
        self.lidars = [k for k in ("front_lidar", "rear_lidar") if k in scene.keys()]
        for k in self.lidars:
            self.streams[k] = Stream(noise.lidar_stream, self.rng, k)
        self.camera = "front_camera" if "front_camera" in scene.keys() else None
        if self.camera:
            self.streams["camera"] = Stream(noise.camera_stream, self.rng, "camera")
            w = profile.camera_resolution[0]
            self.focal_px = w / (2 * math.tan(math.radians(profile.camera_hfov_deg) / 2))
        self.mounts = {k: _mount_T(profile.sensors[k]) for k in self.lidars}
        self.poses = {k: PoseHistory() for k in self.lidars}
        self.odom = LocalOdometry(noise=odometry_noise, seed=seed)
        self.scene.update(TWIN_DT)  # Isaac's IMU learns its dt in update(): reading it before raises
        self._record_poses()

    # --- simulation ---------------------------------------------------------------------------------------
    def info(self) -> dict:
        """What this run drew (log it with the run)."""
        return {"draw": vars(self.draw), "compute": self.compute.stats(), "stream_latency": {k: s.latency for k, s in self.streams.items()},
                "stream_stamp_error": {k: s.stamp_error for k, s in self.streams.items()}, "noise": describe(self.noise)}

    def _body(self):
        d = self.robot.data
        return d.root_pos_w[0].cpu().numpy(), d.root_quat_w[0].cpu().numpy()

    def _record_poses(self) -> None:
        p, q = self._body()
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _quat_to_R(q), p
        for k in self.lidars:
            self.poses[k].add(self.t, T @ self.mounts[k])

    def _true_imu(self):
        imu = self.scene["imu"].data
        return (imu.quat_w[0].cpu().numpy(), imu.ang_vel_b[0].cpu().numpy(), imu.lin_acc_b[0].cpu().numpy())

    def step(self) -> None:
        """Advance one control period, and further while the stack is still 'computing' (ComputeAccounting)."""
        with self.lock:
            self._period()
            while self.t + 1e-9 < self.compute.busy_until:
                self._period()
            self.compute.released(self.t)

    def run_realtime(self, seconds: float, on_tick: Optional[Callable[[], None]] = None) -> dict:
        """Real-time mode: step the simulation paced to the wall clock (call from the main thread; the stack
        runs in other threads and calls the interface concurrently). Returns the pacing statistics."""
        self.compute.scale = 0.0  # the stack's compute time is real here
        pacer = RealtimePacer()
        end = self.t + seconds
        while self.t < end:
            with self.lock:
                self._period()
            pacer.wait(self.t)
            if on_tick is not None:
                on_tick()
        return pacer.stats(self.t)

    def _period(self) -> None:
        """One control period: policy on the (noisy) state now, motors get it after the control latency;
        physics at 200 Hz; sensors captured on their own schedules."""
        d = self.robot.data
        q = d.joint_pos[0, self.idx].cpu().numpy() + self.ctrl_rng.normal(0, self.noise.joint_pos_noise or 1e-12, 12)
        dq = d.joint_vel[0, self.idx].cpu().numpy() + self.ctrl_rng.normal(0, self.noise.joint_vel_noise or 1e-12, 12)
        quat, gyro, _ = self._true_imu()
        gyro_n = gyro + self.imu_model.gyro_bias + self.ctrl_rng.normal(0, self.noise.imu.gyro_noise or 1e-12, 3)
        cmd, cmd_t = self._cmd.read(self.t)
        if self.t - cmd_t > self.profile.cmd_timeout:
            cmd = np.zeros(3)
        if not self._damped:
            target = self.policy.step(cmd, gyro_n, quat, q, dq)
            lat = max(0.0, self.draw.control_latency + self.ctrl_rng.normal(0, self.noise.control_jitter or 1e-12))
            self._targets.write(self.t + lat, target)
        full = self.robot.data.default_joint_pos.clone()
        for _ in range(DECIM):
            full[0, self.idx] = torch.as_tensor(self._targets.read(self.t), device=self.dev, dtype=full.dtype)
            if self.arm_idx is not None:
                full[0, self.arm_idx] = torch.as_tensor(self._arm.read(self.t), device=self.dev, dtype=full.dtype)
            self.robot.set_joint_position_target(full)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(TWIN_DT)
            self.t += TWIN_DT
            self._record_poses()
            self._capture_fast()
        self._capture_slow()

    def _capture_fast(self) -> None:
        d = self.robot.data
        quat, gyro, acc = self._true_imu()
        g, a = self.imu_model.apply(TWIN_DT, gyro, acc)
        if self.streams["imu"].due(self.t):
            self.streams["imu"].push(self.t, Imu(self.t + self.streams["imu"].stamp_error, tuple(quat), tuple(g), tuple(a)))
        R = _quat_to_R(quat)
        v_b = R.T @ d.root_lin_vel_w[0].cpu().numpy()
        self.odom.step(TWIN_DT, v_b[:2], float(gyro[2]))
        if self.streams["odom"].due(self.t):
            s = self.streams["odom"]
            self.streams["odom"].push(self.t, Odometry(self.t + s.stamp_error, *self.odom.pose, float(v_b[0]),
                                                       float(v_b[1]), float(gyro[2]), source="leg"))

    def _capture_slow(self) -> None:
        for k in self.lidars:
            s = self.streams[k]
            if s.due(self.t):
                hits = self.scene[k].data.ray_hits_w[0].cpu().numpy()
                xyz, tau, t0 = lidar_realism(hits, self.t, self.poses[k], self.noise, self.rng, s.period)
                s.push(self.t, PointCloud(t0 + s.stamp_error, k, xyz, t_offset=tau))
        if self.camera and self.streams["camera"].due(self.t):
            cam = self.scene[self.camera]
            self.sim.render()
            cam.update(TWIN_DT, force_recompute=True)
            rgb = cam.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8)
            gyro = self._true_imu()[1]
            img = camera_realism(rgb, gyro, self.focal_px, self.draw, self.noise, self.rng)
            s = self.streams["camera"]
            s.push(self.t, Image(self.t + s.stamp_error, "camera", img))

    def true_pose(self):
        """Ground truth (x, y, yaw) in the world: evaluation only, never for the stack."""
        p, q = self._body()
        return float(p[0]), float(p[1]), math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))

    # --- RobotInterface (thread-safe: the stack may call from other threads in real-time mode) -------------
    def now(self) -> float:
        return self.t

    def _latest(self, stream: str, required: bool):
        with self.lock:
            s = self.streams.get(stream)
            m = s.poll(self.t) if s is not None else None
        if m is None and required:
            raise RuntimeError(f"no {stream} message yet (step the twin first)")
        return None if m is None else m.payload

    def imu(self) -> Imu:
        return self._latest("imu", True)

    def odometry(self) -> Odometry:
        return self._latest("odom", True)

    def point_cloud(self, sensor: str) -> Optional[PointCloud]:
        return self._latest(sensor, False) if sensor in self.lidars else None

    def image(self, sensor: str = "camera") -> Optional[Image]:
        return self._latest("camera", False)

    def joint_state(self) -> JointState:
        with self.lock:
            d = self.robot.data
            idx = self.idx if self.arm_idx is None else torch.cat([self.idx, self.arm_idx])
            names = JOINTS if self.arm_idx is None else JOINTS + self.arm_names
            n = len(names)
            q = d.joint_pos[0, idx].cpu().numpy() + self.rng.normal(0, self.noise.joint_pos_noise or 1e-12, n)
            dq = d.joint_vel[0, idx].cpu().numpy() + self.rng.normal(0, self.noise.joint_vel_noise or 1e-12, n)
            return JointState(self.t, names, q, dq)

    def reset_odometry(self) -> None:
        with self.lock:
            self.odom.reset()
            self.streams["odom"].reset()

    def _send_velocity(self, vx: float, vy: float, wz: float) -> None:
        with self.lock:
            eff = self.compute.command_time(self.t)
            self._cmd.write(eff, (np.array([vx, vy, wz]), eff))

    def _send_arm(self, joint_pos: np.ndarray, gripper: float) -> None:
        """Arm targets take effect after the same command path as velocities (compute accounting); the arm's
        own servos (position PD, vendor torque limits) track them."""
        if self.arm_idx is None:
            raise RuntimeError("this twin's robot was spawned without its arm: add_a2(..., spec=A2_ARM)")
        with self.lock:
            self._arm.write(self.compute.command_time(self.t), np.r_[joint_pos, g2_fingers(gripper)])

    def emergency_damp(self) -> None:
        with self.lock:
            self._damped = True
            self.robot.write_joint_stiffness_to_sim(torch.zeros_like(self.robot.data.joint_stiffness))
