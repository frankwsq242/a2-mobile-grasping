"""``RobotInterface`` backend for the simplified grasp scene (MuJoCo, robot standing still).

The grasp skill (scripted expert now, ACT later) only uses what it will have on the A2 Pro: ``now()``,
``joint_state()``, ``image("camera" | "wrist_camera")``, ``send_arm()``, ``stop()``. So the same skill code runs on
``IsaacTwin`` later by swapping the backend. ``item_pose()`` is simulator truth, like ``IsaacTwin.true_pose()``:
for the scripted expert and for scoring only, never for the learned policy.

Control period 20 ms (``step()``), as the twin. Cameras deliver frames at their own rate and ``image()`` returns the
newest one with its capture stamp. No sensor noise / latency yet (TwinNoise comes with the Isaac port).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Optional

import mujoco
import numpy as np

from a2_twin.platform.interface import Image, Imu, JointState, Odometry, RobotInterface
from a2_twin.platform.profiles import A2_PRO, RobotProfile
from a2_twin.robots.a2 import ARM_JOINTS, JOINTS, SensorMount, g2_fingers

from .scene import ARM, BASE_HEIGHT, FINGERS, RIND, WRIST_CAM_IN_LINK6, Item, build, legs_default

CONTROL_DT = 0.02  # s, as the twin and the A2 Pro leg loop


@dataclass(frozen=True)
class CameraCfg:
    rate: float  # Hz
    size: tuple  # (w, h) rendered; the A2 front camera is 1280 x 720, rendered smaller here to keep data small


CAMERAS = {
    "camera": CameraCfg(rate=15.0, size=(640, 360)),  # twin: 15 Hz; same view as 1280 x 720, half resolution
    "wrist_camera": CameraCfg(rate=30.0, size=(320, 240)),  # ASSUMED: not on the robot today
}
# the profile the skill sees: the final's A2 Pro plus the (hypothetical) wrist camera mount
A2_PRO_WRIST = replace(A2_PRO, name="a2_pro_wrist_cam",
                       sensors={**A2_PRO.sensors, "wrist_camera": SensorMount("arm_link6", WRIST_CAM_IN_LINK6,
                                                                              (0.0, 0.0, 1.0))})


class SimArmRobot(RobotInterface):
    def __init__(self, profile: RobotProfile = A2_PRO_WRIST, item: Item = RIND, cameras: Dict[str, CameraCfg] = CAMERAS,
                 render: bool = True):
        super().__init__(profile)
        self.item = item
        self.m = build(item).compile()
        self.d = mujoco.MjData(self.m)
        self.substeps = int(round(CONTROL_DT / self.m.opt.timestep))
        self.cams = dict(cameras)
        self._renderers = {n: mujoco.Renderer(self.m, c.size[1], c.size[0]) for n, c in self.cams.items()} if render else {}
        self._frames: Dict[str, Optional[Image]] = {}
        self._next_frame: Dict[str, float] = {}
        self.arm_act = np.array([self.m.actuator(j).id for j in ARM + FINGERS])
        self.arm_q = np.array([self.m.joint(j).qposadr[0] for j in ARM + FINGERS])
        self.arm_v = np.array([self.m.joint(j).dofadr[0] for j in ARM + FINGERS])
        self.item_q = self.m.joint("item_free").qposadr[0]
        self.names = tuple(JOINTS) + tuple(ARM_JOINTS)
        self.leg_q = np.array([self.m.joint(j).qposadr[0] for j in JOINTS])
        self.leg_v = np.array([self.m.joint(j).dofadr[0] for j in JOINTS])
        self.velocity_requests = 0  # nonzero send_velocity calls: the base cannot move in this scene

    # --- episode ------------------------------------------------------------------------------------------
    def reset(self, item_xy_yaw=(0.43, 0.0, 0.0)) -> None:
        mujoco.mj_resetData(self.m, self.d)
        legs_default(self.m, self.d)
        x, y, yaw = item_xy_yaw
        self.d.qpos[self.item_q:self.item_q + 7] = [x, y, -BASE_HEIGHT + self.item.size[2] / 2 + 0.002,
                                                    np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self._send_arm(np.zeros(6), 0.0)  # folded, gripper closed
        mujoco.mj_forward(self.m, self.d)
        for _ in range(25):  # let the item settle (0.1 s), then start the clock
            mujoco.mj_step(self.m, self.d)
        self.d.time = 0.0
        self._frames = {n: None for n in self.cams}
        self._next_frame = {n: 0.0 for n in self.cams}
        self._capture()

    def step(self) -> None:
        """Advance one control period (20 ms)."""
        for _ in range(self.substeps):
            mujoco.mj_step(self.m, self.d)
        self._capture()

    def _capture(self) -> None:
        for n, r in self._renderers.items():
            if self.d.time + 1e-9 >= self._next_frame[n]:
                r.update_scene(self.d, n)
                self._frames[n] = Image(float(self.d.time), n, r.render().copy())
                self._next_frame[n] += 1.0 / self.cams[n].rate

    # --- RobotInterface -------------------------------------------------------------------------------------
    def now(self) -> float:
        return float(self.d.time)

    def imu(self) -> Imu:
        return Imu(self.now(), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 9.81))

    def joint_state(self) -> JointState:
        idx_q = np.r_[self.leg_q, self.arm_q]
        idx_v = np.r_[self.leg_v, self.arm_v]
        return JointState(self.now(), self.names, self.d.qpos[idx_q].copy(), self.d.qvel[idx_v].copy())

    def odometry(self) -> Odometry:
        return Odometry(self.now(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, "sim")

    def reset_odometry(self) -> None:
        pass

    def point_cloud(self, sensor: str):
        return None

    def image(self, sensor: str = "camera") -> Optional[Image]:
        return self._frames.get(sensor)

    def _send_velocity(self, vx: float, vy: float, wz: float) -> None:
        if (vx, vy, wz) != (0.0, 0.0, 0.0):
            self.velocity_requests += 1

    def emergency_damp(self) -> None:
        pass

    def _send_arm(self, joint_pos: np.ndarray, gripper: float) -> None:
        self.d.ctrl[self.arm_act] = np.r_[joint_pos, g2_fingers(gripper)]

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers = {}

    # --- simulator truth: expert and scoring only -----------------------------------------------------------
    def item_pose(self):
        """(x, y, z, yaw) of the item in the body frame. NOT for the learned policy."""
        q = self.d.qpos[self.item_q:self.item_q + 7]
        w, x, y, z = q[3:7]
        return float(q[0]), float(q[1]), float(q[2]), float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def item_height(self) -> float:
        """Item centre above its resting height, m."""
        return self.item_pose()[2] - (-BASE_HEIGHT + self.item.size[2] / 2)

    def ground_z(self) -> float:
        """Ground height under the item in the body frame (the base never moves here)."""
        return -BASE_HEIGHT

    def grasp_success(self) -> bool:
        return self.item_height() > 0.08 and self.fingers_touch_item()

    def fingers_touch_item(self) -> bool:
        item = self.m.geom("item").id
        left = right = False
        for c in self.d.contact[:self.d.ncon]:
            other = c.geom2 if c.geom1 == item else c.geom1 if c.geom2 == item else None
            if other is None:
                continue
            body = self.m.body(self.m.geom_bodyid[other]).name
            left |= body == "arm_g2_left_link"
            right |= body == "arm_g2_right_link"
        return left and right
