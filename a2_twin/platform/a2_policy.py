"""A2 Pro leg policy at deploy time: velocity command + proprioception -> 12 joint position targets (numpy/ONNX).

This is the A2 Pro backend's core, kept free of any simulator or SDK so it runs the same in Isaac, on the robot
and in tests. It rebuilds exactly the observation the policy was trained on (Unitree's deploy.yaml layout, see
a2_twin/robots/a2.py and scripts/isaac_eval_a2_policy.py):

  base angular velocity (3, body), projected gravity (3, body), command (3), gait phase sin/cos (2, period 0.6 s,
  zero while |command| < 0.1), joint pos - default (12), joint vel (12), last action (12) = 47 per frame

For the history student (v3 / v4) the input is the last 5 frames, oldest first (235); after ``reset`` every slot
holds the current frame. Joint order is the policy's (FL, FR, RL, RR x hip, thigh, calf); the Unitree SDK's motor
order is FR, FL, RR, RL: ``to_sdk`` / ``from_sdk`` convert. Target = default + 0.25 * action.
"""
from __future__ import annotations

import math
import re

import numpy as np

from ..robots.a2 import A2, JOINTS, LEGS, SDK_ORDER

HISTORY = 5
FRAME = 47
STAND_CMD = 0.1  # |command| below this: gait phase is zero (training: a2_supermimic/state.py)

# SDK motor index i holds policy joint SDK_TO_POLICY[i]
SDK_TO_POLICY = np.array([LEGS.index(leg) * 3 + k for leg in SDK_ORDER for k in range(3)])
POLICY_TO_SDK = np.argsort(SDK_TO_POLICY)


def default_joint_pos() -> np.ndarray:
    """Default standing pose in policy order (from the regexes of A2.default_joint_pos)."""
    q = np.zeros(len(JOINTS))
    for i, name in enumerate(JOINTS):
        for pattern, v in A2.default_joint_pos.items():
            if re.fullmatch(pattern, name):
                q[i] = v
    return q


def to_sdk(policy_order: np.ndarray) -> np.ndarray:
    return np.asarray(policy_order)[SDK_TO_POLICY]


def from_sdk(sdk_order: np.ndarray) -> np.ndarray:
    return np.asarray(sdk_order)[POLICY_TO_SDK]


def projected_gravity(quat_wxyz) -> np.ndarray:
    """Unit gravity (0, 0, -1) expressed in the body frame."""
    w, x, y, z = quat_wxyz
    return -np.array([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)])


# stair hint with no information (hints.py neutral("stairs")): no stairs, edges at the look-ahead, confidence 0
STAIR_HINT_NEUTRAL = np.array([0.0, 1.5, 0.0, 1.5, 0.0, 0.0], np.float32)


class LegPolicyRunner:
    """Call ``step`` every 20 ms (50 Hz) with the latest state; send the returned targets to the 12 leg motors
    (PD gains: hip / thigh 100 / 4, calf 150 / 6, as in training)."""

    def __init__(self, onnx_path: str, history: int | None = None):
        import onnxruntime as ort

        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        width = inp.shape[-1]
        # the history length follows from the input width (n * 47); a terrain-hint student
        # (training/a2_supermimic/hints.py) takes 6 extra values after the history
        hint = 0 if width % FRAME == 0 else len(STAIR_HINT_NEUTRAL)
        self.history = (width - hint) // FRAME if history is None else history
        self.extra = width - self.history * FRAME
        if self.extra not in (0, len(STAIR_HINT_NEUTRAL)):
            raise ValueError(f"{onnx_path}: input width {width} is not n * {FRAME} or n * {FRAME} + "
                             f"{len(STAIR_HINT_NEUTRAL)} (stair hint)")
        self.default = default_joint_pos()
        self.reset()

    def reset(self) -> None:
        """Start of a run / after the robot was picked up: clear the history and the gait clock."""
        self.clock = 0.0
        self.last_action = np.zeros(len(JOINTS), np.float32)
        self.buf = None

    def observation(self, cmd, ang_vel, quat_wxyz, joint_pos, joint_vel) -> np.ndarray:
        """One 47-value frame (policy joint order)."""
        cmd = np.asarray(cmd, np.float32)
        phase = np.zeros(2, np.float32)
        if np.linalg.norm(cmd) >= STAND_CMD:
            ph = (self.clock % A2.gait_period) / A2.gait_period
            phase[:] = math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)
        return np.concatenate([np.asarray(ang_vel, np.float32), projected_gravity(quat_wxyz).astype(np.float32),
                               cmd, phase, (np.asarray(joint_pos) - self.default).astype(np.float32),
                               np.asarray(joint_vel, np.float32), self.last_action])

    def step(self, cmd, ang_vel, quat_wxyz, joint_pos, joint_vel, hint=None) -> np.ndarray:
        """Joint position targets (policy order, rad) for this control step. ``hint``: the stair hint (p_stairs,
        d1, r1, d2, r2, confidence) for a hint student; None = no information (the student walks blind)."""
        frame = self.observation(cmd, ang_vel, quat_wxyz, joint_pos, joint_vel)
        if self.buf is None:
            self.buf = np.repeat(frame[None], self.history, 0)
        else:
            self.buf = np.concatenate([self.buf[1:], frame[None]])
        x = self.buf.reshape(1, -1)
        if self.extra:
            h = STAIR_HINT_NEUTRAL if hint is None else np.asarray(hint, np.float32)
            x = np.concatenate([x, h[None]], 1)
        action = self.session.run(None, {self.input_name: x})[0][0].astype(np.float32)
        self.last_action = action
        self.clock += A2.control_dt
        return self.default + A2.action_scale * action
