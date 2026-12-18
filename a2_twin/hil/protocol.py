"""HIL wire format: Unitree-style low-level state and command, over plain UDP.

Stand-in for Unitree's DDS ``rt/lowstate`` / ``rt/lowcmd`` (building CycloneDDS on the Jetson is not done yet):
same content, motor order of the SDK (FR, FL, RR, RL x hip, thigh, calf), so the robot side only swaps the
transport when it moves to the real SDK. Little-endian, fixed size.

LowState (simulator -> robot computer): seq, sim time, sender wall clock (for round trips), IMU quaternion
(w, x, y, z), gyro, accelerometer (body), motor q, dq, tau, and a velocity command (vx, vy, wz) from the
simulator's route harness (the navigation stack's place: zeros when the robot side runs its own profile), and
the stair hint (p_stairs, d1, r1, d2, r2, confidence; confidence 0 = none) the robot's elevation map would give.
LowCmd (robot computer -> simulator): seq, seq of the state it was computed from, sender wall clock, motor q
targets, kp, kd, the velocity command (log only), mode (0 = run, 1 = damping).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

N = 12
STATE_PORT = 15002  # on the robot computer
CMD_PORT = 15001  # on the simulator
MODE_RUN, MODE_DAMP = 0, 1

_STATE = struct.Struct("<Idd" + "f" * (4 + 3 + 3 + 3 * N + 3 + 6))
_CMD = struct.Struct("<IId" + "f" * (3 * N + 3) + "B")


@dataclass
class LowState:
    seq: int
    sim_t: float
    wall: float
    quat: np.ndarray  # (4,) w x y z
    gyro: np.ndarray  # (3,)
    acc: np.ndarray  # (3,)
    q: np.ndarray  # (12,) SDK order
    dq: np.ndarray
    tau: np.ndarray
    nav_cmd: np.ndarray = None  # (3,) vx, vy, wz from the simulator's route harness
    hint: np.ndarray = None  # (6,) stair hint; None / confidence 0 = no information

    def pack(self) -> bytes:
        nav = np.zeros(3, np.float32) if self.nav_cmd is None else self.nav_cmd
        hint = np.array([0, 1.5, 0, 1.5, 0, 0], np.float32) if self.hint is None else self.hint
        return _STATE.pack(self.seq, self.sim_t, self.wall, *self.quat, *self.gyro, *self.acc, *self.q, *self.dq,
                           *self.tau, *nav, *hint)

    @staticmethod
    def unpack(b: bytes) -> "LowState":
        v = _STATE.unpack(b)
        f = np.array(v[3:], np.float32)
        return LowState(v[0], v[1], v[2], f[0:4], f[4:7], f[7:10], f[10:22], f[22:34], f[34:46], f[46:49], f[49:55])


@dataclass
class LowCmd:
    seq: int
    state_seq: int
    wall: float
    q: np.ndarray  # (12,) SDK order, rad
    kp: np.ndarray
    kd: np.ndarray
    cmd_vel: np.ndarray  # (3,) for the log
    mode: int = MODE_RUN

    def pack(self) -> bytes:
        return _CMD.pack(self.seq, self.state_seq, self.wall, *self.q, *self.kp, *self.kd, *self.cmd_vel, self.mode)

    @staticmethod
    def unpack(b: bytes) -> "LowCmd":
        v = _CMD.unpack(b)
        f = np.array(v[3:-1], np.float32)
        return LowCmd(v[0], v[1], v[2], f[0:12], f[12:24], f[24:36], f[36:39], v[-1])


STATE_SIZE, CMD_SIZE = _STATE.size, _CMD.size
