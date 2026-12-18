"""HIL / robot transports for the 50 Hz low-level loop: plain UDP (protocol.py) or Unitree DDS.

Both sides see the same calls, so ``scripts/hil_robot.py`` (robot computer) and the simulators only pick one:

    robot side:  link = robot_link("dds", iface="eno1");  s = link.poll() -> newest LowState or None;  link.send(cmd)
    sim side:    link = sim_link("dds", iface="enp5s0");  for c in link.poll(): ...;  link.send(state)

DDS is what the A2 Pro speaks: CycloneDDS 0.10.x (unitree_sdk2py), topics ``rt/lowstate`` (``unitree_go``
``LowState_``) and ``rt/lowcmd`` (``LowCmd_``, with Unitree's CRC32, ``head`` FE EF, ``level_flag`` FF, motor mode
0x01). ASSUMPTION until the robot is in hand: the A2 uses the ``unitree_go`` low-level messages like Go2 / B2 (the
SDK's A2 module uses ``unitree_go`` for its sport state; it has no low-level example), first 12 motors = legs in
SDK order (FR, FL, RR, RL x hip, thigh, calf).

Damping is sent as on the robot: kp 0, kd 2 (the UDP protocol has a mode byte instead). HIL-only extras that the
real messages have no field for ride in ``wireless_remote`` (40 bytes, the joystick on the robot):
  LowState: the simulator's route-harness velocity command (3 f32) and the stair hint (6 f32)
  LowCmd:   the command sequence number (u32) and the velocity command (3 f32, log only)
On the robot nothing reads them: the velocity command comes from the navigation stack instead (--cmd_from_sim off).
The state -> command round trip is measured on the simulator side: LowCmd.reserve = LowState.tick it was computed from.
"""
from __future__ import annotations

import socket
import struct
import threading
import time
from collections import deque
from typing import List, Optional

import numpy as np

from .protocol import CMD_PORT, CMD_SIZE, MODE_DAMP, MODE_RUN, N, STATE_PORT, STATE_SIZE, LowCmd, LowState

DAMP_KD = 2.0
# unitree_go LowCmd_ as Unitree's CRC packs it (unitree_sdk2py utils/crc.py: '<4B4IH2x' + 'B3x5f3I' * 20 + '4B' +
# '55Bx2I', 812 bytes; the CRC runs over the first 202 little-endian u32 words)
_MOTOR_DT = np.dtype({"names": ["mode", "q", "dq", "tau", "kp", "kd", "reserve"],
                      "formats": ["u1", "<f4", "<f4", "<f4", "<f4", "<f4", ("<u4", 3)],
                      "offsets": [0, 4, 8, 12, 16, 20, 24], "itemsize": 36})
_LOWCMD_DT = np.dtype({"names": ["head", "level_flag", "frame_reserve", "sn", "version", "bandwidth", "motor", "bms",
                                 "wireless_remote", "led", "fan", "gpio", "reserve", "crc"],
                       "formats": [("u1", 2), "u1", "u1", ("<u4", 2), ("<u4", 2), "<u2", (_MOTOR_DT, 20), ("u1", 4),
                                   ("u1", 40), ("u1", 12), ("u1", 2), "u1", "<u4", "<u4"],
                       "offsets": [0, 2, 3, 4, 12, 20, 24, 744, 748, 788, 800, 802, 804, 808], "itemsize": 812})


class FastLowCmdCrc:
    """Unitree's LowCmd CRC without the SDK's per-field Python packing (~1.5 ms per command on the Orin): the
    packed image is kept in a numpy record and only the fields the loop changes are written. Same result as
    ``unitree_sdk2py.utils.crc.CRC().Crc(cmd)`` (the simulator side checks every command with the SDK's CRC)."""

    def __init__(self):
        import ctypes

        from unitree_sdk2py.utils.crc import CRC

        self._lib = CRC().crc_lib
        self._ptr_t = ctypes.POINTER(ctypes.c_uint32)
        self.rec = np.zeros(1, _LOWCMD_DT)
        self.rec["head"] = (0xFE, 0xEF)
        self.rec["level_flag"] = 0xFF
        self._words = self.rec.view("<u4")
        self._p = self._words.ctypes.data_as(self._ptr_t)

    def __call__(self, mode, q, dq, tau, kp, kd, wireless_remote, reserve) -> int:
        m = self.rec["motor"][0]
        m["mode"][:N], m["q"][:N], m["dq"][:N], m["tau"][:N], m["kp"][:N], m["kd"][:N] = mode, q, dq, tau, kp, kd
        self.rec["wireless_remote"][0] = wireless_remote
        self.rec["reserve"] = reserve
        return int(self._lib.crc32_core(self._p, 202))
_HIL_STATE_EXTRA = struct.Struct("<9f")
_HIL_CMD_EXTRA = struct.Struct("<I3f")


# ---------------------------------------------------------------------------------------------------- UDP
class UdpRobotLink:
    def __init__(self, sim: str):
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("0.0.0.0", STATE_PORT))
        self.rx.setblocking(False)
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sim = sim
        self.newest: Optional[LowState] = None

    def poll(self) -> Optional[LowState]:
        """Newest state that arrived since the last call (None if nothing new)."""
        got = None
        while True:
            try:
                b, _ = self.rx.recvfrom(4096)
            except BlockingIOError:
                break
            if len(b) == STATE_SIZE:
                s = LowState.unpack(b)
                if got is None or s.seq > got.seq:
                    got = s
        return got

    def send(self, cmd: LowCmd):
        self.tx.sendto(cmd.pack(), (self.sim, CMD_PORT))


class UdpSimLink:
    def __init__(self, robot: str):
        self.tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rx.bind(("0.0.0.0", CMD_PORT))
        self.rx.setblocking(False)
        self.robot = robot

    def poll(self) -> List[LowCmd]:
        out = []
        while True:
            try:
                b, _ = self.rx.recvfrom(4096)
            except BlockingIOError:
                break
            if len(b) == CMD_SIZE:
                out.append(LowCmd.unpack(b))
        return out

    def send(self, st: LowState):
        self.tx.sendto(st.pack(), (self.robot, STATE_PORT))


# ---------------------------------------------------------------------------------------------------- DDS
_IFACE_CONFIG = """<?xml version="1.0" encoding="UTF-8" ?><CycloneDDS><Domain Id="any"><General><Interfaces>
<NetworkInterface name="$__IF_NAME__$" priority="default" multicast="default"/></Interfaces></General></Domain></CycloneDDS>"""


def _dds_init(domain: int, iface: str):
    import unitree_sdk2py.core.channel as ch

    # the SDK's interface config also turns on tracing to /tmp/cdds.LOG, which aborts here ("buffer overflow
    # detected", CycloneDDS 0.10.2): same config without the tracing
    ch.ChannelConfigHasInterface = _IFACE_CONFIG
    ch.ChannelFactoryInitialize(domain, iface or None)


class DdsRobotLink:
    """The robot computer's side: subscribe rt/lowstate, publish rt/lowcmd (exactly what runs on the A2 Pro).

    Raw CDR in and out (unitree_cdr.py): cyclonedds' Python (de)serializer costs ~1.3 ms per LowState_ and ~0.4 ms
    per LowCmd_ on the Orin. No listener: the motor board sends rt/lowstate at 500 Hz and a Python callback per
    sample would hold the GIL; the reader keeps only the newest sample and poll() takes it."""

    def __init__(self, domain: int = 0, iface: str = "", hil_extras: bool = True):
        from cyclonedds._clayer import ddspy_take, ddspy_write
        from cyclonedds.core import Policy, Qos
        from cyclonedds.pub import DataWriter
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from unitree_sdk2py.core.channel import ChannelFactory
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_

        from .unitree_cdr import LowCmdEncoder, LowStateDecoder

        _dds_init(domain, iface)
        self.hil_extras = hil_extras
        part = ChannelFactory()._ChannelFactory__participant
        self.writer = DataWriter(part, Topic(part, "rt/lowcmd", LowCmd_))
        self.reader = DataReader(part, Topic(part, "rt/lowstate", LowState_),
                                 Qos(Policy.History.KeepLast(1), Policy.Reliability.BestEffort))
        self._take, self._write = ddspy_take, ddspy_write
        self.dec, self.enc, self.crc = LowStateDecoder(N), LowCmdEncoder(N), FastLowCmdCrc()

    def poll(self) -> Optional[LowState]:
        got = self._take(self.reader._ref, 1)
        if isinstance(got, int) or not got or not got[0][1].valid_data:
            return None
        tick, quat, gyro, acc, q, dq, tau, wr = self.dec(got[0][0])
        nav = hint = None
        if self.hil_extras:
            ex = np.array(_HIL_STATE_EXTRA.unpack(wr[:_HIL_STATE_EXTRA.size]), np.float32)
            nav, hint = ex[:3], ex[3:9]
        return LowState(tick, 0.0, 0.0, quat, gyro, acc, q, dq, tau, nav, hint)

    def send(self, c: LowCmd):
        damp = c.mode == MODE_DAMP
        q = np.asarray(c.q, np.float32)
        kp = np.zeros(N, np.float32) if damp else np.asarray(c.kp, np.float32)
        kd = np.full(N, DAMP_KD, np.float32) if damp else np.asarray(c.kd, np.float32)
        reserve = int(c.state_seq) & 0xFFFFFFFF
        wr = (_HIL_CMD_EXTRA.pack(c.seq & 0xFFFFFFFF, *map(float, c.cmd_vel)) if self.hil_extras else b"").ljust(40, b"\0")
        crc = self.crc(1, q, 0.0, 0.0, kp, kd, np.frombuffer(wr, np.uint8), reserve)
        self.enc.set(1, q, 0.0, 0.0, kp, kd, wr, reserve, crc)
        ret = self._write(self.writer._ref, self.enc.bytes())
        if ret < 0:
            raise RuntimeError(f"rt/lowcmd write failed: {ret}")


class DdsSimLink:
    """The simulator's side (the robot's motor board in HIL): publish rt/lowstate, subscribe rt/lowcmd."""

    def __init__(self, domain: int = 0, iface: str = "", check_crc: bool = True):
        from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        _dds_init(domain, iface)
        self._q = deque()
        self._lock = threading.Lock()
        self.crc = CRC()
        self.check_crc = check_crc
        self.bad_crc = 0
        self.pub = ChannelPublisher("rt/lowstate", LowState_)
        self.pub.Init()
        self.sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
        self.sub.Init(self._on_cmd, 50)
        self.st = unitree_go_msg_dds__LowState_()
        self.st.head[0], self.st.head[1] = 0xFE, 0xEF

    def _on_cmd(self, msg):
        with self._lock:
            self._q.append(msg)

    def poll(self) -> List[LowCmd]:
        with self._lock:
            msgs, self._q = list(self._q), deque()
        out = []
        for m in msgs:
            if self.check_crc and self.crc.Crc(m) != m.crc:
                self.bad_crc += 1  # the motor board drops these
                continue
            mc = m.motor_cmd[:N]
            kp = np.array([x.kp for x in mc], np.float32)
            kd = np.array([x.kd for x in mc], np.float32)
            seq, vx, vy, wz = _HIL_CMD_EXTRA.unpack(bytes(m.wireless_remote[:_HIL_CMD_EXTRA.size]))
            mode = MODE_DAMP if not np.any(kp) else MODE_RUN
            out.append(LowCmd(seq, int(m.reserve), time.perf_counter(), np.array([x.q for x in mc], np.float32),
                              kp, kd, np.array([vx, vy, wz], np.float32), mode))
        return out

    def send(self, s: LowState):
        st = self.st
        st.tick = int(s.seq) & 0xFFFFFFFF
        st.imu_state.quaternion = [float(x) for x in s.quat]
        st.imu_state.gyroscope = [float(x) for x in s.gyro]
        st.imu_state.accelerometer = [float(x) for x in s.acc]
        for i in range(N):
            m = st.motor_state[i]
            m.q, m.dq, m.tau_est = float(s.q[i]), float(s.dq[i]), float(s.tau[i])
        nav = np.zeros(3, np.float32) if s.nav_cmd is None else s.nav_cmd
        hint = np.array([0, 1.5, 0, 1.5, 0, 0], np.float32) if s.hint is None else s.hint
        st.wireless_remote = list(_HIL_STATE_EXTRA.pack(*map(float, nav), *map(float, hint)).ljust(40, b"\0"))
        st.crc = self.crc.Crc(st)
        self.pub.Write(st)


def robot_link(kind: str, sim: str = "", domain: int = 0, iface: str = ""):
    return DdsRobotLink(domain, iface) if kind == "dds" else UdpRobotLink(sim)


def sim_link(kind: str, robot: str = "", domain: int = 0, iface: str = ""):
    return DdsSimLink(domain, iface) if kind == "dds" else UdpSimLink(robot)
