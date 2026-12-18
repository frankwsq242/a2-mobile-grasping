"""Fast encode / decode of Unitree's ``unitree_go`` LowState_ / LowCmd_ DDS samples (raw CDR bytes, numpy offsets).

cyclonedds' Python (de)serializer walks every field in Python: on the Jetson Orin ~1.3 ms to decode one LowState_
and ~0.4 ms to encode a LowCmd_, i.e. most of the 50 Hz loop's transport time. These messages are fixed size (no
sequences or strings), so every field sits at a fixed offset in the XCDR1 little-endian body: computed here from the
IDL member list with the CDR alignment rule (each primitive aligned to its own size, no struct padding), and checked
against cyclonedds' own serializer in tests/test_unitree_cdr.py.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

HEADER = b"\x00\x01\x00\x00"  # CDR little endian, XCDR1

_MOTOR_CMD = [("mode", "u1", 1), ("q", "<f4", 1), ("dq", "<f4", 1), ("tau", "<f4", 1), ("kp", "<f4", 1),
              ("kd", "<f4", 1), ("reserve", "<u4", 3)]
_MOTOR_STATE = [("mode", "u1", 1), ("q", "<f4", 1), ("dq", "<f4", 1), ("ddq", "<f4", 1), ("tau_est", "<f4", 1),
                ("q_raw", "<f4", 1), ("dq_raw", "<f4", 1), ("ddq_raw", "<f4", 1), ("temperature", "u1", 1),
                ("lost", "<u4", 1), ("reserve", "<u4", 2)]
_IMU = [("quaternion", "<f4", 4), ("gyroscope", "<f4", 3), ("accelerometer", "<f4", 3), ("rpy", "<f4", 3),
        ("temperature", "u1", 1)]
_BMS_STATE = [("version_high", "u1", 1), ("version_low", "u1", 1), ("status", "u1", 1), ("soc", "u1", 1),
              ("current", "<i4", 1), ("cycle", "<u2", 1), ("bq_ntc", "u1", 2), ("mcu_ntc", "u1", 2),
              ("cell_vol", "<u2", 15)]
_HEAD = [("head", "u1", 2), ("level_flag", "u1", 1), ("frame_reserve", "u1", 1), ("sn", "<u4", 2),
         ("version", "<u4", 2), ("bandwidth", "<u2", 1)]
LOW_CMD = _HEAD + [("motor_cmd", _MOTOR_CMD, 20), ("bms_cmd", [("off", "u1", 1), ("reserve", "u1", 3)], 1),
                   ("wireless_remote", "u1", 40), ("led", "u1", 12), ("fan", "u1", 2), ("gpio", "u1", 1),
                   ("reserve", "<u4", 1), ("crc", "<u4", 1)]
LOW_STATE = _HEAD + [("imu_state", _IMU, 1), ("motor_state", _MOTOR_STATE, 20), ("bms_state", _BMS_STATE, 1),
                     ("foot_force", "<i2", 4), ("foot_force_est", "<i2", 4), ("tick", "<u4", 1),
                     ("wireless_remote", "u1", 40), ("bit_flag", "u1", 1), ("adc_reel", "<f4", 1),
                     ("temperature_ntc1", "u1", 1), ("temperature_ntc2", "u1", 1), ("power_v", "<f4", 1),
                     ("power_a", "<f4", 1), ("fan_frequency", "<u2", 4), ("reserve", "<u4", 1), ("crc", "<u4", 1)]


def layout(members: List, prefix: str = "", off: int = 0) -> Tuple[Dict[str, Tuple[int, str, int]], int]:
    """{dotted name: (body offset, dtype, count)} for every primitive leaf, and the body size."""
    out = {}
    for name, typ, count in members:
        if isinstance(typ, list):
            for i in range(count):
                sub, off = layout(typ, f"{prefix}{name}[{i}].", off) if count > 1 else layout(typ, f"{prefix}{name}.", off)
                out.update(sub)
        else:
            size = np.dtype(typ).itemsize
            off = (off + size - 1) // size * size
            out[prefix + name] = (off, typ, count)
            off += size * count
    return out, off


CMD_FIELDS, CMD_SIZE = layout(LOW_CMD)
STATE_FIELDS, STATE_SIZE = layout(LOW_STATE)


def _strided(fields, fmt, n):
    offs = [fields[fmt.format(i)][0] for i in range(n)]
    return np.asarray(offs) + 4  # past the CDR header


class LowStateDecoder:
    """Raw LowState_ sample (header + body) -> the fields the leg loop uses, without the Python deserializer."""

    def __init__(self, n_motors: int = 12):
        f = STATE_FIELDS
        self.n = n_motors
        self.o_quat = f["imu_state.quaternion"][0] + 4
        self.o_gyro = f["imu_state.gyroscope"][0] + 4
        self.o_acc = f["imu_state.accelerometer"][0] + 4
        self.o_tick = f["tick"][0] + 4
        self.o_wr = f["wireless_remote"][0] + 4
        self.o_q = _strided(f, "motor_state[{}].q", n_motors)
        self.o_dq = _strided(f, "motor_state[{}].dq", n_motors)
        self.o_tau = _strided(f, "motor_state[{}].tau_est", n_motors)
        self.size = STATE_SIZE + 4

    def __call__(self, b: bytes):
        a = np.frombuffer(b, np.uint8)
        f4 = lambda o, k: a[o:o + 4 * k].view("<f4")  # noqa: E731
        idx = np.add.outer(self.o_q, np.arange(4)).ravel()
        q = a[idx].view("<f4")
        dq = a[np.add.outer(self.o_dq, np.arange(4)).ravel()].view("<f4")
        tau = a[np.add.outer(self.o_tau, np.arange(4)).ravel()].view("<f4")
        tick = int(a[self.o_tick:self.o_tick + 4].view("<u4")[0])
        return (tick, f4(self.o_quat, 4).copy(), f4(self.o_gyro, 3).copy(), f4(self.o_acc, 3).copy(), q.copy(),
                dq.copy(), tau.copy(), bytes(a[self.o_wr:self.o_wr + 40]))


class LowCmdEncoder:
    """Keeps one LowCmd_ sample as raw bytes (header + body, head FE EF, level_flag FF) and patches the fields
    the loop changes; ``bytes()`` is ready for the DataWriter."""

    def __init__(self, n_motors: int = 12):
        f = CMD_FIELDS
        self.n = n_motors
        size = CMD_SIZE + 4
        size = (size + 3) & ~3
        self.buf = np.zeros(size, np.uint8)
        self.buf[:4] = np.frombuffer(HEADER, np.uint8)
        self.buf[f["head"][0] + 4:f["head"][0] + 6] = (0xFE, 0xEF)
        self.buf[f["level_flag"][0] + 4] = 0xFF
        self._mode = np.asarray([f[f"motor_cmd[{i}].mode"][0] + 4 for i in range(n_motors)])
        self._f = {k: _strided(f, "motor_cmd[{}]." + k, n_motors) for k in ("q", "dq", "tau", "kp", "kd")}
        self.o_wr = f["wireless_remote"][0] + 4
        self.o_reserve = f["reserve"][0] + 4
        self.o_crc = f["crc"][0] + 4

    def _put_f4(self, key, v):
        idx = np.add.outer(self._f[key], np.arange(4)).ravel()
        self.buf[idx] = np.ascontiguousarray(np.broadcast_to(np.asarray(v, "<f4"), (self.n,))).view(np.uint8)

    def set(self, mode, q, dq, tau, kp, kd, wireless_remote: bytes, reserve: int, crc: int):
        self.buf[self._mode] = mode
        for k, v in (("q", q), ("dq", dq), ("tau", tau), ("kp", kp), ("kd", kd)):
            self._put_f4(k, v)
        self.buf[self.o_wr:self.o_wr + 40] = np.frombuffer(wireless_remote.ljust(40, b"\0"), np.uint8)
        self.buf[self.o_reserve:self.o_reserve + 4] = np.array([reserve], "<u4").view(np.uint8)
        self.buf[self.o_crc:self.o_crc + 4] = np.array([crc], "<u4").view(np.uint8)

    def bytes(self) -> bytes:
        return self.buf.tobytes()
