"""a2_twin/hil/unitree_cdr.py against cyclonedds' own (de)serializer and Unitree's CRC (needs unitree_sdk2py)."""
import numpy as np
import pytest

pytest.importorskip("unitree_sdk2py")
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowCmd_, unitree_go_msg_dds__LowState_  # noqa: E402
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_  # noqa: E402
from unitree_sdk2py.utils.crc import CRC  # noqa: E402

from a2_twin.hil.transport import FastLowCmdCrc  # noqa: E402
from a2_twin.hil.unitree_cdr import CMD_SIZE, STATE_SIZE, LowCmdEncoder, LowStateDecoder  # noqa: E402


def test_sizes():
    assert CMD_SIZE + 4 == len(unitree_go_msg_dds__LowCmd_().serialize())
    assert STATE_SIZE + 4 == len(unitree_go_msg_dds__LowState_().serialize())


def test_state_decode():
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = unitree_go_msg_dds__LowState_()
        s.tick = int(rng.integers(0, 2 ** 32))
        s.imu_state.quaternion = rng.normal(size=4).astype(np.float32).tolist()
        s.imu_state.gyroscope = rng.normal(size=3).astype(np.float32).tolist()
        s.imu_state.accelerometer = rng.normal(size=3).astype(np.float32).tolist()
        s.imu_state.temperature = 33
        s.bms_state.current = -5
        s.foot_force = [1, -2, 3, -4]
        for m in s.motor_state:
            m.mode, m.q, m.dq, m.tau_est, m.temperature, m.lost = 1, *rng.normal(size=3).astype(np.float32).tolist(), 40, 7
        s.wireless_remote = rng.integers(0, 256, 40).tolist()
        tick, quat, gyro, acc, q, dq, tau, wr = LowStateDecoder()(s.serialize())
        assert tick == s.tick
        assert np.array_equal(quat, np.float32(s.imu_state.quaternion))
        assert np.array_equal(gyro, np.float32(s.imu_state.gyroscope))
        assert np.array_equal(acc, np.float32(s.imu_state.accelerometer))
        assert np.array_equal(q, np.float32([m.q for m in s.motor_state[:12]]))
        assert np.array_equal(dq, np.float32([m.dq for m in s.motor_state[:12]]))
        assert np.array_equal(tau, np.float32([m.tau_est for m in s.motor_state[:12]]))
        assert wr == bytes(s.wireless_remote)
        assert LowState_.deserialize(s.serialize()).tick == s.tick


def test_cmd_encode_and_crc():
    rng = np.random.default_rng(1)
    enc, fast = LowCmdEncoder(), FastLowCmdCrc()
    for _ in range(20):
        q, kp, kd = (rng.normal(size=12).astype(np.float32), rng.uniform(0, 150, 12).astype(np.float32),
                     rng.uniform(0, 6, 12).astype(np.float32))
        wr, res = bytes(rng.integers(0, 256, 40).astype(np.uint8)), int(rng.integers(0, 2 ** 32))
        c = unitree_go_msg_dds__LowCmd_()
        c.head[0], c.head[1], c.level_flag = 0xFE, 0xEF, 0xFF
        for i in range(12):
            m = c.motor_cmd[i]
            m.mode, m.q, m.kp, m.kd = 1, float(q[i]), float(kp[i]), float(kd[i])
        c.wireless_remote, c.reserve = list(wr), res
        c.crc = CRC().Crc(c)
        crc = fast(1, q, 0.0, 0.0, kp, kd, np.frombuffer(wr, np.uint8), res)
        assert crc == c.crc
        enc.set(1, q, 0.0, 0.0, kp, kd, wr, res, crc)
        assert enc.bytes() == c.serialize()
