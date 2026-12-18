"""Robot abstraction: one upper stack for the A2W Pro (test) and the A2 Pro (final). See docs/robot_interface.md."""
from .interface import Image, Imu, JointState, Odometry, PointCloud, RobotInterface
from .profiles import A2_PRO, A2W_PRO, PROFILES, ArmProfile, RobotProfile, get_profile

__all__ = ["Image", "Imu", "JointState", "Odometry", "PointCloud", "RobotInterface", "A2_PRO", "A2W_PRO",
           "PROFILES", "ArmProfile", "RobotProfile", "get_profile"]
