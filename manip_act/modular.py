"""Modular grasp skill (no learning, no simulator truth): look -> segment -> project to the ground -> IK grasp ->
check the gripper -> retry from the look pose.

It is the scripted expert with its privileged item pose replaced by ``RindLocator`` (wrist camera + joint FK +
foot-plane ground) and its "lifted?" check replaced by the gripper opening. Everything it uses is on the robot:
``image("wrist_camera")``, ``joint_state()``, ``send_arm()``.

    ctl = ModularGrasp(ArmIK(model), RindLocator(model)); ctl.start(robot)
    while not ctl.done: q, g, phase = ctl.act(); robot.send_arm(q, g); robot.step()
"""
from __future__ import annotations

import math

from .expert import EMPTY_GRIP, ScriptedGrasp
from .perception import RindLocator


class ModularGrasp:
    def __init__(self, ik, locator: RindLocator, max_attempts: int = 3):
        self.expert = ScriptedGrasp(ik, max_attempts=max_attempts, look=True, relook=True)
        self.loc = locator

    def start(self, robot) -> None:
        self.rob, self.t0, self.estimates = robot, robot.now(), []
        js = robot.joint_state()
        self.expert.start(self._perceive, js.pos[12:18], js.pos[18] + js.pos[19],
                          held=lambda grip: grip >= EMPTY_GRIP)

    def _perceive(self):
        img, js = self.rob.image("wrist_camera"), self.rob.joint_state()
        est = None if img is None else self.loc.locate(img.rgb, js.names, js.pos)
        self.estimates.append((round(self.rob.now() - self.t0, 2), est))
        return None if est is None else {"pose": est["pose"], "ground": est["ground"], "lift": 0.0}

    @property
    def done(self) -> bool:
        return self.expert.done

    def act(self):
        js = self.rob.joint_state()
        return self.expert.act(self.rob.now() - self.t0, js.pos[18] + js.pos[19])

    @staticmethod
    def error(est: dict, truth) -> tuple:
        """(xy error m, yaw error deg) of an estimate against the simulator truth (evaluation only)."""
        ex, ey, _, eyaw = est["pose"]
        tx, ty, _, tyaw = truth
        dyaw = (eyaw - tyaw + math.pi / 2) % math.pi - math.pi / 2
        return math.hypot(ex - tx, ey - ty), math.degrees(dyaw)
