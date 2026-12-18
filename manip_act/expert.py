"""Scripted grasp expert: the "teacher" whose demos ACT imitates.

It cheats on purpose: it reads the true item pose and plans with IK. The recorded observations are only what the
robot itself has (images + joint state), so ACT has to learn to do the same from pixels. This is how the ACT paper
made its simulated demos (scripted policies with privileged object poses).

First it looks: arm to ``LOOK_Q`` (wrist camera over the item area), still for 0.5 s. One attempt (50 Hz,
joint-space min-jerk segments): reach above the item with the gripper open, settle, descend, close, lift. Then it checks and, on a failure, retries (at most ``max_attempts``):
- after closing: the gripper is (almost) fully closed -> it closed on nothing. The robot can see this itself (the
  gripper opening is in ``joint_state``), so a learned policy can learn the same reaction: open, rise, re-aim.
- after lifting: the item is not off the ground (simulator truth) -> it slipped: open, re-aim.
A retry re-reads the item pose (the item may have been pushed). Success: hold, done.

``miss``: an aim error for the first attempt only (recovery demos). The converter drops the steps of that
deliberately bad approach and keeps the recovery from the moment the miss is detected (``cut``), so ACT learns
the recovery, never the miss.
"""
from __future__ import annotations

import os
from typing import Callable, Optional

import numpy as np

from .ik import ArmIK
from .scene import BASE_HEIGHT

G2_OPEN = 0.06  # m
TCP_ABOVE_GROUND = 0.04  # m at the grasp: finger tips ~8 mm above the ground
HOVER = 0.15  # m above the ground before descending and after lifting
EMPTY_GRIP = 0.008  # m: gripper opening below this after closing = closed on nothing
LIFTED = 0.03  # m: item (rest height = 0) at least this high after the lift
# per attempt: (name, duration s, arm target key, gripper target m); reach is shorter on a retry
ATTEMPT = (("reach", 1.6, "pre", G2_OPEN), ("settle", 0.2, "pre", G2_OPEN), ("descend", 0.8, "grasp", G2_OPEN),
           ("close", 0.6, "grasp", 0.0), ("lift", 1.0, "pre", 0.0))
RETRY_REACH_S = 1.0
# "look first": neither camera sees the item from the folded arm (front camera: ground only beyond 1.04 m; wrist
# camera: points elsewhere), so a learned policy would reach blind. The episode starts by moving to LOOK_Q, where
# the wrist camera looks down on the whole item area (x 0.33-0.53 m, |y| <= 0.10 m, checked in MuJoCo): TCP 0.20 m
# above the ground over (0.43, 0), fingers down. 1.5 s move + 0.5 s still = 2.0 s = ACT's first chunk, so the
# second query already sees the item (camera latency <= ~0.2 s).
LOOK_Q = np.array([0.0, -2.192, 0.979, -1.571, 0.358, -1.571])
if os.environ.get("ATEC_WRIST_CAM", "legacy") == "d435i":  # D435i beside the gripper (scene.py): look from higher,
    LOOK_Q = np.array([0.0, -1.235, 1.071, -1.571, 1.407, -1.571])  # TCP 0.55 m above the ground (= grasp_v2 LOOK_Q_D435)
LOOK = (("look", 1.5, LOOK_Q, G2_OPEN), ("watch", 0.5, LOOK_Q, G2_OPEN))
LOOK_REACH_S = 1.2  # look pose -> above the item
RELEASE = (("release", 0.4, "here", G2_OPEN), ("rise", 0.6, "pre", G2_OPEN))  # after a miss: open, back up
HOLD_S = 0.8
EPISODE_S = sum(p[1] for p in LOOK) + LOOK_REACH_S + sum(p[1] for p in ATTEMPT[1:]) + HOLD_S  # one clean attempt
MAX_EPISODE_S = 15.0
PHASE_IDS = {n: i for i, n in enumerate(("reach", "settle", "descend", "close", "lift", "hold", "release", "rise", "done",
                                                 "look", "watch", "relook", "rewatch"))}


def min_jerk(s: float) -> float:
    s = min(max(s, 0.0), 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


class ScriptedGrasp:
    """``look``: start with the look pose and plan only once it is still (lazy: the plan uses the item pose seen
    then). ``relook``: after a miss go back to the look pose and look again before re-planning (needed when the pose
    comes from the camera: from the grasp height the gripper hides the item); else re-plan right away (truth)."""

    def __init__(self, ik: ArmIK, max_attempts: int = 3, look: bool = True, relook: bool = False,
                 consistent_wrist: bool = False):
        self.ik = ik
        self.max_attempts = max_attempts
        self.look = look  # False: reach straight from the folded arm (the first Isaac demos, before "look first")
        self.relook = relook
        # demos for a learned policy: the arm posture must be a function of the item pose (ArmIK.solve_near from the
        # fixed look pose), not of the IK's descent path, or near-identical scenes get postures 180 deg apart
        self.consistent_wrist = consistent_wrist

    def start(self, truth: Callable[[], Optional[dict]], q_now, gripper_now: float, miss: Optional[tuple] = None,
              held: Optional[Callable[[float], bool]] = None) -> None:
        """``truth()`` -> {"pose": (x, y, z, yaw), "ground": z, "lift": m} in the body frame (simulator truth, or a
        camera estimate; None = item not seen). ``held(gripper_opening)``: is the item in the gripper after the lift
        (default: truth lift >= LIFTED). ``miss``: (dx, dy, dyaw) aim error of the first attempt (recovery demos)."""
        self.truth, self.miss, self.held = truth, miss, held
        self.attempt, self.done, self.success = 0, False, False
        self.cut_t: Optional[float] = None  # when the deliberate miss was detected
        self.segs, self.events = [], []
        self.unseen = 0
        self.reachable = True
        self.q, self.g = np.asarray(q_now, float), max(0.0, float(gripper_now))  # measured: noise can be < 0
        if self.look:
            t = 0.0
            for name, dur, q, g in LOOK:
                t = self._push(t, name, dur, q, g)  # planned when "watch" ends
        else:
            self._plan_attempt(0.0, ATTEMPT[0][1])

    def _aim(self, q0):
        tr = self.truth()
        if tr is None:
            return None
        x, y, _, yaw = tr["pose"]
        ground = tr["ground"]
        if self.attempt == 0 and self.miss is not None:
            x, y, yaw = x + self.miss[0], y + self.miss[1], yaw + self.miss[2]
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2  # the rind is symmetric: grasp within +-90 deg
        if self.consistent_wrist:
            q_pre, ep1, er1 = self.ik.solve_near(np.array([x, y, ground + HOVER]), yaw, LOOK_Q)
        else:
            q_pre, ep1, er1 = self.ik.solve(np.array([x, y, ground + HOVER]), yaw, q0=q0)
        q_grasp, ep2, er2 = self.ik.solve(np.array([x, y, ground + TCP_ABOVE_GROUND]), yaw, q0=q_pre,
                                          flips=(self.ik.flip,))  # same wrist as above: a straight descent
        self.reachable = max(ep1, ep2) < 5e-3 and max(er1, er2) < 0.05
        return {"pre": q_pre, "grasp": q_grasp}

    def _push(self, t0, name, dur, qb, gb):
        self.segs.append((t0, t0 + dur, name, self.q, qb, self.g, gb))
        self.q, self.g = qb, gb
        return t0 + dur

    def _plan_attempt(self, t, reach_s):
        targets = self._aim(self.q if (self.attempt or self.look) else None)  # IK starts from where the arm is
        if targets is None:  # not seen: look again (0.4 s), give up after 3 tries
            self.unseen += 1
            self.events.append((t, "item not seen"))
            if self.unseen >= 3:
                self.done = True
            else:
                self._push(t, "rewatch", 0.4, self.q, self.g)
            return
        self.targets = targets
        for name, dur, key, g in ATTEMPT:
            t = self._push(t, name, reach_s if name == "reach" else dur, self.targets[key], g)
        self.events.append((self.segs[-len(ATTEMPT)][0], f"attempt {self.attempt + 1}" + ("" if self.reachable else " (IK off)")))

    def _retry(self, t, why):
        self.events.append((t, why))
        if self.attempt == 0 and self.miss is not None:
            self.cut_t = t
        if self.attempt + 1 >= self.max_attempts:
            self.done = True
            return
        self.attempt += 1
        if self.relook:  # open, back to the look pose, look again; planned when "rewatch" ends
            t = self._push(t, "release", RELEASE[0][1], self.q, G2_OPEN)
            t = self._push(t, "relook", 1.0, LOOK_Q, G2_OPEN)
            self._push(t, "rewatch", 0.4, LOOK_Q, G2_OPEN)
            return
        for name, dur, key, g in RELEASE:
            t = self._push(t, name, dur, self.q if key == "here" else self.targets["pre"], g)
        self._plan_attempt(t, RETRY_REACH_S)

    def _on_segment_end(self, seg, t, gripper_now):
        name = seg[2]
        if name in ("watch", "rewatch"):
            self._plan_attempt(t, LOOK_REACH_S)
        elif name == "close" and gripper_now < EMPTY_GRIP:
            self.segs = [s for s in self.segs if s[0] < seg[1]]  # drop the planned lift
            self.q, self.g = seg[4], seg[6]
            self._retry(t, "empty grip")
        elif name == "lift":
            ok = self.held(gripper_now) if self.held is not None else self.truth()["lift"] >= LIFTED
            if ok:
                self.success = True
                self._push(t, "hold", HOLD_S, self.q, self.g)
            else:
                self._retry(t, "slipped")
        elif name == "hold":
            self.done = True

    def act(self, t: float, gripper_now: float):
        """(arm joint targets [6], gripper opening m, phase name) at time ``t`` since start; ``gripper_now`` is the
        measured opening (joint_state). Sets ``done`` once finished (held, or out of attempts)."""
        while self.segs and t >= self.segs[0][1] and not self.done:
            seg = self.segs.pop(0)
            self._on_segment_end(seg, seg[1], gripper_now)
        if self.done or not self.segs:
            self.done = True
            return self.q, self.g, "done"
        t0, t1, name, qa, qb, ga, gb = self.segs[0]
        s = min_jerk((t - t0) / (t1 - t0))
        return qa + s * (qb - qa), ga + s * (gb - ga), name
