"""Damped least-squares IK for the AIRBOT on the scene model (scripted demos only: uses simulator state)."""
from __future__ import annotations

import mujoco
import numpy as np

from .scene import ARM

SEEDS = ((0.0, -1.0, 1.5, 0.0, 0.5, 0.0), (0.0, -0.5, 2.0, 0.0, -0.5, 0.0), (0.0, -1.5, 1.0, 0.0, 1.0, 0.0))


class ArmIK:
    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.d = mujoco.MjData(model)
        self.qadr = np.array([model.joint(j).qposadr[0] for j in ARM])
        self.vadr = np.array([model.joint(j).dofadr[0] for j in ARM])
        self.lo = np.array([model.joint(j).range[0] for j in ARM])
        self.hi = np.array([model.joint(j).range[1] for j in ARM])
        self.site = model.site("tcp").id
        self.link6 = model.body("arm_link6").id

    def fk(self, q):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.xmat[self.link6].reshape(3, 3).copy()

    def solve(self, pos, yaw: float, q0=None, iters: int = 300, flips=(0.0, np.pi)):
        """TCP at ``pos`` (body frame), fingers pointing straight down, closing across the direction ``yaw``
        (the item's long axis). The gripper is symmetric, so both closing directions (yaw and yaw + 180 deg) are
        tried: near some yaws one of them needs joint 6 beyond its +-3.01 rad limit. Picks the smaller error, then
        the smaller joint-6 turn from ``q0``. ``flips=(f,)`` forces one (keep the pre-grasp's choice for the grasp,
        or the descent swings the wrist half a turn). Returns (q, position error m, orientation error); the chosen
        flip is in ``self.flip``."""
        best = None
        for flip in flips:
            q, ep, er = self._solve(pos, yaw + flip, q0, iters)
            turn = abs(q[5] - (q0[5] if q0 is not None else 0.0))
            score = ep + 0.1 * er + 1e-3 * turn
            if best is None or score < best[0]:
                best = (score, q, ep, er, flip)
        self.flip = best[4]
        return best[1:4]

    def solve_near(self, pos, yaw: float, q_ref, iters: int = 300, flips=(0.0, np.pi)):
        """Like ``solve``, but deterministic in the target: every seed x closing direction is solved and, among the
        accurate solutions, the one nearest ``q_ref`` in joint space is kept. ``solve`` stops at the first seed that
        converges, so near some yaws it lands on joint 4 = +90 or -90 deg depending on the descent path: two
        postures 180 deg apart for nearly the same item pose, which a learned policy averages (ACT v2 lost its
        negative-yaw grasps to this). Returns (q, position error, orientation error); flip in ``self.flip``."""
        q_ref = np.asarray(q_ref, float)
        sols = []
        for flip in flips:
            for seed in [q_ref] + list(SEEDS):
                q, ep, er = self._solve(pos, yaw + flip, seed, iters, seeds=False)
                sols.append((ep < 3e-3 and er < 2e-2, float(np.abs(q - q_ref).sum()), ep + 0.1 * er, q, ep, er, flip))
        ok = [s for s in sols if s[0]] or sols
        best = min(ok, key=lambda s: (s[1], s[2]) if s[0] else (s[2], s[1]))
        self.flip = best[6]
        return best[3], best[4], best[5]

    def _solve(self, pos, yaw: float, q0=None, iters: int = 300, seeds: bool = True):
        z_des = np.array([0.0, 0.0, -1.0])
        x_des = np.array([-np.sin(yaw), np.cos(yaw), 0.0])  # closing axis, perpendicular to the long axis
        jp, jr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        best = None
        for seed in ([q0] if q0 is not None else []) + (list(SEEDS) if seeds or q0 is None else []):
            q = np.array(seed, float)
            for _ in range(iters):
                p, R = self.fk(q)
                e = np.r_[pos - p, 0.5 * (np.cross(R[:, 2], z_des) + np.cross(R[:, 0], x_des))]
                mujoco.mj_comPos(self.m, self.d)
                mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
                J = np.vstack([jp[:, self.vadr], jr[:, self.vadr]])
                q = np.clip(q + 0.5 * J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), self.lo, self.hi)
            p, R = self.fk(q)
            ep = float(np.linalg.norm(pos - p))
            er = float(np.linalg.norm(0.5 * (np.cross(R[:, 2], z_des) + np.cross(R[:, 0], x_des))))
            if best is None or ep + 0.1 * er < best[1] + 0.1 * best[2]:
                best = (q, ep, er)
            if ep < 1e-3 and er < 1e-2:
                break
        return best
