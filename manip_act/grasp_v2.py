"""Modular grasp v2: the competition grasp skill with the YAM-bench lessons (final_env/yam_bench/LESSONS.md).

look (high pose, D435i sees the whole item zone in depth) -> KeypointLocator (3D target, local ground, pose class,
grasp candidates) -> plan: each candidate x both wrist flips is checked for
  * exact IK at the pregrasp and along a STRAIGHT vertical descent / lift (bench: a joint-space lift dragged the cup
    out of the fingers; the straight-up lift fixed it)
  * finger + palm clearance from every non-target point along the descent (bench: the tape roll next to the cup)
  * the whole transit look -> pregrasp against every above-ground point, target included (bench: the arm knocked the
    standing bag over on the way); if blocked, go via a point straight above the pregrasp
  -> REPOSITION (with the base move) when nothing is reachable and the item is outside the zone
-> execute (straight down, close, straight up; lying bags higher: they pivot on their far end, like the lying cup)
-> verify with the CAMERA (bench: the gripper opening cannot tell a thin wall / handle from empty, and the lowest
   point is what must rise): target still on the ground near where it was = missed; target colour between the fingers
   = held. The gripper opening is used only for thick items (empty grip right after closing).
-> retry from the look pose (max 3), GIVE_UP / NOT_FOUND as in the interface plan.

    ctl = GraspV2(model, KeypointLocator(model, ...), target="red_paper_bag"); ctl.start(robot)
    while not ctl.done: q, g, phase = ctl.act(); robot.send_arm(q, g); robot.step()
    ctl.result -> {"status": SUCCESS | REPOSITION | NOT_FOUND | GIVE_UP, "reposition": (dx, dy, 0), ...}
"""
from __future__ import annotations

import math
import time
from typing import Optional

import mujoco
import numpy as np
from scipy import ndimage

from .expert import EMPTY_GRIP, G2_OPEN, min_jerk
from .ik import ArmIK
from .perception_v2 import TIP_BELOW_TCP, KeypointLocator, colour_mask, TEMPLATES

LOOK_Q_D435 = np.array([0.0, -1.235, 1.071, -1.571, 1.407, -1.571])  # TCP 0.55 m above the ground over x 0.40 m
ZONE = ((0.33, 0.50), (-0.10, 0.10))  # item xy where the arm reaches the ground (interface plan)
NOMINAL_XY = (0.43, 0.0)
HOVER = 0.10  # m: pregrasp TCP above the grasp TCP
HOVERS = (HOVER, 0.06)  # a lower pregrasp when something tall next to the target is in the way at 10 cm
LIFT = {"watermelon_rind": 0.12, "red_paper_bag": 0.14}
LIFT_LYING_ABS = 0.42  # m above the ground: a lying bag hangs free only once lifted beyond its length
FINGER_CLEAR = 0.008  # m from any non-target point
TRANSIT_CLEAR = 0.01
LINK_R, GRIP_R = 0.045, 0.04  # m, link / gripper radius for the transit check
IK_POS_TOL = 5e-3
MAX_ATTEMPTS = 3



class GraspV2:
    def __init__(self, model: mujoco.MjModel, locator: KeypointLocator, target: str = "watermelon_rind",
                 max_attempts: int = MAX_ATTEMPTS):
        self.m, self.ik, self.loc, self.target = model, ArmIK(model), locator, target
        self.d = mujoco.MjData(model)
        self.max_attempts = max_attempts
        self.dump_dir = ""  # set per episode by the caller to record the frames decisions were made on
        self.bodies = [model.body(f"arm_link{i}").id for i in range(1, 7)]
        self.qadr = self.ik.qadr

    # ------------------------------------------------------------------------------------------------ geometry
    def _arm_points(self, q):
        """Link skeleton points (radius LINK_R) and gripper points (radius GRIP_R), body frame."""
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        P = [self.d.xpos[b].copy() for b in self.bodies]
        links = np.array([P[i] + s * (P[i + 1] - P[i]) for i in range(1, len(P) - 1) for s in np.linspace(0, 1, 5)])
        R6, p6 = self.d.xmat[self.bodies[-1]].reshape(3, 3), P[-1]
        grip = np.array([p6 + R6 @ np.array([0, y, z]) for z in (0.08, 0.13, 0.19, 0.22, 0.25) for y in (-0.03, 0.0, 0.03)])
        return links, grip

    def _path_clear(self, qa, qb, cloud, n=16, grip_until=1.0):
        if len(cloud) == 0:
            return 1.0
        if len(cloud) > 1200:  # Orin budget: a random 1200-point subset (3-4 mm spacing at the item scale)
            cloud = cloud[np.random.default_rng(0).choice(len(cloud), 1200, replace=False)]
        worst = 1.0
        for s in np.linspace(0, 1, n):
            links, grip = self._arm_points(qa + s * (qb - qa))
            dl = np.min(np.linalg.norm(cloud[:, None] - links[None], axis=2)) - LINK_R
            worst = min(worst, float(dl))
            if s <= grip_until:
                dg = np.min(np.linalg.norm(cloud[:, None] - grip[None], axis=2)) - GRIP_R
                worst = min(worst, float(dg))
        return worst

    def _finger_clear(self, tcp, yaw, obstacles, floor_z=-9.0):
        """Open fingers (+-3 cm pads, 2.6 cm thick, 6 cm wide) and the palm above them, at TCP ``tcp``. Points below
        ``floor_z`` (where the tips stop at the grasp) cannot be hit on the way down: the bag's body under its handle."""
        obstacles = obstacles[obstacles[:, 2] > floor_z] if len(obstacles) else obstacles
        if len(obstacles) == 0:
            return 1.0
        c = np.array([-math.sin(yaw), math.cos(yaw), 0.0])  # closing axis
        a = np.array([math.cos(yaw), math.sin(yaw), 0.0])   # finger width direction
        pts = []
        for sgn in (1, -1):
            for w in (-0.025, 0.0, 0.025):
                for dz in np.linspace(-TIP_BELOW_TCP, 0.03, 5):
                    pts.append(tcp + sgn * (G2_OPEN / 2 + 0.013) * c + w * a + np.array([0, 0, dz]))
        for x in (-0.04, 0.0, 0.04):
            for y in (-0.03, 0.03):
                pts.append(tcp + x * a + y * c + np.array([0, 0, 0.04]))
        pts = np.array(pts)
        near = obstacles[np.linalg.norm(obstacles[:, :2] - tcp[:2], axis=1) < 0.15]
        if len(near) == 0:
            return 1.0
        return float(np.min(np.linalg.norm(near[:, None] - pts[None], axis=2)) - 0.013)

    def _vertical_path(self, q0, xy, z0, z1, yaw, n):
        qs, q = [], q0
        for z in np.linspace(z0, z1, n + 1)[1:]:
            q, ep, er = self.ik.solve(np.array([xy[0], xy[1], z]), yaw, q0=q, flips=(self.ik.flip,))
            if ep > IK_POS_TOL or er > 0.05:
                return None
            qs.append(q)
        return qs

    # ------------------------------------------------------------------------------------------------ planning
    def _plan(self, est, q_now):
        plans, why = [], {"ik": 0, "fingers": 0, "transit": 0, "ok": 0}
        lying_bag = est["pose_class"] == "lying" and self.target == "red_paper_bag"
        obst = est["obstacles"]
        if len(obst) > 1500:
            obst = obst[np.random.default_rng(1).choice(len(obst), 1500, replace=False)]
        for c in est["cands"]:
            xy, z = c["xy"], c["tcp_z"]
            for flip in (0.0, math.pi):
                fail, got = "ik", None
                for hover in HOVERS:
                    q_pre, ep, er = self.ik.solve(np.array([xy[0], xy[1], z + hover]), c["yaw"], q0=q_now, flips=(flip,))
                    if ep > IK_POS_TOL or er > 0.05:
                        continue
                    down = self._vertical_path(q_pre, xy, z + hover, z, c["yaw"], 5)
                    if down is None:
                        continue
                    fc = min(self._finger_clear(np.array([xy[0], xy[1], zz]), c["yaw"], obst, z - TIP_BELOW_TCP - 0.003)
                             for zz in np.linspace(z + hover, z, 6))
                    if fc < FINGER_CLEAR:
                        fail = "fingers"; continue
                    got = (hover, q_pre, down, fc); break
                if got is None:
                    why[fail] += 1; continue
                hover, q_pre, down, fc = got
                lift_to = (est["ground"] + LIFT_LYING_ABS) if lying_bag else z + LIFT[self.target] + c.get("lift_extra", 0.0)
                up = self._vertical_path(down[-1], xy, z, lift_to, c["yaw"], 7)
                if up is None:  # lift as high as reachable (>= 6 cm)
                    for top in np.arange(lift_to - 0.04, z + 0.059, -0.04):
                        up = self._vertical_path(down[-1], xy, z, top, c["yaw"], 6)
                        if up is not None:
                            break
                    if up is None:
                        why["ik"] += 1; continue
                tc = self._path_clear(q_now, q_pre, est["all_points"])
                via = None
                if tc < TRANSIT_CLEAR:
                    for up_dz in (0.10, 0.16, 0.06):
                        qv, ep, er = self.ik.solve(np.array([xy[0], xy[1], z + hover + up_dz]), c["yaw"], q0=q_pre,
                                                   flips=(self.ik.flip,))
                        if ep > IK_POS_TOL or er > 0.05:
                            continue
                        c1, c2 = self._path_clear(q_now, qv, est["all_points"]), self._path_clear(qv, q_pre, est["all_points"], n=8)
                        if min(c1, c2) >= TRANSIT_CLEAR:
                            via = qv; tc = min(c1, c2); break
                    if via is None:
                        why["transit"] += 1; continue
                why["ok"] += 1
                turn = abs(q_pre[5] - q_now[5])
                plans.append({"cand": c["name"], "xy": xy, "tcp_z": z, "yaw": c["yaw"], "flip": flip, "q_pre": q_pre,
                              "down": down, "up": up, "via": via, "finger_clear": fc, "transit_clear": tc,
                              "lift_m": None, "hover": hover,
                              "cost": 0.3 * turn + (0.5 if via is not None else 0.0) - 2 * min(fc, 0.05)
                              + c.get("pref", 0.0) + (0.1 if hover < HOVER else 0.0)})
        plans.sort(key=lambda p: p["cost"])
        return plans, why

    # ------------------------------------------------------------------------------------------------ run
    def start(self, robot):
        self.rob, self.t0 = robot, robot.now()
        js = robot.joint_state()
        self.q, self.g = np.asarray(js.pos[12:18], float), max(0.0, float(js.pos[18] + js.pos[19]))
        self.segs, self.events, self.estimates, self.plans_log, self.verify_log = [], [], [], [], []
        self.attempt, self.unseen, self.done, self.success = 0, 0, False, False
        self.result = {"status": None}
        self.est = None; self.plan = None
        self.shifts = 0
        self.look_tcp_z = self.ik.fk(LOOK_Q_D435)[0][2]
        t = self._push(0.0, "look", 1.5, LOOK_Q_D435, G2_OPEN)
        self._push(t, "watch", 0.5, LOOK_Q_D435, G2_OPEN)

    def _push(self, t0, name, dur, qb, gb):
        self.segs.append((t0, t0 + dur, name, self.q, np.asarray(qb, float), self.g, gb))
        self.q, self.g = np.asarray(qb, float), gb
        return t0 + dur

    def _ev(self, t, msg):
        self.events.append((round(t, 2), msg))

    def _finish(self, t, status, **kw):
        self.done = True
        self.result = {"status": status, "attempts": self.attempt + (1 if status == "SUCCESS" else 0), **kw}
        self._ev(t, f"result {status}")

    def _newest(self, after):
        img = self.rob.image("wrist_camera")
        return img if img is not None and img.stamp >= self.t0 + after else None

    def _dump(self, tag, img, js):
        """Recorder: the RGB-D frame + joint state each decision was made on (offline replay of the perception)."""
        if not self.dump_dir or img is None:
            return
        import os
        os.makedirs(self.dump_dir, exist_ok=True)
        np.savez_compressed(os.path.join(self.dump_dir, f"{tag}_{len(os.listdir(self.dump_dir)):02d}.npz"), rgb=img.rgb,
                            depth=getattr(img, "depth", None), names=np.array(js.names), pos=np.asarray(js.pos), stamp=img.stamp)

    def _perceive_and_plan(self, t):
        img = self._newest(t - 0.3)
        js = self.rob.joint_state()
        self._dump("look", img, js)
        est = None if img is None else self.loc.locate(img, js.names, js.pos, self.target)
        if est is None and img is not None and self.loc.last_hint is not None and self.shifts < 2:
            # active perception (bench: half the lying bag was outside the view): the target colour touches the image
            # border -> look again from a pose centred over that blob
            hx, hy = self.loc.last_hint
            q_look, ep, er = self.ik.solve(np.array([hx - 0.03, hy, self.look_tcp_z]), 0.0, q0=LOOK_Q_D435, flips=(0.0,))
            if ep < IK_POS_TOL and er < 0.05:
                self.shifts += 1
                self._ev(t, f"target cut by the image border: look again over ({hx:.2f}, {hy:.2f})")
                t2 = self._push(t, "shift_look", 1.0, q_look, G2_OPEN)
                self._push(t2, "rewatch", 0.5, q_look, G2_OPEN)
                self.estimates.append((round(t, 2), None))
                return
        self.estimates.append((round(t, 2), None if est is None else {k: est[k] for k in ("pose", "pose_class", "extent", "ground", "ground_src", "n_blobs")}))
        if est is None:
            self.unseen += 1
            self._ev(t, "target not found")
            if self.unseen >= 3:
                return self._finish(t, "NOT_FOUND")
            self._push(t, "rewatch", 0.4, self.q, self.g)
            return
        # the robot's own arm / gripper seen in depth is not an obstacle (bench: own points in the cloud)
        links, grip = self._arm_points(self.q)
        own = np.r_[links, grip]
        for k in ("obstacles", "all_points"):
            if len(est[k]):
                dmin = np.min(np.linalg.norm(est[k][:, None] - own[None], axis=2), axis=1)
                est[k] = est[k][dmin > 0.07]
        self.est = est
        tp = time.perf_counter()
        plans, why = self._plan(est, self.q)
        why["plan_ms"] = round(1000 * (time.perf_counter() - tp), 1)
        self.plans_log.append({"t": round(t, 2), "n_plans": len(plans), "why": why, "pose_class": est["pose_class"],
                               "best": None if not plans else {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                                                               for k, v in plans[0].items() if k in ("cand", "flip", "finger_clear", "transit_clear", "tcp_z")}
                                                         | {"via": plans[0]["via"] is not None}})
        if not est["cands"]:  # seen, but nothing to grasp from here (a lying bag whose handle lies flat)
            return self._finish(t, "GIVE_UP", why={"no_grasp_point": est["pose_class"]})
        if not plans:
            x, y = est["cands"][0]["xy"]  # bring the GRASP point to the zone
            out = not (ZONE[0][0] <= x <= ZONE[0][1] and ZONE[1][0] <= y <= ZONE[1][1])
            # also when the arm cannot get down to it (IK) although it lies in the nominal zone (its far corners are
            # at the edge of the reach), unless it is already at the nominal spot
            far = math.hypot(x - NOMINAL_XY[0], y - NOMINAL_XY[1]) > 0.03
            if out or (why["ik"] > 0 and far):
                dx = float(np.clip(x - NOMINAL_XY[0], -0.3, 0.3)); dy = float(np.clip(y - NOMINAL_XY[1], -0.3, 0.3))
                return self._finish(t, "REPOSITION", reposition=(round(dx, 3), round(dy, 3), 0.0), why=why)
            return self._finish(t, "GIVE_UP", why=why)
        p = self.plan = plans[0]
        self._ev(t, f"attempt {self.attempt + 1}: {p['cand']}" + (" via above" if p["via"] is not None else ""))
        if p["via"] is not None:
            t = self._push(t, "reach_via", 1.0, p["via"], G2_OPEN)
            t = self._push(t, "reach", 0.7, p["q_pre"], G2_OPEN)
        else:
            t = self._push(t, "reach", 1.2, p["q_pre"], G2_OPEN)
        t = self._push(t, "settle", 0.2, p["q_pre"], G2_OPEN)
        for q in p["down"]:
            t = self._push(t, "descend", 0.15, q, G2_OPEN)
        t = self._push(t, "close", 0.6, p["down"][-1], 0.0)
        for k, q in enumerate(p["up"]):
            t = self._push(t, "lift", 0.28 if k < 2 else 0.18, q, 0.0)
        self._push(t, "verify", 0.45, p["up"][-1], 0.0)

    def _verify(self, t):
        """Camera check after the lift (needs a frame taken after the lift ended)."""
        img = self._newest(t - 0.25)
        est, p = self.est, self.plan
        info = {"t": round(t, 2)}
        if img is None or getattr(img, "depth", None) is None:
            info["note"] = "no frame"; self.verify_log.append(info)
            return None
        js = self.rob.joint_state()
        self._dump("verify", img, js)
        self.loc.set_state(js.names, js.pos)
        mask = colour_mask(img.rgb, TEMPLATES[self.target]["colour"])
        mask = ndimage.binary_opening(mask, iterations=1)
        # 1) still on the ground where it was? (valid-depth target-coloured points, low, near the old position)
        P, vv, uu = self.loc.scene_points(img.depth, stride=2)
        m = mask[vv, uu]
        a, b, c = est["ground_plane"]
        T = P[m]
        h = T[:, 2] - (a * T[:, 0] + b * T[:, 1] + c)
        # only where the TARGET itself lay (2.5 cm around its own points), not anything of its colour nearby: a red
        # scrap 10 cm away read as "the rind is still on the ground" (bench lesson: verify the target only)
        from scipy.spatial import cKDTree
        foot = est["target_points"][:, :2]
        near = cKDTree(foot).query(T[:, :2], distance_upper_bound=0.025)[0] < 0.025 if len(foot) and len(T) else np.zeros(len(T), bool)
        low = near & (h < est["rest_low"] + 0.025)
        info["on_ground_pts"] = int(low.sum())
        # 2) between the fingers? target colour in the image region around the fingertips (too close for depth)
        tcp = self._tcp_body()
        uvz = self.loc.project(np.array([tcp, tcp - np.array([0, 0, TIP_BELOW_TCP])]))
        u0, v0 = uvz[:, 0].mean(), uvz[:, 1].mean()
        H, W = mask.shape
        r0, r1 = int(np.clip(v0 - 90, 0, H)), int(np.clip(v0 + 140, 0, H))
        c0, c1 = int(np.clip(u0 - 110, 0, W)), int(np.clip(u0 + 110, 0, W))
        roi = mask[r0:r1, c0:c1]
        info["in_hand_px"] = int(roi.sum())
        info["grip_opening_mm"] = round(1000 * float(js.pos[18] + js.pos[19]), 1)
        held = info["on_ground_pts"] < 60 and info["in_hand_px"] >= 250
        thin = any(c.get("thin") for c in est["cands"])
        if not thin and float(js.pos[18] + js.pos[19]) < EMPTY_GRIP:
            held = False  # a thick item (the rind): fully closed fingers hold nothing / only a tip that will slip
            info["note"] = "thick item, fingers closed"
        info["held"] = bool(held)
        self.verify_log.append(info)
        return held

    def _tcp_body(self):
        js = self.rob.joint_state()
        q = np.asarray(js.pos[12:18], float)
        p, _ = self.ik.fk(q)
        return p

    def _retry(self, t, why):
        self._ev(t, why)
        if self.attempt + 1 >= self.max_attempts:
            return self._finish(t, "GIVE_UP")
        self.attempt += 1
        t = self._push(t, "release", 0.4, self.q, G2_OPEN)
        if self.plan is not None:
            t = self._push(t, "rise", 0.6, self.plan["q_pre"], G2_OPEN)
        t = self._push(t, "relook", 1.2, LOOK_Q_D435, G2_OPEN)
        self._push(t, "rewatch", 0.5, LOOK_Q_D435, G2_OPEN)

    def _on_segment_end(self, seg, t, gripper_now):
        name = seg[2]
        if name in ("watch", "rewatch"):
            self._perceive_and_plan(t)
        elif name == "close":
            thin = any(c.get("thin") for c in self.est["cands"]) if self.est else False
            if not thin and gripper_now < EMPTY_GRIP:
                self.segs = []
                self.q, self.g = seg[4], seg[6]
                self._retry(t, "empty grip")
        elif name == "verify":
            held = self._verify(t)
            if held is None:  # no usable frame: fall back to the opening for thick items
                held = gripper_now >= EMPTY_GRIP
            if held:
                self.success = True
                self._push(t, "hold", 0.6, self.q, self.g)
            else:
                self._retry(t, "verify: not held")
        elif name == "hold":
            self._finish(t, "SUCCESS")

    @property
    def phase(self):
        return self.segs[0][2] if self.segs else "done"

    def act(self):
        t = self.rob.now() - self.t0
        js = self.rob.joint_state()
        gripper_now = float(js.pos[18] + js.pos[19])
        while self.segs and t >= self.segs[0][1] and not self.done:
            seg = self.segs.pop(0)
            self._on_segment_end(seg, seg[1], gripper_now)
        if self.done or not self.segs:
            if not self.done:
                self._finish(t, "GIVE_UP")
            return self.q, self.g, "done"
        t0, t1, name, qa, qb, ga, gb = self.segs[0]
        s = min_jerk((t - t0) / (t1 - t0))
        return qa + s * (qb - qa), ga + s * (gb - ga), name
