"""Item keypoints from the wrist D435i (colour + depth), ReKep-style, with the lessons from the YAM bench
(final_env/yam_bench/LESSONS.md) built in. Only robot-side inputs: one RGB-D frame + the joint state it was taken with.

1. camera pose from arm FK (as perception.py), with the believed-mount error of ``RindLocator`` (calib_mm / calib_deg)
2. every colour blob of the target's colour class -> 3D points (depth) in the body frame
3. LOCAL ground: a plane through the valid depth points near the item that are not item-coloured (the feet plane is
   the fallback). Bench: the table was 1.5 cm off "level" in the base frame; the venue's ground is rougher.
4. TARGET = the blob whose 3D size matches the class (rind 20 x 6 x 3.5 cm, bag 13 x 9.5 x 27 + handle), not the
   biggest blob of that colour (bench: distractors of the same colour were picked / counted).
5. resting-pose prior: a bag stands (> 18 cm tall) or lies (< 16 cm), nothing in between; pose from the class template
6. keypoints -> grasp candidates (TCP point, closing direction): rind centre across the long axis; bag handle
   (standing: on top; lying: the narrow end sticking out of the body)
7. obstacles: every other above-ground point (distractors, the bag body under its handle) for the finger clearance and
   the transit check

    loc = KeypointLocator(model, calib_mm=..., calib_deg=..., seed=...)
    est = loc.locate(rgbd, names, pos, "red_paper_bag")   # None = target not found
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy import ndimage

from . import d435
from .perception import RindLocator

MIN_BLOB_PX = 80
MIN_POINTS = 60
GROUND_BAND = 0.06  # m: depth points within this of the feet plane seed the local ground fit
OBST_MIN_H = 0.012  # m above the local ground: an obstacle point
TIP_BELOW_TCP = 0.032  # m: G2 finger tips below the TCP (finger meshes in the scene model)
RIND_ALONG_OFF = 0.04  # m: extra rind grasp points this far from its centre along the long axis
RIND_OFF_LIFT = 0.05  # m: extra lift for those (the rind tilts in the pads)
TEMPLATES = {  # (length, width, height) bounds of the 3D extent per pose; ``colour``: mask kind
    "watermelon_rind": {"colour": "rind", "poses": {"flat": ((0.11, 0.27), (0.025, 0.11), (0.012, 0.075))}},
    "red_paper_bag": {"colour": "red", "poses": {"standing": ((0.05, 0.20), (0.03, 0.16), (0.18, 0.42)),
                                                  "lying": ((0.18, 0.40), (0.06, 0.18), (0.04, 0.17))}},
}
NOMINAL = {"watermelon_rind": {"flat": (0.20, 0.06, 0.035)},
           "red_paper_bag": {"standing": (0.13, 0.095, 0.27), "lying": (0.27, 0.13, 0.095)}}  # red body only: the
LYING_HANDLE_MIN_H = 0.012  # m: below this a rope on the ground is lost in the D435i noise (3 sigma ~1 cm at 0.7 m)
HANDLE_H = 0.033  # rope handle above the body top (mesh); it is white / grey, so found in depth, not by colour


def drop_isolated(P: np.ndarray, r: float = 0.015, k: int = 4) -> np.ndarray:
    """Radius outlier removal: keep points with >= k neighbours within r (real D435i pipelines do the same)."""
    if len(P) < k + 1:
        return P
    from scipy.spatial import cKDTree
    n = cKDTree(P).query_ball_point(P, r, return_length=True)
    return P[n > k]


def colour_mask(rgb: np.ndarray, kind: str) -> np.ndarray:
    x = rgb.astype(np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    red = (r > 80) & (r > 1.6 * g) & (r > 1.6 * b)
    if kind == "red":
        return red
    green = (g > 60) & (g > 1.2 * r) & (g > 1.2 * b)
    return red | green


class KeypointLocator(RindLocator):
    """Same camera model / calibration error as ``RindLocator``; needs ``ATEC_WRIST_CAM=d435i`` (RGB-D)."""

    last_hint = None  # (x, y) of a target-coloured blob cut by the image border on the last failed locate()

    def cam_to_body(self, pts_cv: np.ndarray) -> np.ndarray:
        """OpenCV camera points (x right, y down, z forward) -> body frame, with the believed (erroneous) mount."""
        R0 = self.d.cam_xmat[self.cam].reshape(3, 3)  # MuJoCo camera: x right, y up, looks along -z
        p = self.d.cam_xpos[self.cam].copy() + R0 @ self.dp
        R = R0 @ self.dR
        mj = np.c_[pts_cv[:, 0], -pts_cv[:, 1], -pts_cv[:, 2]]
        return p + mj @ R.T

    def project(self, pts_body: np.ndarray) -> np.ndarray:
        """Body points -> (u, v, z) pixels in the believed camera (for the verification ROI)."""
        R0 = self.d.cam_xmat[self.cam].reshape(3, 3)
        p = self.d.cam_xpos[self.cam].copy() + R0 @ self.dp
        R = R0 @ self.dR
        mj = (np.atleast_2d(pts_body) - p) @ R
        z = -mj[:, 2]
        return np.c_[d435.CX + d435.FX * mj[:, 0] / z, d435.CY - d435.FY * mj[:, 1] / z, z]

    def set_state(self, names, pos):
        self._set_joints(names, pos)

    # ------------------------------------------------------------------------------------------------------------
    def scene_points(self, depth: np.ndarray, stride: int = 3):
        pc, (v, u) = d435.backproject(depth, stride=stride)
        return self.cam_to_body(pc), v, u

    def local_ground(self, P: np.ndarray, exclude: np.ndarray, centre_xy) -> tuple:
        """Plane z = a x + b y + c through the ground points around ``centre_xy`` (robust, 2 trimming passes)."""
        a, b, c = self.ground_plane()
        near = np.linalg.norm(P[:, :2] - np.asarray(centre_xy)[None], axis=1) < 0.35
        g = P[near & ~exclude]
        g = g[np.abs(g[:, 2] - (a * g[:, 0] + b * g[:, 1] + c)) < GROUND_BAND]
        if len(g) < 200:
            return (a, b, c), "feet"
        for tol in (0.02, 0.008):
            A = np.c_[g[:, 0], g[:, 1], np.ones(len(g))]
            a, b, c = np.linalg.lstsq(A, g[:, 2], rcond=None)[0]
            g = g[np.abs(g[:, 2] - (a * g[:, 0] + b * g[:, 1] + c)) < tol]
            if len(g) < 100:
                break
        fa, fb, fc = self.ground_plane()
        cx, cy = centre_xy
        if abs((a * cx + b * cy + c) - (fa * cx + fb * cy + fc)) > 0.03:  # implausible: trust the feet plane
            return (fa, fb, fc), "feet (local fit off)"
        return (float(a), float(b), float(c)), "local"

    def locate(self, img, names, pos, target: str) -> Optional[dict]:
        if getattr(img, "depth", None) is None:
            raise ValueError("KeypointLocator needs an RGB-D image (ATEC_WRIST_CAM=d435i)")
        tpl = TEMPLATES[target]
        self.last_hint = None
        self._set_joints(names, pos)
        mask = ndimage.binary_opening(colour_mask(img.rgb, tpl["colour"]), iterations=1)
        lab, n = ndimage.label(mask)
        if n == 0:
            return None
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        depth = img.depth
        P, vv, uu = self.scene_points(depth)  # whole view, for the ground and the obstacles
        in_mask = mask[vv, uu]
        blobs = []
        for k in np.argsort(-sizes)[:8]:
            if sizes[k] < MIN_BLOB_PX:
                break
            comp = lab == (k + 1)
            pc, _ = d435.backproject(depth, comp)
            if len(pc) < MIN_POINTS:
                continue
            blobs.append((int(k + 1), int(sizes[k]), self.cam_to_body(pc)))
        if not blobs:
            return None
        best = None
        for lid, npx, B in blobs:
            (ga, gb, gc), gsrc = self.local_ground(P, in_mask, np.median(B[:, :2], 0))
            h = B[:, 2] - (ga * B[:, 0] + gb * B[:, 1] + gc)
            keep = (h > -0.01) & (h < 0.5)  # flying pixels between the item and a far background drop out here
            B, h = B[keep], h[keep]
            if len(B) < MIN_POINTS:
                continue
            xy = B[:, :2]; cxy = np.median(xy, 0)
            ev, evec = np.linalg.eigh(np.cov((xy - cxy).T))
            major = evec[:, 1]
            s, t = (xy - cxy) @ major, (xy - cxy) @ np.array([-major[1], major[0]])
            L, Wd = np.ptp(np.percentile(s, [2, 98])), np.ptp(np.percentile(t, [2, 98]))
            top = float(np.percentile(h, 97))
            for pose, (lr, wr, hr) in tpl["poses"].items():
                if not (lr[0] <= L <= lr[1] and wr[0] <= Wd <= wr[1] and hr[0] <= top <= hr[1]):
                    continue
                nl, nw, nh = NOMINAL[target][pose]
                cost = abs(L - nl) / nl + abs(Wd - nw) / nw + abs(top - nh) / nh
                if best is None or cost < best["cost"]:
                    best = dict(cost=cost, lid=lid, pixels=npx, B=B, h=h, cxy=cxy, major=major, L=float(L), W=float(Wd),
                                top=top, pose=pose, ground=(ga, gb, gc), ground_src=gsrc, s=s, t=t)
        if best is None:
            # the target colour cut by the image border (a 32 cm lying bag): hint where to look again
            lid, npx, B = blobs[0]
            comp = lab == lid
            if comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any():
                self.last_hint = tuple(np.median(B[:, :2], 0))
            return None
        b = best
        ga, gb, gc = b["ground"]
        gz = lambda x, y: ga * x + gb * y + gc  # noqa: E731
        major, cxy = b["major"], b["cxy"]
        minor = np.array([-major[1], major[0]])
        cands = []
        grasped_pts = np.zeros((0, 3))
        if target == "watermelon_rind":
            # centre of the flat strip, closing across the long axis; TCP 4 cm above the LOCAL ground
            yaw = math.atan2(major[1], major[0])
            cands.append({"name": "rind centre", "xy": cxy, "tcp_h": 0.04, "yaw": yaw, "thin": False, "pref": 0.0})
            # off-centre along the strip (a distractor next to its middle blocks the open fingers there): the rind is
            # rigid enough to hold anywhere along it, as long as the 6.2 cm wide pads stay on it. Held 4 cm off-centre it
            # tilts in the pads (Isaac: origin rose 7.5-8.8 cm instead of 12, far end still on the ground): lift higher
            for off in (RIND_ALONG_OFF, -RIND_ALONG_OFF):
                if abs(off) <= b["L"] / 2 - 0.035:
                    cands.append({"name": f"rind {off * 100:+.0f}cm", "xy": cxy + off * major, "tcp_h": 0.04,
                                  "yaw": yaw, "thin": False, "pref": 0.3, "lift_extra": RIND_OFF_LIFT})
        elif b["pose"] == "standing":
            # handle = whatever stands above the red body's top inside its footprint, any colour (a white rope loop),
            # from the full-resolution depth. The G2 tips sit 3.2 cm below the TCP: the TCP goes to the handle's top,
            # the pads close on the rope, the tips stop just above the body.
            body_top = float(np.percentile(b["h"], 95))
            Pf, _, _ = self.scene_points(depth, stride=1)
            hf = Pf[:, 2] - gz(Pf[:, 0], Pf[:, 1])
            from scipy.spatial import cKDTree
            inside = cKDTree(b["B"][:, :2]).query(Pf[:, :2], distance_upper_bound=0.02)[0] < 0.02
            H = Pf[inside & (hf > body_top + 0.006) & (hf < body_top + 0.09)]
            # where: the handles sit at the middle of the bag's top. The thin rope is seen from one side only (its
            # median was 2-3 cm off, its own direction flipped between looks), so the xy comes from the red top rim:
            # the midpoint of its extent along / across the bag (not its mean: the far wall is hidden), the closing
            # across the bag's long side. Depth gives the handle's height.
            rim = b["B"][b["h"] > body_top - 0.03]
            rxy = rim[:, :2] if len(rim) >= 20 else b["B"][:, :2]
            sr, tr = (rxy - cxy) @ major, (rxy - cxy) @ minor
            hxy = cxy + 0.5 * (np.percentile(sr, 2) + np.percentile(sr, 98)) * major \
                + 0.5 * (np.percentile(tr, 2) + np.percentile(tr, 98)) * minor
            loop = major
            if len(H) >= 10:
                htop = float(np.percentile(H[:, 2] - gz(H[:, 0], H[:, 1]), 95))
                src = f"seen ({len(H)} pts)"
            else:
                htop, src = body_top + HANDLE_H, "assumed (not seen)"
            grasped_pts = H
            tcp_h = max(htop + 0.002, body_top + TIP_BELOW_TCP + 0.004)
            cands.append({"name": f"handle, {src}", "xy": hxy, "tcp_h": tcp_h, "yaw": math.atan2(loop[1], loop[0]),
                          "thin": True, "body_top": body_top})
            b["top"] = body_top
        else:
            # lying: the rope handle sticks out of one end of the red body (any colour, low): look beyond both ends
            from scipy.spatial import cKDTree
            Pf, _, _ = self.scene_points(depth, stride=1)
            hf = Pf[:, 2] - gz(Pf[:, 0], Pf[:, 1])
            s_all = (Pf[:, :2] - cxy) @ major
            t_all = (Pf[:, :2] - cxy) @ minor
            not_body = cKDTree(b["B"][:, :2]).query(Pf[:, :2], distance_upper_bound=0.012)[0] > 0.012
            best_end = None
            for sgn in (1, -1):
                edge = float(np.percentile(sgn * b["s"], 99))
                sel = not_body & (sgn * s_all > edge - 0.005) & (sgn * s_all < edge + 0.08) & (np.abs(t_all) < 0.06) \
                    & (hf > LYING_HANDLE_MIN_H) & (hf < 0.08)
                if best_end is None or sel.sum() > best_end[0]:
                    best_end = (int(sel.sum()), sgn, edge, sel)
            n_h, sgn, edge, sel = best_end
            if n_h < 8:  # handle flat on the ground: not visible in depth, nothing we can pinch (bench: same)
                n_h = 0
            H = Pf[sel] if n_h else np.zeros((0, 3))
            grasped_pts = H
            # the 6.2 cm wide fingers must stay clear of the body: centre them 4.5 cm beyond the body's end (they
            # cover end + 1.4 .. 7.6 cm of the handle), on the handle's line
            if n_h:
                hxy = cxy + sgn * (edge + 0.045) * major + float(np.median(t_all[sel])) * minor
                htop = float(np.percentile(hf[sel], 90))
            # the handle may lie flat: the tips go down to 5 mm above the ground, the pads close on the rope
                yaw = math.atan2(major[1], major[0])  # closing across the bag axis
                cands.append({"name": f"lying handle ({n_h} pts, {htop * 100:.1f} cm high)", "xy": hxy,
                              "tcp_h": max(TIP_BELOW_TCP + 0.005, htop + 0.002), "yaw": yaw, "thin": True})
        for c in cands:
            c["xy"] = np.asarray(c["xy"], float)
            c["ground_z"] = float(gz(*c["xy"]))
            c["tcp_z"] = c["ground_z"] + c["tcp_h"]
        # obstacles: above-ground points that are not the target (distractors, debris; for the bag: its own body
        # too, so the fingers keep clear of it while they straddle the handle)
        hP = P[:, 2] - gz(P[:, 0], P[:, 1])
        target_px = lab[vv, uu] == b["lid"]
        obst = P[(hP > OBST_MIN_H) & (hP < 0.6) & ~target_px]
        obst = drop_isolated(obst)  # flying pixels (e.g. off the robot's own fingertips) float alone in space
        if len(grasped_pts) and len(obst):  # what the fingers close on is not an obstacle (the white rope handle)
            from scipy.spatial import cKDTree
            obst = obst[cKDTree(grasped_pts).query(obst, distance_upper_bound=0.02)[0] > 0.02]
        body = b["B"]
        if target == "red_paper_bag" and cands:
            hx = cands[0]["xy"]
            obst = np.r_[obst, body[np.linalg.norm(body[:, :2] - hx[None], axis=1) > 0.035]]
        yaw_item = math.atan2(major[1], major[0])
        yaw_item = (yaw_item + math.pi / 2) % math.pi - math.pi / 2
        return {"target": target, "pose_class": b["pose"], "pose": (float(cxy[0]), float(cxy[1]), float(gz(*cxy)), yaw_item),
                "ground": float(gz(*cxy)), "ground_src": b["ground_src"], "extent": (round(b["L"], 3), round(b["W"], 3), round(b["top"], 3)),
                "rest_low": float(np.percentile(b["h"], 5)), "rest_top": b["top"], "pixels": b["pixels"],
                "n_blobs": len(blobs), "cands": cands, "obstacles": obst[::2], "target_points": body[::2],
                "all_points": drop_isolated(P[(hP > OBST_MIN_H) & (hP < 0.6)])[::2], "ground_plane": b["ground"]}
