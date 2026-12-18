"""Item localisation from the wrist camera, using only what the robot knows (no simulator truth).

- camera pose: forward kinematics of the measured arm joints (same URDF and camera mount as the scene)
- ground: a plane through the four foot contact points (leg joint FK, foot sphere radius 0.032 m)
- item: segmented in the image, each item pixel's ray intersected with the plane at half the item height; the
  points give the centre (mean) and the long axis (PCA) -> (x, y, ground z, yaw) in the body frame

Segmentation is a colour threshold for the sim rind (red flesh / green skin on grey ground, white robot). On the
real robot it becomes a detector + mask model (YOLO + SAM); everything after the mask stays.

    loc = RindLocator()
    est = loc.locate(rgb, joint_names, joint_pos)   # None if too few item pixels
"""
from __future__ import annotations

import math
from typing import Optional

import mujoco
import numpy as np
from scipy import ndimage

from .scene import WRIST_CAM_RES, build

FOOT_RADIUS = 0.032  # m, foot sphere in the URDF
FOOT_LOCAL = np.array([0.0, 0.0, -0.275])  # foot sphere centre in the calf frame
ITEM_HALF_HEIGHT = 0.0175  # m: rays are cut at mid-height of the rind (3.5 cm)
MIN_PIXELS = 150


def segment_rind(rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of rind pixels (red flesh or green skin), largest blob only."""
    x = rgb.astype(np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    red = (r > 90) & (r > 1.6 * g) & (r > 1.6 * b)
    green = (g > 60) & (g > 1.2 * r) & (g > 1.2 * b)
    mask = ndimage.binary_opening(red | green, iterations=1)
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


def _rotvec(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = np.asarray(v) / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


class RindLocator:
    """``calib_mm`` / ``calib_deg``: the wrist camera mount the robot believes in is off by this much (drawn per
    ``new_calibration`` call: a random direction, this size) - a real camera is never calibrated exactly."""

    def __init__(self, model: Optional[mujoco.MjModel] = None, calib_mm: float = 0.0, calib_deg: float = 0.0,
                 seed: int = 0):
        self.calib_mm, self.calib_deg = calib_mm, calib_deg
        self.rng = np.random.default_rng([seed, 11])
        self.dp, self.dR = np.zeros(3), np.eye(3)
        self.new_calibration()
        self.m = model if model is not None else build().compile()
        self.d = mujoco.MjData(self.m)
        self.cam = self.m.camera("wrist_camera").id
        w, h = WRIST_CAM_RES
        self.f = (h / 2) / math.tan(math.radians(float(self.m.cam_fovy[self.cam])) / 2)
        self.cx, self.cy = w / 2, h / 2
        self.calves = [self.m.body(f"{leg}_calf").id for leg in ("FL", "FR", "RL", "RR")]

    def new_calibration(self) -> None:
        """Draw a new mount error (call once per episode / per 'robot')."""
        d = self.rng.normal(size=3); d /= np.linalg.norm(d)
        a = self.rng.normal(size=3); a /= np.linalg.norm(a)
        self.dp = d * self.calib_mm / 1000.0
        self.dR = _rotvec(a * math.radians(self.calib_deg))

    def _set_joints(self, names, pos):
        for n, q in zip(names, pos):
            self.d.qpos[self.m.joint(n).qposadr[0]] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_camlight(self.m, self.d)  # camera poses are not part of mj_kinematics

    def ground_plane(self):
        """(a, b, c) with ground z = a x + b y + c in the body frame, from the four feet."""
        feet = np.array([self.d.xpos[c] + self.d.xmat[c].reshape(3, 3) @ FOOT_LOCAL for c in self.calves])
        A = np.c_[feet[:, 0], feet[:, 1], np.ones(4)]
        a, b, c = np.linalg.lstsq(A, feet[:, 2] - FOOT_RADIUS, rcond=None)[0]
        return a, b, c

    def locate(self, rgb: np.ndarray, names, pos, mask: Optional[np.ndarray] = None) -> Optional[dict]:
        """Item pose from one wrist image and the joint state it was taken with (body frame)."""
        mask = segment_rind(rgb) if mask is None else mask
        n = int(mask.sum())
        if n < MIN_PIXELS:
            return None
        self._set_joints(names, pos)
        a, b, c = self.ground_plane()
        R0 = self.d.cam_xmat[self.cam].reshape(3, 3)  # MuJoCo camera: x right, y up, looks along -z
        p = self.d.cam_xpos[self.cam].copy() + R0 @ self.dp  # believed mount = true mount + calibration error
        R = R0 @ self.dR
        v, u = np.nonzero(mask)
        rays = np.c_[(u + 0.5 - self.cx) / self.f, -(v + 0.5 - self.cy) / self.f, -np.ones(n)] @ R.T
        # intersect with the plane lifted by half the item height: (p + t d).z = a x + b y + c + h
        nrm = np.array([-a, -b, 1.0])
        t = (c + ITEM_HALF_HEIGHT - p @ nrm) / (rays @ nrm)
        pts = p + t[:, None] * rays
        pts = pts[t > 0]
        xy = pts[:, :2]
        centre = xy.mean(0)
        evals, evecs = np.linalg.eigh(np.cov((xy - centre).T))
        major = evecs[:, 1]
        yaw = math.atan2(major[1], major[0])
        yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2
        z = a * centre[0] + b * centre[1] + c
        length, width = (math.sqrt(12 * max(e, 0)) for e in (evals[1], evals[0]))  # extent of a uniform strip
        touches_edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        return {"pose": (float(centre[0]), float(centre[1]), float(z), float(yaw)), "ground": float(z),
                "pixels": n, "length": length, "width": width, "touches_edge": touches_edge}
