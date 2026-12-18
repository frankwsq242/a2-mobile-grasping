"""Intel RealSense D435i on the wrist (owner, 2026-11-23): colour 640 x 480 with depth aligned to it, and a depth model
fitted to our own D435i frames from a YAM arm bench (20 scenes, table plane fit):

| distance | plane residual std | p95 |
|---|---|---|
| 0.40-0.55 m | 2.9 mm | 6.7 mm |
| 0.55-0.70 m | 3.0 mm | 6.6 mm |
| 0.70-0.85 m | 3.9 mm | 7.8 mm |
| 0.85-1.10 m | 4.6 mm | 8.7 mm |

-> sigma(z) = 2.3 mm + 2.4 mm * z^2 (z in m). 5 % of the pixels have no depth (shadows, edges). Outlines carry "flying
pixels" (depth between the object and the background; 1.4 % of the pixels sit at a > 2 cm jump): on the bench they
faked a cup's mouth and lifted a bag's edge, so the model reproduces them. Depth closer than MIN_Z is invalid
(measured on the bench, 640 x 480): from the grasp pose the D435i cannot see the item in depth, only in colour.
Intrinsics are the bench camera's (USB2, 640 x 480 colour profile).
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy import ndimage

W, H = 640, 480
FX, FY = 608.63, 608.58  # bench D435i colour intrinsics (calib/captures.json)
CX, CY = W / 2, H / 2  # the simulator renders a centred principal point (bench: 321.3, 252.8)
FOVY_DEG = math.degrees(2 * math.atan(H / 2 / FY))  # 43.0 deg
FOVX_DEG = math.degrees(2 * math.atan(W / 2 / FX))  # 55.4 deg
MIN_Z, MAX_Z = 0.28, 3.0  # m
SIGMA_A, SIGMA_B = 0.0023, 0.0024  # sigma(z) = A + B z^2
HOLE_P = 0.03  # random dropouts on top of the shadow / edge holes
EDGE_JUMP = 0.02  # m: depth discontinuity that produces flying pixels / holes
FLY_P = 0.5  # share of the pixels next to a jump that fly (the rest of them are holes)


def depth_realism(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Ideal depth (m, along the optical axis, inf / 0 = nothing) -> what the D435i returns (0 = invalid)."""
    z = np.where(np.isfinite(z), z, 0.0).astype(np.float32)
    out = z + rng.normal(0.0, 1.0, z.shape).astype(np.float32) * (SIGMA_A + SIGMA_B * z * z)
    # flying pixels: a 1-2 px band on both sides of a depth jump takes a value between the two surfaces
    zmax = ndimage.maximum_filter(z, size=5)
    zmin = ndimage.minimum_filter(np.where(z > 0, z, 9.0), size=5)
    edge = (zmax - zmin > EDGE_JUMP) & (z > 0)
    u = rng.random(z.shape).astype(np.float32)
    fly = edge & (u < FLY_P)
    out = np.where(fly, zmin + rng.random(z.shape).astype(np.float32) * (zmax - zmin), out)
    hole = (edge & ~fly) | (rng.random(z.shape) < HOLE_P)
    out[hole] = 0.0
    out[(z < MIN_Z) | (z > MAX_Z)] = 0.0
    return out


def backproject(depth: np.ndarray, mask: Optional[np.ndarray] = None, stride: int = 1) -> tuple:
    """Camera-frame points (x right, y down, z forward; OpenCV) of the valid depth pixels (in ``mask``)."""
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[::stride, ::stride]
    ok = z > 0
    if mask is not None:
        ok &= mask[::stride, ::stride]
    u, v, z = u[ok], v[ok], z[ok]
    return np.c_[(u - CX) / FX * z, (v - CY) / FY * z, z], (v, u)


import functools  # noqa: E402
from dataclasses import dataclass  # noqa: E402

from a2_twin.platform.interface import Image  # noqa: E402


@dataclass(frozen=True)
class RGBDImage(Image):
    """``Image`` + the aligned D435i depth (m, 0 = invalid), same size as ``rgb``. ``depth_fn``: computed on first
    access instead (the simulator renders at 10-25 Hz, the skill reads depth a few times per grasp)."""
    depth_fn: Optional[object] = None

    @functools.cached_property
    def depth(self) -> np.ndarray:
        return self.depth_fn()


def heightfield_depth(cam_pos, R_cam_ros, ground_xy_fn, step: int = 4, t_max: float = 2.5, dt: float = 0.008):
    """Depth (m along the optical axis) of the terrain seen through every pixel, by marching camera rays over a
    height field (``ground_xy_fn(x, y)`` vectorised, world). For a ground that renders colour but no depth (e.g. a
    Gaussian-splat scene over a hidden collision mesh), the D435i's view of the ground is rebuilt from the height field."""
    v, u = np.mgrid[0:H:step, 0:W:step]
    rays = np.stack([(u - CX) / FX, (v - CY) / FY, np.ones_like(u, float)], -1).reshape(-1, 3) @ np.asarray(R_cam_ros).T
    p = np.asarray(cam_pos, float)
    t_prev = np.zeros(len(rays)); hit = np.full(len(rays), np.inf)
    above_prev = np.ones(len(rays), bool)
    for t in np.arange(0.15, t_max, dt):
        q = p + t * rays
        g = ground_xy_fn(q[:, 0], q[:, 1])
        below = q[:, 2] <= g
        new = below & ~np.isfinite(hit)
        hit[new] = t - dt / 2
        if np.isfinite(hit).all():
            break
    z = hit.reshape(v.shape)
    zf = np.repeat(np.repeat(z, step, 0), step, 1)[:H, :W]
    return zf
