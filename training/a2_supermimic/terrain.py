"""Training terrain for the A2 and the ground scan the world model sees (adapted from go2-supermimic,
target/terrain.py and env/terrains.py, MIT; static obstacles removed).

The terrain mix covers what the ATEC2026 Stage-1 trail asks of a walking robot (see docs/competition_spec.md):
stone stairs up and down (15 cm rise, 32 cm run on the course), 8-10 deg earth slopes, cobbles 1-3 cm proud,
grass bumps +-4 cm. Five rows of rising difficulty; harder rows open during training.

The world model (never the deployed actor, which is blind like Unitree's deploy policy) gets the ground as a
grid of SCAN_POINTS around the base in the yaw frame: how far the surface at each point lies below the ground
under the base ("relief"). Terrain heights come from a HeightField ray-cast once from the generated terrain.
"""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
import torch

from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import (box_random_grid, flat, hf_pyramid_slope, hf_pyramid_slope_inv, pyramid_stairs,
                                   pyramid_stairs_inv, random_rough)
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

# Scan grid in the yaw frame: 11 x 7 points, 15 x 12 cm apart, from behind the hind feet to ahead of the head.
SCAN_X = tuple(-0.75 + 0.15 * i for i in range(11))
SCAN_Y = tuple(-0.36 + 0.12 * j for j in range(7))
SCAN_POINTS = len(SCAN_X) * len(SCAN_Y)
RELIEF_CLIP = (-1.2, 1.2)

A2_TERRAINS = TerrainGeneratorCfg(
  seed=7,
  size=(10.0, 10.0),
  border_width=10.0,
  num_rows=5,
  num_cols=7,
  curriculum=True,
  sub_terrains={
    "flat": flat(proportion=0.10),
    "stairs": pyramid_stairs(proportion=0.25, step_height_range=(0.05, 0.18), step_width=0.32, platform_width=2.0),
    "stairs_inv": pyramid_stairs_inv(proportion=0.20, step_height_range=(0.05, 0.18), step_width=0.32,
                                     platform_width=2.0),
    "boxes": box_random_grid(proportion=0.10, grid_width=0.45, grid_height_range=(0.02, 0.06), platform_width=1.5),
    "rough": random_rough(proportion=0.15, noise_range=(0.01, 0.05), noise_step=0.01),
    "slope": hf_pyramid_slope(proportion=0.10, slope_range=(0.0, 0.35)),
    "slope_inv": hf_pyramid_slope_inv(proportion=0.10, slope_range=(0.0, 0.35)),
  },
  add_lights=True,
)


def a2_terrain() -> TerrainEntityCfg:
  return TerrainEntityCfg(terrain_type="generator", terrain_generator=copy.deepcopy(A2_TERRAINS),
                          max_init_terrain_level=None)


def scan_offsets(device) -> torch.Tensor:
  xs, ys = torch.meshgrid(torch.tensor(SCAN_X), torch.tensor(SCAN_Y), indexing="ij")
  return torch.stack([xs.flatten(), ys.flatten()], -1).to(device)  # (P, 2)


class HeightField:
  """Terrain height z(x, y) on a regular world grid (bilinear, differentiable in x, y)."""

  def __init__(self, heights: torch.Tensor, origin: tuple[float, float], res: float):
    self.h = heights  # (H, W): row = y, column = x
    self.origin = origin
    self.res = res

  def sample(self, xy: torch.Tensor) -> torch.Tensor:
    gx = (xy[..., 0] - self.origin[0]) / self.res
    gy = (xy[..., 1] - self.origin[1]) / self.res
    H, W = self.h.shape
    # nan_to_num: a diverged env (NaN position) gave a garbage index (CUDA index out of bounds, c8 0.6 m probe)
    gx = torch.nan_to_num(gx, nan=0.0, posinf=0.0, neginf=0.0).clamp(0, W - 1.001)
    gy = torch.nan_to_num(gy, nan=0.0, posinf=0.0, neginf=0.0).clamp(0, H - 1.001)
    x0, y0 = gx.floor().long(), gy.floor().long()
    fx, fy = gx - x0, gy - y0
    h00, h01 = self.h[y0, x0], self.h[y0, x0 + 1]
    h10, h11 = self.h[y0 + 1, x0], self.h[y0 + 1, x0 + 1]
    return (h00 * (1 - fx) + h01 * fx) * (1 - fy) + (h10 * (1 - fx) + h11 * fx) * fy

  def save(self, path: str) -> None:
    torch.save({"h": self.h.cpu(), "origin": self.origin, "res": self.res}, path)

  @staticmethod
  def load(path: str, device) -> "HeightField":
    d = torch.load(path, map_location=device)
    return HeightField(d["h"].to(device), tuple(d["origin"]), d["res"])


def build_height_field(model, data, geom_ids, bounds, res: float, device) -> HeightField:
  """Ray-cast the given terrain geoms straight down on a grid (CPU MuJoCo, once)."""
  import mujoco

  x0, y0, x1, y1 = bounds
  xs = np.arange(x0, x1 + 1e-9, res)
  ys = np.arange(y0, y1 + 1e-9, res)
  saved = model.geom_group.copy()
  model.geom_group[:] = 5
  model.geom_group[geom_ids] = 0
  groups = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
  heights = np.zeros((len(ys), len(xs)), dtype=np.float32)
  down = np.array([0.0, 0.0, -1.0])
  gid = np.zeros(1, dtype=np.int32)
  top = 20.0
  for i, y in enumerate(ys):
    for j, x in enumerate(xs):
      d = mujoco.mj_ray(model, data, np.array([x, y, top]), down, groups, 1, -1, gid)
      heights[i, j] = top - d if d >= 0 else 0.0
  model.geom_group[:] = saved
  return HeightField(torch.tensor(heights, device=device), (float(x0), float(y0)), res)


def env_height_field(env, robot_geoms: set[int], half: float, res: float, cache_dir: str) -> HeightField:
  """Height field of an env's terrain over all sub-terrain origins +- half, ray-cast once, cached by content."""
  tiles = env.scene.terrain.terrain_origins
  origins = (tiles.reshape(-1, 3) if tiles is not None else env.scene.env_origins)[:, :2].cpu().numpy()
  bounds = (origins[:, 0].min() - half, origins[:, 1].min() - half,
            origins[:, 0].max() + half, origins[:, 1].max() + half)
  model = env.sim.mj_model
  geoms = [g for g in range(model.ngeom) if g not in robot_geoms]
  key = hashlib.sha1(np.concatenate([model.geom_pos[geoms].ravel(), model.geom_size[geoms].ravel(),
                                     np.array(bounds), [res]]).tobytes()
                     + (model.hfield_data.tobytes() if model.nhfield else b"")).hexdigest()[:12]
  path = Path(cache_dir) / f"heightfield_{key}.pt"
  if path.exists():
    return HeightField.load(str(path), env.device)
  import mujoco

  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  field = build_height_field(model, data, geoms, bounds, res, env.device)
  path.parent.mkdir(parents=True, exist_ok=True)
  field.save(str(path))
  return field


def ground(xy: torch.Tensor, field: HeightField | None) -> torch.Tensor:
  """Terrain height under points (...); 0 on flat ground."""
  if field is None:
    return torch.zeros_like(xy[..., 0])
  return field.sample(xy)


def scan_world(base_xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  off = scan_offsets(base_xy.device)
  c, s = yaw.cos().unsqueeze(-1), yaw.sin().unsqueeze(-1)
  x = base_xy[:, None, 0] + c * off[:, 0] - s * off[:, 1]
  y = base_xy[:, None, 1] + s * off[:, 0] + c * off[:, 1]
  return torch.stack([x, y], -1)


def foot_rise(feet_xy: torch.Tensor, yaw: torch.Tensor, field: HeightField | None, lookahead: float) -> torch.Tensor:
  """How much higher the ground is ``lookahead`` ahead of each foot (along the heading) than under it, (N, F) >= 0."""
  if field is None:
    return torch.zeros_like(feet_xy[..., 0])
  fwd = torch.stack([yaw.cos(), yaw.sin()], -1).unsqueeze(1)
  return (ground(feet_xy + lookahead * fwd, field) - ground(feet_xy, field)).clamp(0.0, 0.25)


def relief(base_xy: torch.Tensor, yaw: torch.Tensor, field: HeightField | None, grad: bool = False) -> torch.Tensor:
  """Ground under the base minus the ground at each scan point (N, P). Not differentiated unless grad=True."""
  if not grad:
    with torch.no_grad():
      return relief(base_xy, yaw, field, grad=True)
  under = ground(base_xy, field).unsqueeze(-1)
  return (under - ground(scan_world(base_xy, yaw), field)).clamp(*RELIEF_CLIP)
