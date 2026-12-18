"""Bridge between the mjlab env and the SuperMimic learner, for the A2 (adapted from go2-supermimic, MIT).

World-model state s (70), joints in MJCF order (FL FR RL RR), limb points FR FL RR RL:
  base height above the ground under it (1), gravity in body frame (3), base linear velocity in the yaw frame
  (3), base angular velocity in body frame (3), joint pos - default (12), joint vel (12), then hip, knee and foot
  positions relative to the base in the yaw frame (3 x 4 x 3).
The planar pose (x, y, yaw) is not part of s: the model predicts its change in the previous yaw frame.

Task state (outside s, exact in imagination): the velocity command (vx, vy, wz), the episode clock (gait
phase) and the per-episode height-scan bias. The actor observation is Unitree's deploy.yaml velocity layout
(47 values, history 1) plus a local height scan (77 values: base height above the ground at each scan point,
the robot-centric elevation map a LiDAR stack provides on the robot), rebuilt here exactly so a policy trained
in imagination runs in the env unchanged.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch

from a2_supermimic.robot import BASE_BODY, FOOT_GEOM_NAMES, LEGS
from a2_supermimic.terrain import SCAN_POINTS, ground

STATE_DIM = 70
POSE_DELTA_DIM = 3
CONTEXT_DIM = 4  # foot friction (1), base COM offset (3)
NUM_JOINTS = 12
CMD_DIM = 3
GAIT_PERIOD = 0.6  # deploy.yaml gait_phase period
STAND_CMD = 0.1  # below this command norm the phase reads (0, 0) (deploy and training)

Z = slice(0, 1)
GRAV = slice(1, 4)
V_YAW = slice(4, 7)
W_B = slice(7, 10)
Q = slice(10, 22)
QD = slice(22, 34)
HIPS = slice(34, 46)
KNEES = slice(46, 58)
FEET = slice(58, 70)
HIP_BODIES = tuple(f"{leg}_thigh" for leg in LEGS)
KNEE_BODIES = tuple(f"{leg}_calf" for leg in LEGS)
FOOT_SITES = LEGS
FOOT_RADIUS = 0.032

# Actor terms in deploy.yaml order, per-frame dims; noise half-widths as in Unitree's velocity task.
OBS_TERMS = (
  ("base_ang_vel", 3),
  ("projected_gravity", 3),
  ("command", 3),
  ("phase", 2),
  ("joint_pos", 12),
  ("joint_vel", 12),
  ("actions", 12),
  ("height_scan", SCAN_POINTS),
)
OBS_DIM = sum(d for _, d in OBS_TERMS)
DEPLOY_OBS_DIM = 47  # Unitree's blind deploy.yaml layout = the first 47 values
OBS_NOISE = {"base_ang_vel": 0.2, "projected_gravity": 0.05, "joint_pos": 0.01, "joint_vel": 1.5, "height_scan": 0.03}
# Height-scan errors of a LiDAR elevation map (ASSUMED): per-cell noise (above), a per-episode offset (map /
# base-height drift) and cells that drop out (no return, grass); a dropped cell reads as flat ground.
SCAN_BIAS = 0.03
SCAN_DROPOUT = 0.05


def yaw_rotate_inverse(v: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
  """World vector (N, 3) into the yaw frame."""
  c, s = yaw.cos(), yaw.sin()
  return torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], -1)


def phase_obs(t: torch.Tensor, cmd: torch.Tensor) -> torch.Tensor:
  """Gait phase (sin, cos) from the episode clock t (N,), zero while the command is below STAND_CMD."""
  ph = torch.remainder(t, GAIT_PERIOD) / GAIT_PERIOD
  out = torch.stack([torch.sin(2 * math.pi * ph), torch.cos(2 * math.pi * ph)], -1)
  moving = (cmd.norm(dim=-1) >= STAND_CMD).float().unsqueeze(-1)
  return out * moving


def feet_world_z(s: torch.Tensor) -> torch.Tensor:
  """Foot site heights (N, 4) above the ground under the base."""
  return s[:, Z] + s[:, FEET].reshape(-1, 4, 3)[..., 2]


def limb_points_world(s: torch.Tensor, pose: torch.Tensor, ground_z: torch.Tensor) -> dict[str, torch.Tensor]:
  """World-frame hips, knees and feet (each (N, 4, 3)); ground_z (N,) is the ground under the base."""
  c, si = pose[:, 2].cos(), pose[:, 2].sin()
  base = torch.cat([pose[:, :2], (s[:, 0] + ground_z).unsqueeze(-1)], -1).unsqueeze(1)
  out = {}
  for name, sl in (("hips", HIPS), ("knees", KNEES), ("feet", FEET)):
    rel = s[:, sl].reshape(-1, 4, 3)
    x = c.unsqueeze(-1) * rel[..., 0] - si.unsqueeze(-1) * rel[..., 1]
    y = si.unsqueeze(-1) * rel[..., 0] + c.unsqueeze(-1) * rel[..., 1]
    out[name] = base + torch.stack([x, y, rel[..., 2]], -1)
  return out


@dataclass
class RobotConsts:
  default_q: torch.Tensor  # (N, 12)
  action_scale: torch.Tensor  # (N, 12)
  kp: torch.Tensor  # (12,)
  kd: torch.Tensor
  effort: torch.Tensor
  soft_limits: torch.Tensor  # (N, 12, 2)


def robot_consts(env) -> RobotConsts:
  robot = env.scene["robot"]
  term = env.action_manager.get_term("joint_pos")
  names = term._target_names
  assert term._target_ids.tolist() == list(range(NUM_JOINTS)), "expect actions in joint order"
  kp, kd, eff = [], [], []
  for n in names:
    for act in robot.cfg.articulation.actuators:
      if any(re.fullmatch(expr, n) for expr in act.target_names_expr):
        kp.append(act.stiffness); kd.append(act.damping); eff.append(act.effort_limit)
        break
    else:
      raise KeyError(f"no actuator for joint {n}")
  dev = env.device
  scale = term._scale
  if not torch.is_tensor(scale):
    scale = torch.full((env.num_envs, NUM_JOINTS), float(scale), device=dev)
  return RobotConsts(default_q=robot.data.default_joint_pos[:, :NUM_JOINTS].clone(), action_scale=scale.clone(),
                     kp=torch.tensor(kp, device=dev), kd=torch.tensor(kd, device=dev),
                     effort=torch.tensor(eff, device=dev),
                     soft_limits=robot.data.soft_joint_pos_limits[:, :NUM_JOINTS].clone())


_LIMB_IDS: dict[int, tuple] = {}


def limb_positions_w(robot) -> dict[str, torch.Tensor]:
  key = id(robot)
  if key not in _LIMB_IDS:
    hips, _ = robot.find_bodies(HIP_BODIES, preserve_order=True)
    knees, _ = robot.find_bodies(KNEE_BODIES, preserve_order=True)
    feet, _ = robot.find_sites(FOOT_SITES, preserve_order=True)
    _LIMB_IDS[key] = (hips, knees, feet)
  hips, knees, feet = _LIMB_IDS[key]
  d = robot.data
  return {"hips": d.body_link_pos_w[:, hips], "knees": d.body_link_pos_w[:, knees], "feet": d.site_pos_w[:, feet]}


def robot_state(env, field=None) -> torch.Tensor:
  d = env.scene["robot"].data
  heading = d.heading_w
  limbs = limb_positions_w(env.scene["robot"])
  rel = []
  for name in ("hips", "knees", "feet"):
    r = limbs[name] - d.root_link_pos_w.unsqueeze(1)
    rel.append(torch.stack([yaw_rotate_inverse(r[:, i], heading) for i in range(4)], 1))
  base_h = d.root_link_pos_w[:, 2:3] - ground(d.root_link_pos_w[:, :2], field).unsqueeze(-1)
  return torch.cat([base_h, d.projected_gravity_b, yaw_rotate_inverse(d.root_link_lin_vel_w, heading),
                    d.root_link_ang_vel_b, (d.joint_pos - d.default_joint_pos)[:, :NUM_JOINTS],
                    d.joint_vel[:, :NUM_JOINTS]]  # the legs come first; an arm's joints follow
                   + [r.reshape(-1, 12) for r in rel], dim=-1)


def planar_pose(env) -> torch.Tensor:
  d = env.scene["robot"].data
  return torch.cat([d.root_link_pos_w[:, :2], d.heading_w.unsqueeze(-1)], dim=-1)


def pose_delta(pose0: torch.Tensor, pose1: torch.Tensor) -> torch.Tensor:
  c, s = pose0[:, 2].cos(), pose0[:, 2].sin()
  dx, dy = pose1[:, 0] - pose0[:, 0], pose1[:, 1] - pose0[:, 1]
  dyaw = torch.atan2((pose1[:, 2] - pose0[:, 2]).sin(), (pose1[:, 2] - pose0[:, 2]).cos())
  return torch.stack([c * dx + s * dy, -s * dx + c * dy, dyaw], dim=-1)


def apply_pose_delta(pose: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
  c, s = pose[:, 2].cos(), pose[:, 2].sin()
  return torch.stack([pose[:, 0] + c * delta[:, 0] - s * delta[:, 1], pose[:, 1] + s * delta[:, 0] + c * delta[:, 1],
                      pose[:, 2] + delta[:, 2]], dim=-1)


class ContextReader:
  """Per-env domain-randomisation context xi: foot friction and base COM offset."""

  def __init__(self, env):
    robot = env.scene["robot"]
    local_geoms, _ = robot.find_geoms(FOOT_GEOM_NAMES)
    local_body, _ = robot.find_bodies(BASE_BODY)
    self.foot_geom = robot.indexing.geom_ids[local_geoms[0]]
    self.base_body = robot.indexing.body_ids[local_body[0]]
    self.env = env
    self.base_ipos0 = self._ipos().clone()

  def _ipos(self) -> torch.Tensor:
    ipos = self.env.sim.model.body_ipos
    return ipos[:, self.base_body] if ipos.ndim == 3 else ipos[self.base_body].expand(self.env.num_envs, 3)

  def read(self) -> torch.Tensor:
    fr = self.env.sim.model.geom_friction
    mu = fr[:, self.foot_geom, 0] if fr.ndim == 3 else fr[self.foot_geom, 0].expand(self.env.num_envs)
    return torch.cat([mu.unsqueeze(-1), self._ipos() - self.base_ipos0], dim=-1)


def corrupt_scan(scan: torch.Tensor, base_h: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
  """Per-episode offset + dropped cells (read as flat ground). Per-cell noise is added with the other terms."""
  scan = scan + bias.unsqueeze(-1)
  drop = torch.rand_like(scan) < SCAN_DROPOUT
  return torch.where(drop, base_h.expand_as(scan), scan)


def obs_frame(s, last_action, cmd, t, encoder_bias, noise: bool, scan: torch.Tensor) -> torch.Tensor:
  """The actor observation (N, 124) from the model state, command, clock and height scan (N, 77)."""
  frame = {
    "base_ang_vel": s[:, W_B],
    "projected_gravity": s[:, GRAV],
    "command": cmd,
    "phase": phase_obs(t, cmd),
    "joint_pos": s[:, Q] + encoder_bias,
    "joint_vel": s[:, QD],
    "actions": last_action,
    "height_scan": scan,
  }
  if noise:
    for k, w in OBS_NOISE.items():
      frame[k] = frame[k] + (torch.rand_like(frame[k]) * 2 - 1) * w
  return torch.cat([frame[n] for n, _ in OBS_TERMS], dim=-1)
