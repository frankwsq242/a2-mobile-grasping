"""Velocity-tracking reward of the A2, written once for both the env (logging) and imagination (training).

Terms and weights follow Unitree's A2 velocity task (unitree_rl_mjlab velocity_env_cfg.py + a2 env_cfgs.py):
velocity tracking, orientation, speed-dependent posture, trot gait from the phase clock (FR+RL / FL+RR),
swing clearance, foot slip, standing still, and the usual regularisers. Every term is a smooth function of the
world-model state, so imagination can back-propagate through it; contacts are soft (foot height kernel).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch

from a2_supermimic import state as st

STAND_THRESHOLD = 0.1  # command norm below which the robot should stand still
RUN_THRESHOLD = 1.5
GAIT_OFFSETS = (0.0, 0.5, 0.5, 0.0)  # FR FL RR RL: trot
STANCE_FRACTION = 0.56
CLEARANCE = 0.10  # swing height of the foot site above the ground on flat ground [m]
STEP_LOOKAHEAD = 0.25  # look this far ahead of each foot for a rise (a stair riser) [m]
STALL_SPEED = 0.12  # forward speed below which a forward command counts as stalled [m/s]
CONTACT_HEIGHT = st.FOOT_RADIUS + 0.012  # foot site this low above the ground = in contact
CONTACT_SOFTNESS = 0.005
MIN_BASE_HEIGHT = 0.25
# posture std per joint (hip, thigh, calf), standing / walking / running (Unitree a2 env_cfgs.py)
POSE_STD = {"standing": (0.05, 0.1, 0.15), "walking": (0.15, 0.35, 0.5), "running": (0.15, 0.35, 0.5)}


@dataclass(kw_only=True)
class RewardWeights:
  track_linear_velocity: float = 1.0
  track_angular_velocity: float = 1.0
  body_orientation_l2: float = -1.0
  pose: float = 1.0
  body_ang_vel: float = -0.05
  joint_acc_l2: float = -2.5e-7
  joint_pos_limits: float = -10.0
  action_rate_l2: float = -0.05
  joint_torques_l2: float = -1e-5
  foot_gait: float = 0.5
  foot_clearance: float = -2.0
  forward_stall: float = -1.0
  foot_stumble: float = -20.0
  foot_slip: float = -0.25
  stand_still: float = -1.0
  base_height_low: float = -10.0
  terminated: float = -200.0


WEIGHT_NAMES = tuple(f.name for f in fields(RewardWeights))


def _pose_std(cmd: torch.Tensor, device) -> torch.Tensor:
  speed = cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs()
  per = {k: torch.tensor(v * 4, device=device) for k, v in POSE_STD.items()}  # 12 joints, leg-major (hip thigh calf)
  std = torch.where((speed < STAND_THRESHOLD).unsqueeze(-1), per["standing"],
                    torch.where((speed < RUN_THRESHOLD).unsqueeze(-1), per["walking"], per["running"]))
  return std


def soft_contact(foot_h: torch.Tensor) -> torch.Tensor:
  return torch.sigmoid((CONTACT_HEIGHT - foot_h) / CONTACT_SOFTNESS)


def terms(*, s0, s1, a, a_prev, cmd, t, foot_h, foot_vxy, foot_rise, q_abs, default_q, soft_limits, kp, kd, effort,
          action_scale, dt) -> dict[str, torch.Tensor]:
  """Every reward term (N,) for one step s0 -> s1 under command cmd at clock t (time of s1).
  foot_h (N, 4): foot site height above the ground under each foot; foot_vxy (N, 4): foot horizontal speed;
  foot_rise (N, 4): how much the ground STEP_LOOKAHEAD ahead of each foot is higher than under it (>= 0).

  Swing clearance (after the ATEC Task-A B2 work, train/locomotion/velocity/mdp): only a *deficit* is
  penalised, against a target that grows with the rise ahead, so the robot may lift high for a stair riser but
  is not made to high-step on flat ground. A foot whose centre ends up over a higher surface than its own
  height (toe into a riser) is a stumble."""
  v = s1[:, st.V_YAW]
  w = s1[:, st.W_B]
  g = s1[:, st.GRAV]
  q = s1[:, st.Q]
  speed = cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs()
  moving = (speed > STAND_THRESHOLD).float()
  standing = 1.0 - moving
  ph = torch.remainder(t, st.GAIT_PERIOD) / st.GAIT_PERIOD
  leg_phase = torch.remainder(ph.unsqueeze(-1) + torch.tensor(GAIT_OFFSETS, device=ph.device), 1.0)
  stance = (leg_phase < STANCE_FRACTION).float()
  c = soft_contact(foot_h)
  q_target = a * action_scale + default_q
  tau = (kp * (q_target - q_abs) - kd * s1[:, st.QD]).clamp(-effort, effort)
  std = _pose_std(cmd, s1.device)
  return {
    "track_linear_velocity": torch.exp(-((cmd[:, :2] - v[:, :2]).square().sum(-1) + v[:, 2].square()) / 0.25),
    "track_angular_velocity": torch.exp(-((cmd[:, 2] - w[:, 2]).square() + w[:, :2].square().sum(-1)) / 0.5),
    "body_orientation_l2": g[:, :2].square().sum(-1),
    "pose": torch.exp(-((q / std) ** 2).mean(-1)),
    "body_ang_vel": w[:, :2].square().sum(-1),
    "joint_acc_l2": ((s1[:, st.QD] - s0[:, st.QD]) / dt).square().sum(-1),
    "joint_pos_limits": ((soft_limits[..., 0] - q_abs).clamp(min=0) + (q_abs - soft_limits[..., 1]).clamp(min=0)).sum(-1),
    "action_rate_l2": (a - a_prev).square().sum(-1),
    "joint_torques_l2": tau.square().sum(-1),
    "foot_gait": (stance * c + (1 - stance) * (1 - c)).mean(-1) * moving,
    "foot_clearance": (((CLEARANCE + foot_rise) - foot_h).clamp(min=0) * foot_vxy * (1 - c)).sum(-1) * moving,
    "forward_stall": (STALL_SPEED - v[:, 0]).clamp(min=0) * (cmd[:, 0] > 0.2).float(),
    "foot_stumble": ((st.FOOT_RADIUS - 0.008) - foot_h).clamp(min=0).sum(-1),
    "foot_slip": (c * foot_vxy.square()).sum(-1) * moving,
    "stand_still": q.square().sum(-1) * standing,
    "base_height_low": (MIN_BASE_HEIGHT - s1[:, 0]).clamp(min=0.0),
  }


def total(tm: dict[str, torch.Tensor], w: RewardWeights, dt: float) -> torch.Tensor:
  return sum(getattr(w, k) * v for k, v in tm.items()) * dt


def fall_prob(s: torch.Tensor, limit_deg: float = 70.0, soft_deg: float = 5.0) -> torch.Tensor:
  """Soft bad_orientation: tilt from the gravity z-component."""
  gz = (-s[:, 3]).clamp(-1.0 + 1e-4, 1.0 - 1e-4)
  return torch.sigmoid((torch.acos(gz) - math.radians(limit_deg)) / math.radians(soft_deg))
