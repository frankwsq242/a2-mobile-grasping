"""Imagined rollouts through the world model for A2 velocity tracking (SuperMimic Eq. 2-3).

Structure from go2-supermimic (supermimic/imagine.py, MIT): the actor acts on observations rebuilt exactly as
in the env, the frozen world model predicts the next state and planar motion, rewards are the same smooth
terms as the env (rewards.py), the fall termination is a probability (soft survival weight), and the H-step
return is bootstrapped by a critic fit to TD(lambda) targets. The task state is exact in imagination: the
command is held (it is resampled every 3-8 s, the horizon is 0.64 s) and the clock advances by dt.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from a2_supermimic import rewards as rw
from a2_supermimic import state as st
from a2_supermimic import terrain as tr


@dataclass(kw_only=True)
class ImagineCfg:
  horizon: int = 32
  gamma: float = 0.99
  lam: float = 0.95
  dt: float = 0.02
  sensor_grad: bool = True
  """Back-propagate through the world model's ground scan (how moving changes the terrain under the robot)."""
  weights: rw.RewardWeights = None  # type: ignore[assignment]
  compile: bool = False

  def __post_init__(self):
    if self.weights is None:
      self.weights = rw.RewardWeights()


# critic: state, command, phase, context, ground scan (privileged: training only)
CRITIC_DIM = st.STATE_DIM + st.CMD_DIM + 2 + st.CONTEXT_DIM + tr.SCAN_POINTS


class Imagination:
  def __init__(self, cfg: ImagineCfg, consts: st.RobotConsts, device: str, field: tr.HeightField | None = None):
    self.cfg = cfg
    self.c = consts
    self.field = field
    self.device = device
    self.critic_dim = CRITIC_DIM
    self._step_fn = torch.compile(self._step, dynamic=False) if cfg.compile else self._step

  def relief(self, pose, grad: bool) -> torch.Tensor:
    return tr.relief(pose[:, :2], pose[:, 2], self.field, grad=grad)

  def critic_input(self, s, pose, cmd, t, xi) -> torch.Tensor:
    scan = s[:, st.Z] + self.relief(pose, grad=False)
    return torch.cat([s, cmd, st.phase_obs(t, cmd), xi, scan], dim=-1)

  def _feet(self, s, pose):
    """World foot positions (N, 4, 3) and their heights above the ground under each foot (N, 4)."""
    g_base = tr.ground(pose[:, :2], self.field)
    feet = st.limb_points_world(s, pose, g_base)["feet"]
    return feet, feet[..., 2] - tr.ground(feet[..., :2], self.field)

  def actor_scan(self, s, pose, scan_bias) -> torch.Tensor:
    """The actor's height scan in imagination: exact ground + the same offset / dropout / noise as the env.
    Differentiable in the pose (cfg.sensor_grad): moving changes what the robot sees ahead."""
    base_h = s[:, st.Z]
    return st.corrupt_scan(base_h + self.relief(pose, self.cfg.sensor_grad), base_h, scan_bias)

  def _step(self, s, pose, a_prev, cmd, t, xi, enc_bias, scan_bias, k, actor, wm):
    cfg = self.cfg
    crit_in = self.critic_input(s, pose, cmd, t, xi)
    obs = st.obs_frame(s, a_prev, cmd, t, enc_bias, noise=True, scan=self.actor_scan(s, pose, scan_bias))
    a = actor(obs)
    s_next, dpose = wm(s, a, a_prev, xi, self.relief(pose, cfg.sensor_grad))
    pose_next = st.apply_pose_delta(pose, dpose)
    t_next = t + cfg.dt
    feet0, _ = self._feet(s, pose)
    feet1, foot_h = self._feet(s_next, pose_next)
    foot_vxy = ((feet1[..., :2] - feet0[..., :2]) / cfg.dt).norm(dim=-1)
    rise = tr.foot_rise(feet1[..., :2], pose_next[:, 2], self.field, rw.STEP_LOOKAHEAD)
    tm = rw.terms(s0=s, s1=s_next, a=a, a_prev=a_prev, cmd=cmd, t=t_next, foot_h=foot_h, foot_vxy=foot_vxy,
                  foot_rise=rise,
                  q_abs=s_next[:, st.Q] + k["default_q"], default_q=k["default_q"], soft_limits=k["soft_limits"],
                  kp=self.c.kp, kd=self.c.kd, effort=self.c.effort, action_scale=k["action_scale"], dt=cfg.dt)
    r = rw.total(tm, cfg.weights, cfg.dt)
    d = rw.fall_prob(s_next)
    r = r + cfg.weights.terminated * d * cfg.dt
    return s_next, pose_next, a, t_next, r, d, crit_in

  def rollout(self, wm, actor, critic, seed: dict):
    cfg = self.cfg
    B = seed["s"].shape[0]
    env_ids = seed["env"]
    s, pose, a_prev = seed["s"], seed["pose"], seed["a_prev"]
    cmd, t = seed["task"][:, : st.CMD_DIM], seed["task"][:, st.CMD_DIM]
    scan_bias = seed["task"][:, st.CMD_DIM + 1]
    xi, enc_bias = seed["xi"], seed["enc_bias"]
    k = {"default_q": self.c.default_q[env_ids], "action_scale": self.c.action_scale[env_ids],
         "soft_limits": self.c.soft_limits[env_ids]}
    surv = torch.ones(B, device=self.device)
    ret = torch.zeros(B, device=self.device)
    disc = 1.0
    rewards, survs, crit_in = [], [], []
    for _ in range(cfg.horizon):
      survs.append(surv)
      s, pose, a_prev, t, r, d, x = self._step_fn(s, pose, a_prev, cmd, t, xi, enc_bias, scan_bias, k, actor, wm)
      crit_in.append(x)
      ret = ret + disc * surv * r
      rewards.append(r)
      surv = surv * (1.0 - d)
      disc *= cfg.gamma
    x_H = self.critic_input(s, pose, cmd, t, xi)
    v_H = critic(x_H).squeeze(-1)
    objective = ret + disc * surv * v_H
    return objective, {"rewards": torch.stack(rewards, 1), "surv": torch.stack(survs + [surv], 1),
                       "critic_in": torch.stack(crit_in + [x_H], 1)}

  @torch.no_grad()
  def gae_targets(self, critic, data) -> torch.Tensor:
    cfg = self.cfg
    r = data["rewards"].detach()
    surv = data["surv"].detach()
    v = critic(data["critic_in"].detach()).squeeze(-1)
    H = r.shape[1]
    targets = torch.zeros_like(r)
    nxt = v[:, H]
    for t in reversed(range(H)):
      cont = surv[:, t + 1] / surv[:, t].clamp(min=1e-6)
      nxt = r[:, t] + cfg.gamma * cont * ((1 - cfg.lam) * v[:, t + 1] + cfg.lam * nxt)
      targets[:, t] = nxt
    return targets
