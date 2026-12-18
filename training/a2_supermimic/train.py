"""SuperMimic training of an A2 velocity-tracking policy (adapted from go2-supermimic supermimic/train.py, MIT).

One loop, three phases per iteration (SuperMimic Alg. A.1):
  1. Collect: the deterministic actor plus Gaussian action noise (OU noise on a fraction of envs) steps the
     mjlab env; transitions go into a fixed-size replay buffer.
  2. Fit world model: k-step autoregressive windows (uniform + rare events + archive).
  3. Improve policy: BPTT of the imagined H-step return through the frozen world model, bootstrapped by a
     critic fit to TD(lambda) targets.
Collapse guard, actor learning-rate ramp and the rare-event archive are kept from the original.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from a2_supermimic import state as st
from a2_supermimic.buffer import ReplayBuffer, WindowArchive
from a2_supermimic.imagine import ImagineCfg, Imagination
from a2_supermimic.rewards import RewardWeights
from a2_supermimic.world_model import RunningNorm, WorldModel, mlp
from a2_supermimic import terrain as tr


@dataclass(kw_only=True)
class TrainCfg:
  terrain: bool = True
  num_envs: int = 4096
  buffer_len: int = 800
  iterations: int = 30_000
  warmup_iterations: int = 300
  action_noise: float = 0.1
  explore_frac: float = 0.25
  explore_noise: float = 0.3
  explore_theta: float = 2.0
  wm_hidden: tuple[int, ...] = (1024, 1024, 1024)
  wm_window: int = 8
  wm_batch: int = 2048
  wm_updates: int = 2
  wm_prioritized_frac: float = 0.25
  wm_archive_frac: float = 0.25
  archive_size: int = 100_000
  archive_keep_prob: float = 0.02
  lr: float = 2e-4
  actor_lr_scale: float = 1.0
  lr_final_frac: float = 0.03
  lr_decay_iterations: int = 30_000
  horizon: int = 32
  imag_batch: int = 8192
  actor_hidden: tuple[int, ...] = (512, 256, 128)
  critic_hidden: tuple[int, ...] = (512, 256, 128)
  critic_epochs: int = 5
  critic_minibatches: int = 4
  grad_clip: float = 1.0
  grad_clip_elem: float = 0.1
  compile: bool = True
  command_curriculum_iterations: int = 6_000
  """Command ranges grow from the start ranges to the deploy ranges over these iterations."""
  terrain_curriculum_iterations: int = 12_000
  actor_ramp_iterations: int = 1000
  driver_policy: str = ""
  """rsl_rl PPO checkpoint (a2_supermimic.ppo) that drives the last ``driver_frac`` of the envs while collecting,
  so the world model sees successful high-step climbs (go2-supermimic's data-driver idea). It only shapes the
  data; the trained and deployed policy is still the SuperMimic actor."""
  driver_frac: float = 0.25
  driver_fade: tuple[int, int] = (1_000_000_000, 1_000_000_000)
  """The driven fraction fades linearly to zero between these iterations."""
  continue_run: bool = False
  """With --resume: carry on the checkpoint's iteration count (schedules and curricula). Without it a resume
  warm-starts the networks and restarts the schedules from iteration 0."""
  collapse_falls: float = 3.0
  resume: str = ""
  log_interval: int = 50
  save_interval: int = 1000
  seed: int = 0
  run_name: str = "a2_supermimic"
  log_root: str = "logs/a2_supermimic"


class Actor(nn.Module):
  def __init__(self, obs_dim: int, hidden: tuple[int, ...], act_dim: int):
    super().__init__()
    self.norm = RunningNorm(obs_dim)
    self.net = mlp(obs_dim, hidden, act_dim, act=nn.ELU)

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.net(self.norm(obs))


class PPOActor(nn.Module):
  """Deterministic inference of an rsl_rl MLP actor (obs normaliser (x - mean) / (std + 0.01), ELU MLP)."""

  def __init__(self, sd: dict):
    super().__init__()
    self.register_buffer("mean", sd["obs_normalizer._mean"].clone())
    self.register_buffer("std", sd["obs_normalizer._std"].clone())
    n = len([k for k in sd if k.startswith("mlp.") and k.endswith(".weight")])
    layers = []
    for i in range(n):
      w, b = sd[f"mlp.{2 * i}.weight"], sd[f"mlp.{2 * i}.bias"]
      lin = nn.Linear(w.shape[1], w.shape[0])
      lin.weight.data, lin.bias.data = w.clone(), b.clone()
      layers.append(lin)
      if i < n - 1:
        layers.append(nn.ELU())
    self.mlp = nn.Sequential(*layers)

  @staticmethod
  def load(path: str, device) -> "PPOActor":
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return PPOActor(ck["actor_state_dict"]).to(device).eval()

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return self.mlp((obs - self.mean) / (self.std + 1e-2))


class Critic(nn.Module):
  def __init__(self, in_dim: int, hidden: tuple[int, ...]):
    super().__init__()
    self.norm = RunningNorm(in_dim)
    self.net = mlp(in_dim, hidden, 1, act=nn.ELU)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(self.norm(x))


def clip_grads(params, global_norm: float, elem: float) -> torch.Tensor:
  params = [p for p in params if p.grad is not None]
  norm = torch.nn.utils.clip_grad_norm_(params, global_norm)
  for p in params:
    p.grad.clamp_(-elem, elem)
  return norm


def lr_at(cfg: TrainCfg, it: int) -> float:
  t = min(1.0, it / cfg.lr_decay_iterations)
  return cfg.lr * (cfg.lr_final_frac + (1 - cfg.lr_final_frac) * 0.5 * (1 + math.cos(math.pi * t)))


def make_env(terrain: bool, num_envs: int, seed: int, device: str = "cuda:0", play: bool = False):
  from mjlab.envs import ManagerBasedRlEnv

  from a2_supermimic.env_cfg import a2_velocity_env_cfg

  cfg = a2_velocity_env_cfg(terrain=terrain, play=play)
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  field = None
  if terrain:
    robot = env.scene["robot"]
    field = tr.env_height_field(env, set(int(g) for g in robot.indexing.geom_ids.tolist()), half=7.0, res=0.04,
                                cache_dir="logs/a2_supermimic/cache")
  env.a2_field = field
  return env, field


class Trainer:
  def __init__(self, cfg: TrainCfg):
    from a2_supermimic.env_cfg import CMD

    self.cfg = cfg
    torch.manual_seed(cfg.seed)
    self.env, self.field = make_env(cfg.terrain, cfg.num_envs, cfg.seed)
    env = self.env
    if "terrain_levels" in env.cfg.curriculum:
      env.cfg.curriculum["terrain_levels"].params["steps"] = cfg.terrain_curriculum_iterations
    self.dev = env.device
    self.cmd_term = env.command_manager.get_term(CMD)
    self.cmd_name = CMD
    obs, _ = env.reset()
    self.obs = obs["actor"]
    assert self.obs.shape[-1] == st.OBS_DIM, self.obs.shape
    self.consts = st.robot_consts(env)
    self.ctx = st.ContextReader(env)
    self.xi = self.ctx.read()
    self.enc_bias = env.scene["robot"].data.encoder_bias.clone()

    self.wm = WorldModel(cfg.wm_hidden).to(self.dev)
    self.actor = Actor(st.OBS_DIM, cfg.actor_hidden, st.NUM_JOINTS).to(self.dev)
    self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=cfg.lr)
    self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr, betas=(0.9, 0.95))
    self.buf = ReplayBuffer(cfg.num_envs, cfg.buffer_len, st.OBS_DIM, self.dev)
    self.archive = WindowArchive(cfg.archive_size, cfg.wm_window, st.CONTEXT_DIM, self.dev)
    self.explore = torch.arange(cfg.num_envs, device=self.dev) < int(cfg.explore_frac * cfg.num_envs)
    self.ou = torch.zeros(cfg.num_envs, st.NUM_JOINTS, device=self.dev)
    weights = RewardWeights(**{n: env.cfg.rewards[n].weight for n in env.cfg.rewards})
    self.imag = Imagination(ImagineCfg(horizon=cfg.horizon, compile=cfg.compile, weights=weights), self.consts,
                            self.dev, self.field)
    self.critic = Critic(self.imag.critic_dim, cfg.critic_hidden).to(self.dev)
    self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
    self.a_prev = torch.zeros(cfg.num_envs, st.NUM_JOINTS, device=self.dev)
    self.driver = PPOActor.load(cfg.driver_policy, self.dev) if cfg.driver_policy else None
    self.env_index = torch.arange(cfg.num_envs, device=self.dev)

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    self.log_dir = Path(cfg.log_root) / f"{stamp}_{cfg.run_name}"
    self.log_dir.mkdir(parents=True, exist_ok=True)
    self.writer = SummaryWriter(str(self.log_dir))
    self.ep_stats: dict[str, list[float]] = defaultdict(list)
    self.env_steps = 0
    self.policy_start = cfg.warmup_iterations
    self.lr_scale = 1.0
    self.ramp_start = 0
    self.last_ckpt: Path | None = None
    self.collapse_strikes = 0
    self.nonfinite_steps = 0
    self.start_it = 0
    self.it = 0
    if cfg.resume:
      self.load(cfg.resume)

  def load(self, path: str) -> None:
    ck = torch.load(path, map_location=self.dev, weights_only=False)
    self.wm.load_state_dict(ck["world_model"])
    self.critic.load_state_dict(ck["critic"])
    old_dim = ck["actor"]["norm.mean"].shape[0]
    if old_dim == st.OBS_DIM:
      self.actor.load_state_dict(ck["actor"])
    else:  # new trailing inputs (the height scan): zero weights, so the warm-started actor acts exactly as before
      expand_actor_inputs(ck["actor"], self.actor, old_dim)
      print(f"actor inputs {old_dim} -> {st.OBS_DIM} (new inputs start at zero weight)", flush=True)
    for name in ("opt_wm", "opt_critic") + (("opt_actor",) if old_dim == st.OBS_DIM else ()):
      if name in ck:
        getattr(self, name).load_state_dict(ck[name])
    if self.cfg.continue_run:
      self.start_it = int(ck.get("iteration", 0))
      self.env.common_step_counter = self.start_it
    print(f"resumed from {path} (iteration {ck.get('iteration')}), starting at {self.start_it}", flush=True)

  # Curriculum on the command ranges.
  def set_command_ranges(self) -> None:
    from a2_supermimic.env_cfg import COMMAND_RANGES, COMMAND_RANGES_START

    f = min(1.0, self.it / max(1, self.cfg.command_curriculum_iterations))
    r = self.cmd_term.cfg.ranges
    for k in COMMAND_RANGES:
      lo0, hi0 = COMMAND_RANGES_START[k]
      lo1, hi1 = COMMAND_RANGES[k]
      setattr(r, k, (lo0 + f * (lo1 - lo0), hi0 + f * (hi1 - hi0)))

  def task_state(self) -> torch.Tensor:
    from a2_supermimic.env_cfg import scan_bias

    cmd = self.env.command_manager.get_command(self.cmd_name)
    t = self.env.episode_length_buf.float() * self.env.step_dt
    return torch.cat([cmd, t.unsqueeze(-1), scan_bias(self.env).unsqueeze(-1)], dim=-1)

  @torch.no_grad()
  def collect(self) -> None:
    env, cfg = self.env, self.cfg
    s = st.robot_state(env, field=self.field)
    pose = st.planar_pose(env)
    task = self.task_state()
    relief = tr.relief(pose[:, :2], pose[:, 2], self.field)
    a = self.actor(self.obs)
    dt = env.step_dt
    driven = torch.zeros(cfg.num_envs, dtype=torch.bool, device=self.dev)
    if self.driver is not None:  # the last envs follow the PPO driver (its own small noise below)
      start, end = cfg.driver_fade
      fade = min(1.0, max(0.0, (end - self.it) / max(1, end - start)))
      driven = self.env_index >= cfg.num_envs - int(fade * cfg.driver_frac * cfg.num_envs)
      a = torch.where(driven.unsqueeze(-1), self.driver(self.obs), a)
    sigma_ou = cfg.explore_noise * (2 * cfg.explore_theta) ** 0.5
    self.ou = self.ou * (1 - cfg.explore_theta * dt) + sigma_ou * dt ** 0.5 * torch.randn_like(a)
    a = a + torch.where(self.explore.unsqueeze(-1) & ~driven.unsqueeze(-1), self.ou, cfg.action_noise * torch.randn_like(a))
    self.ep_stats["Metrics/driven_frac"].append(float(driven.float().mean()))
    obs, _, term, trunc, extras = env.step(a)
    done = term | trunc
    self.ou = torch.where(done.unsqueeze(-1), torch.zeros_like(self.ou), self.ou)
    self.buf.add(s, pose, a, self.a_prev, self.obs, task, done, relief)
    keep = ~done
    if keep.any():
      s1 = st.robot_state(env, field=self.field)
      dpose = st.pose_delta(pose, st.planar_pose(env))
      self.wm.update_stats(s[keep], a[keep], self.a_prev[keep], self.xi[keep], relief[keep], s1[keep], dpose[keep])
    self.actor.norm.update(self.obs)
    self.a_prev = torch.where(done.unsqueeze(-1), torch.zeros_like(a), a)
    self.obs = obs["actor"]
    self.env_steps += env.num_envs
    d = env.scene["robot"].data
    v_err = (task[:, :2] - st.yaw_rotate_inverse(d.root_link_lin_vel_w, d.heading_w)[:, :2]).norm(dim=-1)
    self.ep_stats["Metrics/lin_vel_error"].append(float(v_err.mean()))
    self.ep_stats["Metrics/ang_vel_error"].append(float((task[:, 2] - d.root_link_ang_vel_b[:, 2]).abs().mean()))
    for k, v in extras.get("log", {}).items():
      if k.startswith(("Episode_Reward", "Episode_Termination", "Curriculum")):
        self.ep_stats[k].append(float(v))

  def _gather(self, env, idx, valid) -> dict[str, torch.Tensor]:
    b, k = self.buf, self.cfg.wm_window
    e = env.unsqueeze(-1)
    return {"s": b.s[e, idx], "pose": b.pose[e, idx], "a": b.a[e, idx[:, :k]], "a_prev": b.a_prev[e, idx[:, :k]],
            "xi": self.xi[env], "valid": valid, "relief": b.relief[e, idx[:, :k]]}

  @staticmethod
  def _contact(w) -> torch.Tensor:
    s = w["s"]
    return (st.feet_world_z(s.reshape(-1, st.STATE_DIM)) < st.FOOT_RADIUS + 0.02).reshape(s.shape[0], -1, 4).float()

  def _rarity(self, w) -> torch.Tensor:
    c = self._contact(w)
    changes = (c[:, 1:] - c[:, :-1]).abs().sum((1, 2))
    airborne = (c.sum(-1) == 0).float().sum(-1)
    return changes + airborne + (w["valid"][:, -1] < 0.5).float() * 4.0

  def _archive_worthy(self, w) -> torch.Tensor:
    s = w["s"]
    flight = (self._contact(w).sum(-1) == 0).float().sum(-1) >= 2
    hard_vz = s[:, :, st.V_YAW][..., 2].abs().amax(-1) > 0.6
    return flight | hard_vz | (w["valid"][:, -1] < 0.5)

  def _wm_batch(self) -> dict[str, torch.Tensor]:
    cfg, b = self.cfg, self.buf
    n_prio = int(cfg.wm_batch * cfg.wm_prioritized_frac)
    n_arch = int(cfg.wm_batch * cfg.wm_archive_frac) if self.archive.size > 0 else 0
    parts = [self._gather(*b.sample_windows(cfg.wm_batch - n_prio - n_arch, cfg.wm_window))]
    cand = self._gather(*b.sample_windows(4 * max(n_prio, 1), cfg.wm_window))
    score = self._rarity(cand)
    keep = self._archive_worthy(cand) & (torch.rand_like(score) < cfg.archive_keep_prob)
    self.archive.add({k: v[keep] for k, v in cand.items()})
    top = (score + 1e-3 * torch.rand_like(score)).topk(n_prio).indices
    parts.append({k: v[top] for k, v in cand.items()})
    if n_arch:
      parts.append(self.archive.sample(n_arch))
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}

  def fit_world_model(self) -> float:
    cfg, k = self.cfg, self.cfg.wm_window
    losses = []
    for _ in range(cfg.wm_updates):
      w = self._wm_batch()
      pose_tgt = torch.stack([st.pose_delta(w["pose"][:, j], w["pose"][:, j + 1]) for j in range(k)], 1)
      loss = self.wm.loss(w["s"][:, 0], w["a"], w["a_prev"], w["xi"], w["relief"].float(), w["s"][:, 1:], pose_tgt,
                          w["valid"])
      self.opt_wm.zero_grad(set_to_none=True)
      loss.backward()
      gn = clip_grads(self.wm.parameters(), cfg.grad_clip, float("inf"))
      if bool(torch.isfinite(gn)):
        self.opt_wm.step()
      else:
        self.nonfinite_steps += 1
      losses.append(loss.item())
    return sum(losses) / len(losses)

  def improve_policy(self) -> dict[str, float]:
    cfg, b = self.cfg, self.buf
    env, t = b.sample_states(cfg.imag_batch)
    seed = {"env": env, "s": b.s[env, t], "pose": b.pose[env, t], "a_prev": b.a_prev[env, t], "task": b.task[env, t],
            "xi": self.xi[env], "enc_bias": self.enc_bias[env]}
    for p in self.wm.parameters():
      p.requires_grad_(False)
    objective, data = self.imag.rollout(self.wm, self.actor, self.critic, seed)
    loss = -objective.mean()
    self.opt_actor.zero_grad(set_to_none=True)
    loss.backward()
    gnorm = clip_grads(self.actor.parameters(), cfg.grad_clip, cfg.grad_clip_elem)
    finite = bool(torch.isfinite(gnorm)) and bool(torch.isfinite(loss))
    if finite:
      self.opt_actor.step()
    else:
      self.nonfinite_steps += 1
    for p in self.wm.parameters():
      p.requires_grad_(True)
    targets = self.imag.gae_targets(self.critic, data)
    x = data["critic_in"][:, :-1].detach().reshape(-1, data["critic_in"].shape[-1])
    y = targets.reshape(-1)
    self.critic.norm.update(x)
    n = x.shape[0]
    mb = n // cfg.critic_minibatches
    c_losses = []
    for _ in range(cfg.critic_epochs):
      perm = torch.randperm(n, device=self.dev)
      for i in range(cfg.critic_minibatches):
        sel = perm[i * mb:(i + 1) * mb]
        c_loss = (self.critic(x[sel]).squeeze(-1) - y[sel]).square().mean()
        self.opt_critic.zero_grad(set_to_none=True)
        c_loss.backward()
        gn = clip_grads(self.critic.parameters(), cfg.grad_clip, float("inf"))
        if bool(torch.isfinite(gn)):
          self.opt_critic.step()
        c_losses.append(c_loss.item())
    return {"imagined_return": objective.mean().item(), "imagined_reward": data["rewards"].mean().item(),
            "imagined_survival": data["surv"][:, -1].mean().item(), "actor_grad_norm": float(gnorm),
            "critic_loss": sum(c_losses) / len(c_losses)}

  def save(self, it: int) -> Path:
    path = self.log_dir / f"model_{it}.pt"
    torch.save({"supermimic": True, "iteration": it, "cfg": asdict(self.cfg), "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(), "world_model": self.wm.state_dict(),
                "opt_wm": self.opt_wm.state_dict(), "opt_actor": self.opt_actor.state_dict(),
                "opt_critic": self.opt_critic.state_dict(), "obs_dim": st.OBS_DIM}, path)
    return path

  def run(self) -> None:
    cfg = self.cfg
    t_start = time.time()
    while self.buf.size <= cfg.wm_window + 1:
      self.collect()
    for it in range(self.start_it + 1, cfg.iterations + 1):
      self.it = it
      self.set_command_ranges()
      lr = lr_at(cfg, it) * self.lr_scale
      start = max(self.ramp_start, self.policy_start)
      ramp = min(1.0, max(0.0, it - start) / max(1, cfg.actor_ramp_iterations))
      for opt, scale in ((self.opt_wm, 1.0), (self.opt_actor, ramp * cfg.actor_lr_scale), (self.opt_critic, 1.0)):
        for g in opt.param_groups:
          g["lr"] = lr * scale
      self.collect()
      stats = {"wm_loss": self.fit_world_model()}
      if it > self.policy_start:
        stats.update(self.improve_policy())
      if it % cfg.log_interval == 0:
        elapsed = time.time() - t_start
        for k, v in stats.items():
          self.writer.add_scalar(f"train/{k}", v, it)
        line = [f"it {it}/{cfg.iterations}", f"{elapsed / 60:.1f} min", f"env_steps {self.env_steps / 1e6:.1f}M"]
        line += [f"{k} {v:.4g}" for k, v in stats.items()]
        falls = self.ep_stats.get("Episode_Termination/fell_over", [])
        falls_mean = sum(falls) / len(falls) if falls else 0.0
        for k, vals in self.ep_stats.items():
          mean = sum(vals) / len(vals)
          self.writer.add_scalar(k, mean, it)
          if k in ("Metrics/lin_vel_error", "Metrics/ang_vel_error", "Episode_Termination/fell_over",
                   "Episode_Reward/track_linear_velocity", "Episode_Reward/foot_gait"):
            line.append(f"{k.split('/')[-1]} {mean:.3g}")
        if self.nonfinite_steps:
          line.append(f"nonfinite {self.nonfinite_steps}")
        self.ep_stats.clear()
        print(" | ".join(line), flush=True)
        self._collapse_guard(falls_mean)
      if it % cfg.save_interval == 0 or it == cfg.iterations:
        if self.collapse_strikes == 0:
          self.last_ckpt = self.save(it)
          print(f"saved {self.last_ckpt}", flush=True)

  def _collapse_guard(self, falls: float) -> None:
    if self.it <= self.policy_start or falls <= self.cfg.collapse_falls:
      self.collapse_strikes = 0
      return
    self.collapse_strikes += 1
    if self.collapse_strikes >= 2 and self.last_ckpt is not None:
      ck = torch.load(self.last_ckpt, map_location=self.dev, weights_only=False)
      self.actor.load_state_dict(ck["actor"])
      self.critic.load_state_dict(ck["critic"])
      self.lr_scale *= 0.5
      self.collapse_strikes = 0
      self.ramp_start = self.it
      self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=self.cfg.lr, betas=(0.9, 0.95))
      self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.lr)
      print(f"collapse guard: {falls:.1f} falls, rolled back to {self.last_ckpt}, lr scale {self.lr_scale:.3g}",
            flush=True)


@torch.no_grad()
def expand_actor_inputs(old: dict, actor: Actor, old_dim: int) -> None:
  """Warm-start an actor whose observation gained trailing terms: old inputs keep weights and normaliser
  statistics; new inputs get zero weight and neutral statistics (re-estimated as data comes in)."""
  sd = actor.state_dict()
  for k, v in old.items():
    if k in sd and sd[k].shape == v.shape:
      sd[k] = v.clone()
  sd["net.0.weight"].zero_()
  sd["net.0.weight"][:, :old_dim] = old["net.0.weight"]
  sd["norm.mean"][:old_dim], sd["norm.var"][:old_dim] = old["norm.mean"], old["norm.var"]
  sd["norm.mean"][old_dim:], sd["norm.var"][old_dim:] = 0.35, 0.02
  actor.load_state_dict(sd)


def export_onnx(ckpt_path: str, out_path: str) -> None:
  """Actor -> ONNX: input 'obs' (1, obs_dim: 47 deploy values [+ 77 height scan]), output 'actions' (1, 12)."""
  ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  cfg = ck["cfg"]
  obs_dim = ck["actor"]["norm.mean"].shape[0]
  actor = Actor(obs_dim, tuple(cfg["actor_hidden"]), st.NUM_JOINTS)
  actor.load_state_dict(ck["actor"])
  actor.eval()
  torch.onnx.export(actor, torch.zeros(1, obs_dim), out_path, input_names=["obs"], output_names=["actions"],
                    opset_version=17, dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}})
  import os

  import onnx

  model = onnx.load(out_path)  # pulls in external weights if the exporter wrote them separately
  onnx.save(model, out_path, save_as_external_data=False)  # Unitree's deploy code loads one self-contained file
  if os.path.exists(out_path + ".data"):
    os.remove(out_path + ".data")


def main() -> None:
  ap = argparse.ArgumentParser()
  for name, val in asdict(TrainCfg()).items():
    flag = f"--{name.replace('_', '-')}"
    if isinstance(val, tuple):
      ap.add_argument(flag, type=int, nargs="+", default=list(val))
    elif isinstance(val, bool):
      ap.add_argument(flag, type=lambda x: x.lower() in ("1", "true"), default=val)
    else:
      ap.add_argument(flag, type=type(val), default=val)
  args = vars(ap.parse_args())
  cfg = TrainCfg(**{k: tuple(v) if isinstance(v, list) else v for k, v in args.items()})
  torch.set_float32_matmul_precision("high")
  Trainer(cfg).run()


if __name__ == "__main__":
  main()
