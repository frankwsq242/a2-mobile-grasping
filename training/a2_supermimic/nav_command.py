"""Mixed velocity commands and a turning-aware terrain curriculum (recipe v6).

v5 (recipe nav) sampled every command from the wide navigation ranges and kept mjlab's distance curriculum:
robots told to turn on the spot, back off or stand never get far from the spawn point, so the curriculum
demoted them, the terrain level fell from 2.2 to 0.55 and stair climbing regressed. Two fixes:

- ``MixedVelocityCommand``: a share ``rel_nav_envs`` of each resample draws from ``nav_ranges`` (back off,
  side-step, turn on the spot); the rest keep the v2 forward ranges that teach stairs.
- ``terrain_levels_progress``: promote as before (walked off the tile); demote with mjlab's rule (net distance
  from the spawn point below half of what was asked for), but count only the time spent on forward (v2)
  commands: turning, backing off or standing as told is no longer a failure.

v6 measured progress as the body velocity along the body-frame command, integrated: a robot walking in a circle
scores full progress without leaving the spawn point, so it was never demoted, the level inflated to 2.7, the
policy got stuck on terrain it could not climb and learned to circle (yaw tracking error 0.93 vs 0.36 in v5,
no climbing above 9 cm in the evaluation). v6b uses the net world displacement instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand

MIN_EXPECTED = 1.0  # m: below this the episode asked for too little motion to judge


class MixedVelocityCommand(UniformVelocityCommand):
  cfg: "MixedVelocityCommandCfg"

  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    self.is_nav_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    self.expected = torch.zeros(self.num_envs, device=self.device)  # m the forward commands asked for

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    r = torch.empty(len(env_ids), device=self.device)
    nav = r.uniform_(0.0, 1.0) < self.cfg.rel_nav_envs
    self.is_nav_env[env_ids] = nav
    ids = env_ids[nav]
    if len(ids) > 0:
      n = self.cfg.nav_ranges
      r2 = torch.empty(len(ids), device=self.device)
      self.vel_command_b[ids, 0] = r2.uniform_(*n.lin_vel_x)
      self.vel_command_b[ids, 1] = r2.uniform_(*n.lin_vel_y)
      self.vel_command_b[ids, 2] = r2.uniform_(*n.ang_vel_z)
      self.vel_command_w[ids] = self.vel_command_b[ids]
      self.is_forward_env[ids] = False

  def _update_metrics(self) -> None:
    super()._update_metrics()
    speed = self.vel_command_b[:, :2].norm(dim=-1)
    counts = ((speed > 0.1) & ~self.is_standing_env & ~self.is_nav_env).float() * self._env.step_dt
    self.expected += speed * counts

  def reset(self, env_ids):
    extras = super().reset(env_ids)
    self.expected[env_ids] = 0.0
    return extras


@dataclass(kw_only=True)
class MixedVelocityCommandCfg(UniformVelocityCommandCfg):
  nav_ranges: UniformVelocityCommandCfg.Ranges
  rel_nav_envs: float = 0.4

  def build(self, env) -> MixedVelocityCommand:
    return MixedVelocityCommand(self, env)


def terrain_levels_progress(env, env_ids: torch.Tensor, command_name: str) -> dict[str, torch.Tensor]:
  """mjlab's terrain_levels_vel with a demotion rule that tolerates turning, backing off and standing."""
  terrain = env.scene.terrain
  term = env.command_manager.get_term(command_name)
  robot = env.scene["robot"]
  distance = torch.norm(robot.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
  move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
  exp = term.expected[env_ids]
  move_down = (exp > MIN_EXPECTED) & (distance < 0.5 * exp) & ~move_up
  if env.common_step_counter == 0:  # first reset: robots still at their spawn poses
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)
  terrain.update_env_origins(env_ids, move_up, move_down)
  levels = terrain.terrain_levels.float()
  return {"mean": levels.mean(), "max": levels.max(), "nav_share": term.is_nav_env.float().mean()}


def actuator_delay_ramp(env, env_ids: torch.Tensor, max_lag: int, ramp_steps: int) -> dict[str, torch.Tensor]:
  """Grow the actuator delay buffers' maximum lag linearly from 0 to ``max_lag`` over ``ramp_steps`` env steps.

  The buffers are built for ``max_lag`` (the actuator cfg); only the sampling bound moves, lags already drawn
  stay until their next redraw."""
  lag = min(max_lag, int(max_lag * env.common_step_counter / ramp_steps))
  for g in env.scene["robot"]._builtin_group._delayed_groups:
    if g.delay_buffer is not None:
      g.delay_buffer.max_lag = max(g.delay_buffer.min_lag, lag)
  return {"max_lag": torch.tensor(float(lag))}
