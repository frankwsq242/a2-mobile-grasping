"""PPO on the same A2 task (rsl_rl via mjlab): a policy that can climb high steps, used as a data driver for
SuperMimic (and as a teacher / baseline).

Why: on hard terrain the SuperMimic world model rarely sees successful high-step climbs, so imagination gives
no useful gradient there (go2-supermimic needed a separate PPO terrain policy for the same reason). PPO learns
from real simulator returns, so it can find the high step on its own; its rollouts then teach the world model.

Same env, rewards, terrain and actor observation (124: 47 deploy values + 77-point height scan) as SuperMimic.
Differences: full command range from the start, a per-env terrain curriculum (promote / demote by distance
walked, mjlab's terrain_levels_vel), mild random pushes, and an asymmetric critic (+ base linear velocity and a
clean height scan).

Recipe v2 (after the ATEC Task-A B2 policy, which climbed 22 cm stairs blind): no phase-clock gait reward
(swing timing is left to the policy, rewarded by air time on touchdown), a linear forward-progress reward and a
stronger stall penalty, heavier velocity tracking, stairs up to 22 cm with more of them going up, mostly forward
commands, and a clean height scan for the actor (it is a teacher; only the blind student is deployed).

  PYTHONPATH=. python -m a2_supermimic.ppo --num-envs 2048 --iterations 8000 --recipe v2 --run-name a2_ppo_v2
"""

from __future__ import annotations

import argparse
import copy
import math
from dataclasses import asdict, fields, replace
from datetime import datetime
from pathlib import Path

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlVecEnvWrapper
from mjlab.tasks.velocity import mdp as vel_mdp

from a2_supermimic import terrain as tr
from a2_supermimic.env_cfg import CMD, COMMAND_RANGES, a2_velocity_env_cfg, height_scan
from a2_supermimic import state as st
from a2_supermimic.nav_command import MixedVelocityCommandCfg, actuator_delay_ramp, terrain_levels_progress

# recipe v2
V2_COMMAND_RANGES = {"lin_vel_x": (0.3, 1.0), "lin_vel_y": (-0.2, 0.2), "ang_vel_z": (-0.5, 0.5)}
V2_WEIGHTS = {"track_linear_velocity": 3.0, "track_angular_velocity": 1.5, "foot_gait": 0.0, "forward_stall": -2.0}
V2_STAIR_HEIGHT = (0.05, 0.22)
V2_PROPORTIONS = {"flat": 0.05, "stairs": 0.20, "stairs_inv": 0.30, "boxes": 0.10, "rough": 0.15, "slope": 0.10,
                  "slope_inv": 0.10}
# recipe nav (v5): v2 plus the commands a navigation stack sends: stand still, creep, back off a little,
# side-step and turn on the spot (v2 only knew 0.3-1.0 m/s forward). Same observations: the deploy contract holds.
NAV_COMMAND_RANGES = {"lin_vel_x": (-0.3, 1.0), "lin_vel_y": (-0.3, 0.3), "ang_vel_z": (-1.0, 1.0)}
NAV_STANDING = 0.15  # share of envs told to stand still

# recipe v6: v2's forward commands for 60 % of each resample (stairs), the nav ranges for 40 %, a curriculum that
# measures progress along the command (nav_command.py), and a random leg-actuator delay of 0-30 ms (HIL: v4
# degrades from ~15 ms round trip and falls at 40 ms, docs/hil.md). Same observations as v2.
V6_NAV_SHARE = 0.4
V6_MAX_LAG = 6  # physics steps of 5 ms
V6_LAG_HOLD = 0.99  # keep the lag ~0.5 s before redrawing it
# recipe v7a / v7b: v6 in two stages. v6 learned the new nav skills (back off, side-step, fast turns) with the full
# delay from the first iteration; v7a learns them without delay until stable, v7b then adds the delay, growing the
# maximum lag linearly from 0 to V6_MAX_LAG over V7_RAMP_STEPS env steps (1000 PPO iterations of 24 steps).
V7_RAMP_STEPS = 24_000
# recipe v6c: v6 plus a narrow linear-velocity tracking term for the nav commands only. The shared kernel
# exp(-err^2 / 0.25) still pays 70 % for standing still on a 0.3 m/s back-off or side-step command, so v5 / v6b
# barely learned them; with std 0.2 standing still pays 10 %.
V6C_NAV_STD = 0.2
V6C_NAV_WEIGHT = 2.0
# recipe v6d: v6c with friction on the legs and body. Unitree's FULL_COLLISION gives every collision geom but the
# feet condim 1 (frictionless): a shin that touches a stair edge slides over it, so the policy never learned that it
# catches. In Isaac (PhysX, every shape has friction) v6c then stalls at the first riser of a flight of stairs when
# the commands come late (docs/hil.md). On the robot the shins have friction too.
LEG_FRICTION_RANGE = (0.2, 1.0)
LEG_GEOMS = (r"^[FR][LR]_(thigh|calf)[0-9]_collision$", r"^base[0-9]_collision$")

AIR_TIME_TARGET = 0.3  # [s] swing shorter than this is penalised on touchdown, longer rewarded (capped)
AIR_TIME_CAP = 0.5


def base_lin_vel_yaw(env) -> torch.Tensor:
  d = env.scene["robot"].data
  return st.yaw_rotate_inverse(d.root_link_lin_vel_w, d.heading_w)


def clean_height_scan(env) -> torch.Tensor:
  field = getattr(env, "a2_field", None)
  d = env.scene["robot"].data
  base_h = (d.root_link_pos_w[:, 2] - tr.ground(d.root_link_pos_w[:, :2], field)).unsqueeze(-1)
  return base_h + tr.relief(d.root_link_pos_w[:, :2], d.heading_w, field)


def forward_progress(env, command_name: str) -> torch.Tensor:
  """Forward speed in the yaw frame, linear (not a kernel), from 0 up to the commanded speed, when told to go
  forward: any progress pays, so the gradient does not vanish while stuck in front of a riser."""
  cmd = env.command_manager.get_command(command_name)
  vx = base_lin_vel_yaw(env)[:, 0]
  return torch.minimum(vx.clamp(min=0.0), cmd[:, 0].clamp(min=0.0)) * (cmd[:, 0] > 0.2).float()


def track_nav_velocity_fine(env, command_name: str, std: float) -> torch.Tensor:
  """exp(-|v_xy - cmd_xy|^2 / std^2) for envs on a moving nav command (MixedVelocityCommand), else 0."""
  term = env.command_manager.get_term(command_name)
  cmd = term.command[:, :2]
  v = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
  on = term.is_nav_env & ~term.is_standing_env & (cmd.norm(dim=-1) > 0.05)
  return torch.exp(-((v - cmd) ** 2).sum(-1) / std ** 2) * on.float()


def feet_air_time_touchdown(env, sensor_name: str, command_name: str) -> torch.Tensor:
  """On each touchdown, (air time - AIR_TIME_TARGET), air time capped at AIR_TIME_CAP (Isaac Lab style)."""
  sensor = env.scene[sensor_name]
  first = sensor.compute_first_contact(env.step_dt).float()
  air = sensor.data.last_air_time.clamp(max=AIR_TIME_CAP)
  cmd = env.command_manager.get_command(command_name)
  moving = (cmd[:, :2].norm(dim=-1) + cmd[:, 2].abs() > 0.1).float()
  return ((air - AIR_TIME_TARGET) * first).sum(-1) * moving


def apply_recipe_v2(cfg) -> None:
  r = cfg.commands[CMD].ranges
  for k, v in V2_COMMAND_RANGES.items():
    setattr(r, k, v)
  for name, w in V2_WEIGHTS.items():
    cfg.rewards[name].weight = w
  cfg.rewards["forward_progress"] = RewardTermCfg(func=forward_progress, weight=0.75, params={"command_name": CMD})
  cfg.rewards["feet_air_time"] = RewardTermCfg(func=feet_air_time_touchdown, weight=0.2,
                                               params={"sensor_name": "feet_ground_contact", "command_name": CMD})
  gen = copy.deepcopy(cfg.scene.terrain.terrain_generator)
  for name, sub in gen.sub_terrains.items():
    sub.proportion = V2_PROPORTIONS[name]
    if name in ("stairs", "stairs_inv"):
      sub.step_height_range = V2_STAIR_HEIGHT
  cfg.scene.terrain.terrain_generator = gen
  actor = cfg.observations["actor"]
  actor.terms["height_scan"] = ObservationTermCfg(func=clean_height_scan)


def apply_recipe_nav(cfg) -> None:
  apply_recipe_v2(cfg)
  r = cfg.commands[CMD].ranges
  for k, v in NAV_COMMAND_RANGES.items():
    setattr(r, k, v)
  cfg.commands[CMD].rel_standing_envs = NAV_STANDING


def apply_recipe_v6(cfg, delay: bool = True) -> None:
  from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

  apply_recipe_v2(cfg)
  old = cfg.commands[CMD]
  cfg.commands[CMD] = MixedVelocityCommandCfg(
    **{f.name: getattr(old, f.name) for f in fields(old)}, rel_nav_envs=V6_NAV_SHARE,
    nav_ranges=UniformVelocityCommandCfg.Ranges(heading=None, **NAV_COMMAND_RANGES))
  if not delay:
    return
  ent = cfg.scene.entities["robot"]
  ent.articulation = replace(ent.articulation, actuators=tuple(
    replace(a, delay_min_lag=0, delay_max_lag=V6_MAX_LAG, delay_hold_prob=V6_LAG_HOLD)
    if any("arm_" not in e for e in a.target_names_expr) else a for a in ent.articulation.actuators))


def apply_leg_friction(cfg) -> None:
  """Legs and body collide with friction (condim 3, own priority so their friction counts), randomised per env."""
  from mjlab.envs import mdp as envs_mdp
  from mjlab.managers.scene_entity_config import SceneEntityCfg

  ent = cfg.scene.entities["robot"]
  foot = "^[FR][LR]_foot_collision$"
  ent.collisions = tuple(replace(c, condim={foot: 3, ".*_collision": 3}, priority={".*": 1},
                                 friction={foot: (0.6,), ".*_collision": (0.6,)}) for c in ent.collisions)
  cfg.events["leg_friction"] = EventTermCfg(mode="startup", func=envs_mdp.dr.geom_friction, params={
    "asset_cfg": SceneEntityCfg("robot", geom_names=LEG_GEOMS), "operation": "abs", "ranges": LEG_FRICTION_RANGE,
    "shared_random": True})


def ppo_env_cfg(play: bool = False, recipe: str = "v1", arm: bool = False):
  cfg = a2_velocity_env_cfg(terrain=True, play=play, arm=arm)
  r = cfg.commands[CMD].ranges
  for k, v in COMMAND_RANGES.items():
    setattr(r, k, v)
  if recipe == "v2":
    apply_recipe_v2(cfg)
  elif recipe == "nav":
    apply_recipe_nav(cfg)
  elif recipe in ("v6", "v7b"):
    apply_recipe_v6(cfg)
  elif recipe in ("v6c", "v6d"):
    apply_recipe_v6(cfg)
    cfg.rewards["track_nav_fine"] = RewardTermCfg(func=track_nav_velocity_fine, weight=V6C_NAV_WEIGHT,
                                                  params={"command_name": CMD, "std": V6C_NAV_STD})
    if recipe == "v6d":
      apply_leg_friction(cfg)
  elif recipe == "v7a":
    apply_recipe_v6(cfg, delay=False)
  actor = cfg.observations["actor"]
  critic_terms = dict(actor.terms)
  critic_terms["height_scan"] = ObservationTermCfg(func=clean_height_scan)
  critic_terms["base_lin_vel"] = ObservationTermCfg(func=base_lin_vel_yaw)
  cfg.observations["critic"] = ObservationGroupCfg(terms=critic_terms, concatenate_terms=True,
                                                   enable_corruption=False, history_length=1)
  levels = terrain_levels_progress if recipe in ("v6", "v6c", "v6d", "v7a", "v7b") else vel_mdp.terrain_levels_vel
  cfg.curriculum = {"terrain_levels": CurriculumTermCfg(func=levels, params={"command_name": CMD})}
  if recipe == "v7b":
    cfg.curriculum["delay_ramp"] = CurriculumTermCfg(func=actuator_delay_ramp,
                                                     params={"max_lag": V6_MAX_LAG, "ramp_steps": V7_RAMP_STEPS})
  cfg.scene.terrain.max_init_terrain_level = 1
  if not play:
    cfg.events["push_robot"] = EventTermCfg(func=vel_mdp.push_by_setting_velocity, mode="interval",
                                            interval_range_s=(8.0, 12.0),
                                            params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}})
  return cfg


def make_ppo_env(num_envs: int, seed: int, device: str = "cuda:0", play: bool = False, recipe: str = "v1",
                 arm: bool = False):
  cfg = ppo_env_cfg(play=play, recipe=recipe, arm=arm)
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  robot = env.scene["robot"]
  env.a2_field = tr.env_height_field(env, set(int(g) for g in robot.indexing.geom_ids.tolist()), half=7.0, res=0.04,
                                     cache_dir="logs/a2_supermimic/cache")
  return env


def runner_cfg(iterations: int, run_name: str) -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
                        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.01,
                                   num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
                                   gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0),
    experiment_name="a2_ppo", run_name=run_name, logger="tensorboard", save_interval=250,
    num_steps_per_env=24, max_iterations=iterations,
  )


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--num-envs", type=int, default=4096)
  ap.add_argument("--iterations", type=int, default=6000)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--run-name", default="a2_ppo")
  ap.add_argument("--resume", default="")
  ap.add_argument("--recipe", choices=("v1", "v2", "nav", "v6", "v6c", "v6d", "v7a", "v7b"), default="v2")
  ap.add_argument("--arm", action="store_true", help="the arm (robot.ARM: AIRBOT Play + G2) on the back, random arm poses and payloads")
  a = ap.parse_args()
  torch.set_float32_matmul_precision("high")
  env = make_ppo_env(a.num_envs, a.seed, recipe=a.recipe, arm=a.arm)
  rcfg = runner_cfg(a.iterations, a.run_name)
  rcfg.seed = a.seed
  log_dir = Path("logs/a2_ppo") / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{a.run_name}"
  runner = MjlabOnPolicyRunner(RslRlVecEnvWrapper(env), asdict(rcfg), str(log_dir), "cuda:0")
  if a.resume:
    runner.load(a.resume)
  runner.learn(num_learning_iterations=a.iterations, init_at_random_ep_len=True)


if __name__ == "__main__":
  main()
