"""A2 velocity-tracking environment in mjlab (rough terrain or flat), shaped for SuperMimic.

Built on mjlab's velocity task, changed to Unitree's A2 deploy interface: the actor sees exactly the 47
deploy.yaml observations (history 1, blind, no linear velocity), the command is (vx, vy, wz) without heading
control, and the env rewards are the same smooth terms imagination trains on (rewards.py; the env copies are
logged). A deterministic world model cannot represent random pushes, so there are none (SuperMimic, App. A);
friction, encoder bias and base COM offset are randomised and fed to the world model as context.
"""

from __future__ import annotations

import math

import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import CurriculumTermCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as vel_mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from a2_supermimic import rewards as rw
from a2_supermimic import state as st
from a2_supermimic.robot import ACTION_SCALE, ARM, ARM_JOINTS, BASE_BODY, FOOT_GEOM_NAMES, LEG_JOINT_EXPR, get_a2_robot_cfg
from a2_supermimic.terrain import a2_terrain, foot_rise, ground, relief

CMD = "twist"
COMMAND_RANGES = {"lin_vel_x": (-1.0, 2.0), "lin_vel_y": (-1.0, 1.0), "ang_vel_z": (-1.0, 1.0)}  # deploy.yaml
COMMAND_RANGES_START = {"lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)}


# -- observation -------------------------------------------------------------------------------------
def gait_phase(env, command_name: str) -> torch.Tensor:
  t = env.episode_length_buf.float() * env.step_dt
  return st.phase_obs(t, env.command_manager.get_command(command_name))


def scan_bias(env) -> torch.Tensor:
  """Per-env, per-episode height-scan offset (resampled when an episode starts)."""
  b = getattr(env, "_a2_scan_bias", None)
  if b is None:
    b = env._a2_scan_bias = (torch.rand(env.num_envs, device=env.device) * 2 - 1) * st.SCAN_BIAS
  new = env.episode_length_buf == 0
  if new.any():
    b[new] = (torch.rand(int(new.sum()), device=env.device) * 2 - 1) * st.SCAN_BIAS
  return b


def height_scan(env) -> torch.Tensor:
  """Base height above the ground at each scan point (77), with the elevation-map offset and dropouts."""
  field = getattr(env, "a2_field", None)
  d = env.scene["robot"].data
  base_h = (d.root_link_pos_w[:, 2] - ground(d.root_link_pos_w[:, :2], field)).unsqueeze(-1)
  scan = base_h + relief(d.root_link_pos_w[:, :2], d.heading_w, field)
  return st.corrupt_scan(scan, base_h, scan_bias(env))


# -- rewards (logged; imagination trains on the same formulas) ------------------------------------
def _terms(env) -> dict[str, torch.Tensor]:
  cache = getattr(env, "_a2_reward_cache", None)
  if cache is not None and cache[0] == env.common_step_counter:
    return cache[1]
  field = getattr(env, "a2_field", None)
  robot = env.scene["robot"]
  d = robot.data
  s1 = st.robot_state(env, field)
  s0 = getattr(env, "_a2_prev_state", None)
  if s0 is None or s0.shape != s1.shape:
    s0 = s1
  sites = st.limb_positions_w(robot)["feet"]
  foot_h = sites[..., 2] - ground(sites[..., :2], field)
  if not hasattr(env, "_a2_feet"):
    env._a2_feet, _ = robot.find_sites(st.FOOT_SITES, preserve_order=True)
  foot_vxy = d.site_lin_vel_w[:, env._a2_feet, :2].norm(dim=-1)
  rise = foot_rise(sites[..., :2], d.heading_w, field, rw.STEP_LOOKAHEAD)
  consts = getattr(env, "_a2_consts", None) or st.robot_consts(env)
  env._a2_consts = consts
  act = env.action_manager
  tm = rw.terms(s0=s0, s1=s1, a=act.action, a_prev=act.prev_action, cmd=env.command_manager.get_command(CMD),
                t=env.episode_length_buf.float() * env.step_dt, foot_h=foot_h, foot_vxy=foot_vxy, foot_rise=rise,
                q_abs=d.joint_pos[:, :st.NUM_JOINTS],
                default_q=consts.default_q, soft_limits=consts.soft_limits, kp=consts.kp, kd=consts.kd,
                effort=consts.effort, action_scale=consts.action_scale, dt=env.step_dt)
  env._a2_prev_state = s1.detach()
  env._a2_reward_cache = (env.common_step_counter, tm)
  return tm


def _reward_fn(name: str):
  def fn(env) -> torch.Tensor:
    return _terms(env)[name]
  fn.__name__ = name
  return fn


# -- curriculum ---------------------------------------------------------------------------------------
def terrain_levels_by_progress(env, env_ids: torch.Tensor, steps: int) -> dict[str, torch.Tensor]:
  """Row k of R opens once k / R of ``steps`` env steps have passed; each reset picks an open row."""
  terrain = env.scene.terrain
  if terrain is None or terrain.terrain_origins is None:
    return {}
  rows = terrain.terrain_origins.shape[0]
  top = min(rows - 1, int(min(1.0, env.common_step_counter / max(1, steps)) * rows))
  levels = torch.randint(0, top + 1, (len(env_ids),), device=env_ids.device)
  terrain.terrain_levels[env_ids] = levels
  terrain.env_origins[env_ids] = terrain.terrain_origins[levels, terrain.terrain_types[env_ids]]
  return {"max_level": torch.tensor(float(top))}


# -- arm on the back: random poses and payloads, so the leg policy learns to carry a moving arm ---------
# working poses, zero = folded on the back for both arms; AIRBOT's joints 2 and 3 turn the other way than PiPER's
# (same end-effector positions with their signs flipped, checked in make_a2_airbot.py's model)
ARM_POSE_RANGES = {
  "piper": ((-1.5, 1.5), (0.0, 2.2), (-2.4, 0.0), (-1.2, 1.2), (-1.0, 1.0), (-1.5, 1.5), (0.0, 0.035), (-0.035, 0.0)),
  "airbot": ((-1.5, 1.5), (-2.2, 0.0), (0.0, 2.4), (-1.2, 1.2), (-1.0, 1.0), (-1.5, 1.5), (0.0, 0.0366), (0.0, 0.0366)),
}
ARM_POSE_RANGE = ARM_POSE_RANGES[ARM]
ARM_STOW_PROB = 0.3


def arm_random_pose(env, env_ids: torch.Tensor) -> None:
  """New PD targets for the arm joints of env_ids: a random pose in ARM_POSE_RANGE, or the stowed pose (zeros)."""
  if env_ids is None or len(env_ids) == 0:
    return
  robot = env.scene["robot"]
  ids = getattr(env, "_a2_arm_ids", None)
  if ids is None:
    ids = env._a2_arm_ids = torch.tensor(robot.find_joints(ARM_JOINTS, preserve_order=True)[0], device=env.device)
  lo = torch.tensor([r[0] for r in ARM_POSE_RANGE], device=env.device)
  hi = torch.tensor([r[1] for r in ARM_POSE_RANGE], device=env.device)
  q = lo + (hi - lo) * torch.rand(len(env_ids), len(ARM_JOINTS), device=env.device)
  q[torch.rand(len(env_ids), device=env.device) < ARM_STOW_PROB] = 0.0
  robot.set_joint_position_target(q, joint_ids=ids, env_ids=env_ids)


def a2_velocity_env_cfg(terrain: bool = True, play: bool = False, arm: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_velocity_env_cfg()
  cfg.sim.mujoco.ccd_iterations = 500 if terrain else 50
  cfg.sim.contact_sensor_maxmatch = 500 if terrain else 64
  cfg.sim.njmax = 300
  cfg.sim.nconmax = None
  cfg.scene.entities = {"robot": get_a2_robot_cfg(arm)}
  if terrain:
    cfg.scene.terrain = a2_terrain()
  else:
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
  cfg.scene.sensors = (ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=FOOT_GEOM_NAMES, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"), reduce="netforce", num_slots=1, track_air_time=True,
  ),)

  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = ACTION_SCALE
  action.actuator_names = LEG_JOINT_EXPR  # the policy drives the 12 leg joints only
  legs = SceneEntityCfg("robot", joint_names=LEG_JOINT_EXPR)

  cfg.commands = {CMD: UniformVelocityCommandCfg(
    entity_name="robot", resampling_time_range=(3.0, 8.0), rel_standing_envs=0.1, heading_command=False,
    debug_vis=False, ranges=UniformVelocityCommandCfg.Ranges(heading=None, **COMMAND_RANGES_START))}

  noise = (lambda w: Unoise(n_min=-w, n_max=w))
  cfg.observations = {"actor": ObservationGroupCfg(terms={
    "base_ang_vel": ObservationTermCfg(func=vel_mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"},
                                       noise=noise(st.OBS_NOISE["base_ang_vel"])),
    "projected_gravity": ObservationTermCfg(func=vel_mdp.projected_gravity, noise=noise(st.OBS_NOISE["projected_gravity"])),
    "command": ObservationTermCfg(func=vel_mdp.generated_commands, params={"command_name": CMD}),
    "phase": ObservationTermCfg(func=gait_phase, params={"command_name": CMD}),
    "joint_pos": ObservationTermCfg(func=vel_mdp.joint_pos_rel, params={"biased": True, "asset_cfg": legs},
                                    noise=noise(st.OBS_NOISE["joint_pos"])),
    "joint_vel": ObservationTermCfg(func=vel_mdp.joint_vel_rel, params={"asset_cfg": legs},
                                    noise=noise(st.OBS_NOISE["joint_vel"])),
    "actions": ObservationTermCfg(func=vel_mdp.last_action),
    "height_scan": ObservationTermCfg(func=height_scan, noise=noise(st.OBS_NOISE["height_scan"])),
  }, concatenate_terms=True, enable_corruption=not play, history_length=1)}

  w = rw.RewardWeights()
  cfg.rewards = {name: RewardTermCfg(func=_reward_fn(name), weight=getattr(w, name))
                 for name in rw.WEIGHT_NAMES if name != "terminated"}
  cfg.rewards["terminated"] = RewardTermCfg(func=envs_mdp.is_terminated, weight=w.terminated)

  cfg.events = {k: v for k, v in cfg.events.items() if k in ("reset_base", "reset_robot_joints", "encoder_bias", "base_com")}
  cfg.events["base_com"].params["asset_cfg"] = SceneEntityCfg("robot", body_names=(BASE_BODY,))
  cfg.events["encoder_bias"].params["asset_cfg"] = legs
  if arm:  # decoupled: the policy never sees the arm, it feels its mass, its motion and what it holds
    cfg.events["arm_pose_reset"] = EventTermCfg(func=arm_random_pose, mode="reset")
    if not play:
      cfg.events["arm_pose"] = EventTermCfg(func=arm_random_pose, mode="interval", interval_range_s=(1.0, 4.0))
      cfg.events["arm_payload"] = EventTermCfg(mode="startup", func=envs_mdp.dr.body_mass, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=("arm_link6",)), "operation": "add",
        "ranges": (0.0, 1.5)})  # an object in the gripper
      cfg.events["back_payload"] = EventTermCfg(mode="startup", func=envs_mdp.dr.body_mass, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(BASE_BODY,)), "operation": "add",
        "ranges": (0.0, 3.0)})  # storage box with collected waste, cables, computer
  cfg.events["foot_friction"] = EventTermCfg(mode="startup", func=envs_mdp.dr.geom_friction, params={
    "asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOM_NAMES), "operation": "abs", "ranges": (0.3, 1.6),
    "shared_random": True})

  cfg.terminations = {
    "time_out": TerminationTermCfg(func=vel_mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(func=vel_mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}),
  }
  cfg.curriculum = {}
  if terrain:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(func=terrain_levels_by_progress, params={"steps": 12_000})
  cfg.viewer.body_name = BASE_BODY
  if play:
    cfg.episode_length_s = int(1e9)
  return cfg
