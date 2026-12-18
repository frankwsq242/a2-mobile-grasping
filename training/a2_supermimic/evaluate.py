"""Measure a checkpoint in mjlab under fixed commands: forward speed reached, tracking error, falls, per terrain row.

  PYTHONPATH=. python -m a2_supermimic.evaluate --checkpoint model.pt --vx 0.8 --terrain true --seconds 10
"""

from __future__ import annotations

import argparse

import torch

from a2_supermimic import state as st
from a2_supermimic import terrain as tr
from a2_supermimic.train import Actor, PPOActor, make_env


def make_v2_env(num_envs: int, seed: int, arm: bool = False):
  """The PPO recipe-v2 task (stairs to 22 cm, clean scan), every terrain row open, no curriculum, no pushes."""
  from mjlab.envs import ManagerBasedRlEnv

  from a2_supermimic.ppo import ppo_env_cfg

  cfg = ppo_env_cfg(play=True, recipe="v2", arm=arm)
  cfg.curriculum = {}
  cfg.scene.terrain.max_init_terrain_level = None
  if arm:  # the arm keeps moving during the evaluation, as in training
    from mjlab.managers.event_manager import EventTermCfg

    from a2_supermimic.env_cfg import arm_random_pose
    cfg.events["arm_pose"] = EventTermCfg(func=arm_random_pose, mode="interval", interval_range_s=(1.0, 4.0))
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  robot = env.scene["robot"]
  env.a2_field = tr.env_height_field(env, set(int(g) for g in robot.indexing.geom_ids.tolist()), half=7.0, res=0.04,
                                     cache_dir="logs/a2_supermimic/cache")
  return env, env.a2_field


@torch.no_grad()
def evaluate(checkpoint: str, vx: float, vy: float, wz: float, terrain: bool, seconds: float, num_envs: int,
             recipe: str = "v1", arm: bool = False) -> dict:
  if recipe == "v2":
    env, field = make_v2_env(num_envs, seed=1, arm=arm)
    terrain = True
  else:
    env, field = make_env(terrain, num_envs, seed=1, play=False)
  term = env.command_manager.get_term("twist")
  term.cfg.ranges.lin_vel_x = (vx, vx)
  term.cfg.ranges.lin_vel_y = (vy, vy)
  term.cfg.ranges.ang_vel_z = (wz, wz)
  term.cfg.rel_standing_envs = 0.0
  term.cfg.resampling_time_range = (1e6, 1e6)
  if terrain:  # open every row: the progress curriculum then spreads resets over all of them
    env.common_step_counter = 10 ** 9
  ck = torch.load(checkpoint, map_location=env.device, weights_only=False)
  if "student" in ck:  # blind history student (distill.py)
    from a2_supermimic.distill import StudentPolicy

    actor = StudentPolicy.load(checkpoint, num_envs, env.device)
    actor.env = env
  elif "actor_state_dict" in ck:  # rsl_rl PPO checkpoint
    actor = PPOActor(ck["actor_state_dict"]).to(env.device).eval()
  else:
    actor = Actor(ck["actor"]["norm.mean"].shape[0], tuple(ck["cfg"]["actor_hidden"]), st.NUM_JOINTS).to(env.device)
    actor.load_state_dict(ck["actor"])
  env.cfg.observations["actor"].enable_corruption = False
  obs, _ = env.reset()
  obs = obs["actor"]
  steps = int(seconds / env.step_dt)
  vxs, vys, wzs, falls = [], [], [], torch.zeros(num_envs, device=env.device)
  z0 = env.scene["robot"].data.root_link_pos_w[:, 2].clone()
  swing_max = torch.zeros(num_envs, device=env.device)
  for i in range(steps):
    obs, _, term_, trunc, _ = env.step(actor(obs))
    obs = obs["actor"]
    falls += term_.float()
    d = env.scene["robot"].data
    if i > steps // 3:
      v_yaw = st.yaw_rotate_inverse(d.root_link_lin_vel_w, d.heading_w)
      vxs.append(v_yaw[:, 0])
      vys.append(v_yaw[:, 1])
      wzs.append(d.root_link_ang_vel_w[:, 2])
    feet = st.limb_positions_w(env.scene["robot"])["feet"]
    foot_h = feet[..., 2] - __import__("a2_supermimic.terrain", fromlist=["ground"]).ground(feet[..., :2], field)
    swing_max = torch.maximum(swing_max, foot_h.max(-1).values)
  v = torch.stack(vxs).mean(0)
  dz = env.scene["robot"].data.root_link_pos_w[:, 2] - z0
  out = {"cmd": [vx, vy, wz], "mean_vx": float(v.mean()), "mean_vy": float(torch.stack(vys).mean()),
         "mean_wz": float(torch.stack(wzs).mean()), "falls_per_env": float(falls.mean())}
  if terrain:
    t = env.scene.terrain
    rows, cols = t.terrain_origins.shape[:2]
    lv, ty = t.terrain_levels, t.terrain_types
    # curriculum terrains: one column per sub-terrain, in definition order (the proportion only weights spawning)
    col_name = list(t.cfg.terrain_generator.sub_terrains)
    # pyramid "stairs": the robot starts on the raised centre and walks DOWN; "stairs_inv": starts in the pit, walks UP
    rename = {"stairs": "stairs(down)", "stairs_inv": "stairs_inv(up)"}
    table = {}
    for c in range(cols):
      for r in range(rows):
        m = (lv == r) & (ty == c)
        if m.any():
          table.setdefault(rename.get(col_name[c], col_name[c]) + f"#c{c}", []).append(
            (r, round(float(v[m].mean()), 2), round(float(dz[m].mean()), 2), round(float(swing_max[m].mean()), 3)))
    gen = t.cfg.terrain_generator
    out["stair_height_by_row"] = [round(gen.sub_terrains["stairs_inv"].step_height_range[0] + r / max(rows - 1, 1) * (
      gen.sub_terrains["stairs_inv"].step_height_range[1] - gen.sub_terrains["stairs_inv"].step_height_range[0]), 3)
                                  for r in range(rows)]
    out["by_terrain: (row, vx, base_dz, max_foot_h)"] = table
  return out


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--vx", type=float, default=0.8)
  ap.add_argument("--vy", type=float, default=0.0)
  ap.add_argument("--wz", type=float, default=0.0)
  ap.add_argument("--terrain", type=lambda x: x.lower() in ("1", "true"), default=False)
  ap.add_argument("--seconds", type=float, default=10.0)
  ap.add_argument("--num-envs", type=int, default=256)
  ap.add_argument("--recipe", choices=("v1", "v2"), default="v1", help="v2: the PPO recipe-v2 task (stairs to 22 cm)")
  ap.add_argument("--arm", action="store_true", help="v2 task with the arm (robot.ARM: AIRBOT Play + G2) on the back, moving")
  a = ap.parse_args()
  print("EVAL", evaluate(a.checkpoint, a.vx, a.vy, a.wz, a.terrain, a.seconds, a.num_envs, a.recipe, a.arm), flush=True)


if __name__ == "__main__":
  main()
