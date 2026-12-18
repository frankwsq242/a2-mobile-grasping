"""Record a checkpoint walking on chosen terrain tiles of the PPO recipe-v2 task (mjlab offscreen render).

One robot per clip, put on (terrain, row) and given a constant forward command; the clips are joined into one MP4.

  MUJOCO_GL=egl PYTHONPATH=. python -m a2_supermimic.video --checkpoint model.pt --out stairs.mp4 \
      --tiles stairs_inv:2 stairs_inv:3 stairs_inv:4 stairs:3
"""

from __future__ import annotations

import argparse

import imageio
import torch

from a2_supermimic import terrain as tr
from a2_supermimic.train import PPOActor


@torch.no_grad()
def record(checkpoint: str, out: str, tiles: list[str], vx: float, seconds: float, arm: bool = False) -> None:
  from mjlab.envs import ManagerBasedRlEnv

  from a2_supermimic.ppo import ppo_env_cfg

  cfg = ppo_env_cfg(play=True, recipe="v2", arm=arm)
  if arm:
    from mjlab.managers.event_manager import EventTermCfg

    from a2_supermimic.env_cfg import arm_random_pose
    cfg.events["arm_pose"] = EventTermCfg(func=arm_random_pose, mode="interval", interval_range_s=(1.0, 4.0))
  cfg.curriculum = {}
  cfg.scene.num_envs = 1
  cfg.seed = 3
  cfg.viewer.width, cfg.viewer.height = 960, 544
  cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = 3.5, -40.0, 90.0
  cfg.viewer.max_extra_envs = 0
  r = cfg.commands["twist"]
  r.ranges.lin_vel_x, r.ranges.lin_vel_y, r.ranges.ang_vel_z = (vx, vx), (0.0, 0.0), (0.0, 0.0)
  r.rel_standing_envs = 0.0
  r.resampling_time_range = (1e6, 1e6)
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0", render_mode="rgb_array")
  robot = env.scene["robot"]
  env.a2_field = tr.env_height_field(env, set(int(g) for g in robot.indexing.geom_ids.tolist()), half=7.0, res=0.04,
                                     cache_dir="logs/a2_supermimic/cache")
  ck = torch.load(checkpoint, map_location=env.device, weights_only=False)
  if "student" in ck:  # blind history student (distill.py)
    from a2_supermimic.distill import StudentPolicy

    actor = StudentPolicy.load(checkpoint, 1, env.device)
    actor.env = env
  else:
    actor = PPOActor(ck["actor_state_dict"]).to(env.device).eval()
  names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains)
  t = env.scene.terrain
  frames = []
  for tile in tiles:
    name, row = tile.split(":")
    t.terrain_levels[0], t.terrain_types[0] = int(row), names.index(name)
    t.env_origins[0] = t.terrain_origins[int(row), names.index(name)]
    obs, _ = env.reset()
    for _ in range(int(seconds / env.step_dt)):
      obs, *_ = env.step(actor(obs["actor"]))
      frames.append(env.render())
  imageio.mimsave(out, frames[::2], fps=round(0.5 / env.step_dt))
  print("VIDEO", out, len(frames[::2]), "frames", flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--out", default="a2_v2.mp4")
  ap.add_argument("--tiles", nargs="+", default=["stairs_inv:2", "stairs_inv:3", "stairs_inv:4", "stairs:3"],
                  help="terrain:row, rows 0-4 = easy to hard")
  ap.add_argument("--vx", type=float, default=0.6)
  ap.add_argument("--seconds", type=float, default=8.0)
  ap.add_argument("--arm", action="store_true", help="the arm (robot.ARM: AIRBOT Play + G2) on the back, moving")
  a = ap.parse_args()
  record(a.checkpoint, a.out, a.tiles, a.vx, a.seconds, a.arm)


if __name__ == "__main__":
  main()
