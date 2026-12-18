"""Blind student (v3) distilled from a PPO teacher that sees the height scan (DAgger in mjlab).

The student is what goes on the robot: no height scan, only the 47 deploy observations of the last HISTORY frames
(oldest first, 5 x 47 = 235), so it can tell from the recent motion of its legs that a foot hit a riser. The
teacher is a PPO recipe-v2 checkpoint (47 deploy values + clean 77-point scan). Both see the same noisy deploy
observations; the student acts (after a short teacher-led start), the teacher labels every visited state, and the
student regresses onto the teacher's action (DAgger, Ross et al. 2011). The env is the PPO v2 task with its
terrain curriculum driven by the student's own walking.

  PYTHONPATH=. python -m a2_supermimic.distill --teacher model_7999.pt --num-envs 1024 --iterations 3000

Deploy contract of the exported ONNX: input 'obs_history' (1, 235) = the deploy.yaml observation vector of the
last 5 control steps, oldest first; at start-up (and after a reset) every slot holds the current frame. Output
'actions' (1, 12), scaled by 0.25 around the default pose, as for the velocity v0 policy.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from a2_supermimic import state as st
from a2_supermimic.train import PPOActor
from a2_supermimic.world_model import RunningNorm

HISTORY = 5
DEPLOY = st.DEPLOY_OBS_DIM  # 47: the first 47 values of the actor observation


class Student(nn.Module):
  def __init__(self, in_dim: int = HISTORY * DEPLOY, hidden: tuple[int, ...] = (512, 256, 128)):
    super().__init__()
    self.norm = RunningNorm(in_dim)
    layers, d = [], in_dim
    for h in hidden:
      layers += [nn.Linear(d, h), nn.ELU()]
      d = h
    layers.append(nn.Linear(d, st.NUM_JOINTS))
    self.mlp = nn.Sequential(*layers)

  def forward(self, hist: torch.Tensor) -> torch.Tensor:
    return self.mlp(self.norm(hist))


class History:
  """Rolling stack of the last n deploy frames per env, oldest first; a new episode fills every slot."""

  def __init__(self, num_envs: int, device, n: int = HISTORY):
    self.n = n
    self.buf = torch.zeros(num_envs, n, DEPLOY, device=device)
    self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)

  def push(self, obs: torch.Tensor, new_episode: torch.Tensor | None = None) -> torch.Tensor:
    frame = obs[:, :DEPLOY]
    if new_episode is not None:
      self.fresh |= new_episode
    self.buf = torch.roll(self.buf, -1, dims=1)
    self.buf[:, -1] = frame
    if self.fresh.any():
      self.buf[self.fresh] = frame[self.fresh].unsqueeze(1).expand(-1, self.n, -1)
      self.fresh[:] = False
    return self.buf.reshape(len(frame), -1)


class StudentPolicy:
  """Callable on the env's actor observation (as evaluate.py / video.py use): keeps the history itself.

  A student with a terrain hint (hints.py) computes it from self.env; the mode comes from A2_HINT_MODE
  (clean / train / masked / wrong, default clean)."""

  def __init__(self, student: Student, num_envs: int, device, hint: str = "none", history: int = HISTORY):
    import os

    self.student, self.hist = student, History(num_envs, device, history)
    self.env = None
    self.hint = None
    if hint != "none":
      from a2_supermimic.hints import TerrainHint
      self.hint = TerrainHint(hint, num_envs, device, mode=os.environ.get("A2_HINT_MODE", "clean"))

  def __call__(self, obs: torch.Tensor) -> torch.Tensor:
    new = None if self.env is None else self.env.episode_length_buf == 0
    x = self.hist.push(obs, new)
    if self.hint is not None:
      if new is not None:
        self.hint.reset(new)
      x = torch.cat([x, self.hint(self.env)], 1)
    return self.student(x)

  @staticmethod
  def load(path: str, num_envs: int, device) -> "StudentPolicy":
    from a2_supermimic.hints import DIMS

    ck = torch.load(path, map_location=device, weights_only=False)
    hint, n = ck.get("hint", "none"), ck.get("history", HISTORY)
    s = Student(in_dim=n * DEPLOY + DIMS[hint], hidden=tuple(ck["hidden"])).to(device)
    s.load_state_dict(ck["student"])
    return StudentPolicy(s.eval(), num_envs, device, hint, n)


def export_onnx(ckpt_path: str, out_path: str) -> None:
  from a2_supermimic.hints import DIMS

  ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  hint, n = ck.get("hint", "none"), ck.get("history", HISTORY)
  s = Student(in_dim=n * DEPLOY + DIMS[hint], hidden=tuple(ck["hidden"]))
  s.load_state_dict(ck["student"])
  s.eval()
  # blind: 'obs_history' (1, n * 47); with a hint: 'obs' = the n * 47 history values, then the hint (hints.py)
  torch.onnx.export(s, torch.zeros(1, n * DEPLOY + DIMS[hint]), out_path,
                    input_names=["obs_history" if hint == "none" else "obs"],
                    output_names=["actions"], opset_version=17,
                    dynamic_axes={"obs_history" if hint == "none" else "obs": {0: "batch"}, "actions": {0: "batch"}})
  import os

  import onnx

  onnx.save(onnx.load(out_path), out_path, save_as_external_data=False)
  if os.path.exists(out_path + ".data"):
    os.remove(out_path + ".data")


def distill(a) -> None:
  from a2_supermimic.ppo import make_ppo_env

  torch.manual_seed(a.seed)
  env = make_ppo_env(a.num_envs, a.seed, recipe=a.recipe, arm=a.arm)
  dev = env.device
  teacher = PPOActor.load(a.teacher, dev)
  from a2_supermimic.hints import DIMS, TerrainHint
  hinter = TerrainHint(a.hint, a.num_envs, dev, mode="train", seed=a.seed) if a.hint != "none" else None
  student = Student(in_dim=a.history * DEPLOY + DIMS[a.hint], hidden=tuple(a.hidden)).to(dev)
  opt = torch.optim.Adam(student.mlp.parameters(), lr=a.lr)
  hist = History(a.num_envs, dev, a.history)
  log_dir = Path("logs/a2_distill") / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{a.run_name}"
  log_dir.mkdir(parents=True, exist_ok=True)
  writer = SummaryWriter(str(log_dir))
  t_names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains)
  obs, _ = env.reset()
  obs = obs["actor"]
  h = hist.push(obs)
  if hinter is not None:
    h = torch.cat([h, hinter(env)], 1)
  ep_len, ep_lens, falls_n, done_n = torch.zeros(a.num_envs, device=dev), [], 0.0, 0.0
  t0 = time.time()
  for it in range(a.iterations):
    beta = max(0.0, 1.0 - it / max(1, a.teacher_iters))  # chance that the teacher's action is executed
    H, A_t = [], []
    err = 0.0
    for _ in range(a.steps_per_iter):
      with torch.no_grad():
        a_t = teacher(obs)
        a_s = student(h)
        use_t = (torch.rand(a.num_envs, 1, device=dev) < beta).float()
        act = use_t * a_t + (1 - use_t) * a_s
      H.append(h)
      A_t.append(a_t)
      student.norm.update(h)
      cmd = env.command_manager.get_command("twist")
      nxt, _, term, trunc, _ = env.step(act)
      d = env.scene["robot"].data
      err += float((st.yaw_rotate_inverse(d.root_link_lin_vel_w, d.heading_w)[:, :2] - cmd[:, :2]).norm(dim=-1).mean())
      done = term | trunc
      ep_len += 1
      if done.any():
        ep_lens += ep_len[done].tolist()
        ep_len[done] = 0
        falls_n += float(term.sum())
        done_n += float(done.sum())
      obs = nxt["actor"]
      h = hist.push(obs, done)
      if hinter is not None:
        hinter.reset(done)
        h = torch.cat([h, hinter(env)], 1)
    H, A_t = torch.cat(H), torch.cat(A_t)
    losses = []
    for _ in range(a.epochs):
      perm = torch.randperm(len(H), device=dev)
      for idx in perm.split(len(H) // a.mini_batches):
        loss = (student(H[idx]) - A_t[idx]).square().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(student.mlp.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
    lv = env.scene.terrain.terrain_levels.float()
    ty = env.scene.terrain.terrain_types
    writer.add_scalar("distill/loss", sum(losses) / len(losses), it)
    writer.add_scalar("distill/beta", beta, it)
    writer.add_scalar("distill/vel_error_xy", err / a.steps_per_iter, it)
    writer.add_scalar("curriculum/terrain_level_mean", float(lv.mean()), it)
    for k, n in enumerate(t_names):
      if (ty == k).any():
        writer.add_scalar(f"curriculum/{n}", float(lv[ty == k].mean()), it)
    if it % a.log_every == 0 or it == a.iterations - 1:
      fall_rate = falls_n / max(1.0, done_n)
      mean_len = sum(ep_lens[-500:]) / max(1, len(ep_lens[-500:]))
      writer.add_scalar("episode/fall_fraction", fall_rate, it)
      writer.add_scalar("episode/length", mean_len, it)
      stairs_up = float(lv[ty == t_names.index("stairs_inv")].mean())
      print(f"it {it}/{a.iterations} loss {sum(losses) / len(losses):.4f} beta {beta:.2f} "
            f"vel_err {err / a.steps_per_iter:.3f} fall_frac {fall_rate:.3f} ep_len {mean_len:.0f} "
            f"level {float(lv.mean()):.2f} stairs_up {stairs_up:.2f} {time.time() - t0:.0f}s", flush=True)
      falls_n, done_n = 0.0, 0.0
    if (it + 1) % a.save_every == 0 or it == a.iterations - 1:
      torch.save({"student": student.state_dict(), "hidden": list(a.hidden), "history": a.history,
                  "teacher": a.teacher, "iteration": it, "hint": a.hint}, log_dir / f"student_{it}.pt")
  last = log_dir / f"student_{a.iterations - 1}.pt"
  export_onnx(str(last), str(log_dir / f"policy_{a.run_name}.onnx"))
  print("DONE", last, flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--teacher", required=True)
  ap.add_argument("--num-envs", type=int, default=1024)
  ap.add_argument("--iterations", type=int, default=3000)
  ap.add_argument("--steps-per-iter", type=int, default=24)
  ap.add_argument("--teacher-iters", type=int, default=300, help="teacher-led start: beta 1 -> 0 over these iterations")
  ap.add_argument("--epochs", type=int, default=4)
  ap.add_argument("--mini-batches", type=int, default=4)
  ap.add_argument("--lr", type=float, default=5e-4)
  ap.add_argument("--hidden", type=int, nargs="+", default=[512, 256, 128])
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--log-every", type=int, default=50)
  ap.add_argument("--save-every", type=int, default=250)
  ap.add_argument("--run-name", default="a2_v3")
  ap.add_argument("--arm", action="store_true", help="the arm (robot.ARM: AIRBOT Play + G2) on the back, random arm poses and payloads")
  ap.add_argument("--recipe", choices=("v2", "nav", "v6", "v6c", "v6d", "v6e"), default="v2", help="task the student is distilled on")
  ap.add_argument("--history", type=int, default=HISTORY, help="deploy frames the student sees (50 Hz)")
  ap.add_argument("--hint", choices=("none", "profile", "stairs"), default="none",
                  help="terrain hint with a confidence (hints.py) as extra student input")
  distill(ap.parse_args())


if __name__ == "__main__":
  main()
