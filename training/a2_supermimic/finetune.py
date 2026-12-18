"""RL fine-tuning of a blind DAgger student (distill.py) with PPO: blind actor, privileged critic.

Why: the distilled student copies a teacher that sees the stairs, so it never learns what a blind walker must do at a
riser it cannot see (feel the toe catch, lift higher, try again). In Isaac it stalls at the first riser in about
1 of 5 runs while the teacher climbs every time (docs/hil.md). PPO on the env's own rewards lets the student find
that recovery itself.

  actor  = the student (n deploy frames, oldest first; same network and checkpoint format as distill.py, so
           evaluate.py, export_onnx and the deploy contract are unchanged), Gaussian with a learnable std
  critic = warm-started from the teacher's rsl_rl critic (deploy obs + clean scan + base velocity)
  loss   = PPO clip + value loss + a DAgger term to the teacher's action that decays to 0 over --bc-iters

  PYTHONPATH=. python -m a2_supermimic.finetune --student student_4999.pt --teacher teacher_v6c.pt --recipe v6d --arm
"""

from __future__ import annotations

import argparse
import math
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from a2_supermimic import state as st
from a2_supermimic.distill import DEPLOY, History, Student, export_onnx
from a2_supermimic.train import PPOActor


def finetune(a) -> None:
  from a2_supermimic.ppo import make_ppo_env

  torch.manual_seed(a.seed)
  torch.set_float32_matmul_precision("high")
  env = make_ppo_env(a.num_envs, a.seed, recipe=a.recipe, arm=a.arm)
  dev, N = env.device, a.num_envs
  ck = torch.load(a.student, map_location=dev, weights_only=False)
  assert ck.get("hint", "none") == "none", "blind students only"
  n_hist, hidden = ck.get("history", 5), tuple(ck["hidden"])
  student = Student(in_dim=n_hist * DEPLOY, hidden=hidden).to(dev)
  student.load_state_dict(ck["student"])  # its RunningNorm stays frozen: the deploy input scaling is kept
  log_std = nn.Parameter(torch.full((st.NUM_JOINTS,), math.log(a.init_std), device=dev))
  tck = torch.load(a.teacher, map_location="cpu", weights_only=False)
  teacher = PPOActor(tck["actor_state_dict"]).to(dev).eval()
  critic = PPOActor(tck["critic_state_dict"]).to(dev).train()  # same layout: normaliser + ELU MLP -> 1
  opt_a = torch.optim.Adam(list(student.mlp.parameters()) + [log_std], lr=a.lr)
  opt_c = torch.optim.Adam(critic.mlp.parameters(), lr=a.critic_lr)
  hist = History(N, dev, n_hist)

  log_dir = Path("logs/a2_finetune") / f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{a.run_name}"
  log_dir.mkdir(parents=True, exist_ok=True)
  writer = SummaryWriter(str(log_dir))
  t_names = list(env.scene.terrain.cfg.terrain_generator.sub_terrains)
  i_up = t_names.index("stairs_inv")

  obs, _ = env.reset()
  h = hist.push(obs["actor"])
  o_t, o_c = obs["actor"], obs["critic"]
  ep_len, ep_ret = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
  lens, rets, falls_n, done_n = [], [], 0.0, 0.0
  T = a.steps_per_iter
  t0 = time.time()

  def save(it: int) -> Path:
    p = log_dir / f"student_{it}.pt"
    torch.save({"student": student.state_dict(), "hidden": list(hidden), "history": n_hist, "hint": "none",
                "teacher": a.teacher, "init": a.student, "iteration": it, "log_std": log_std.detach().cpu(),
                "critic": critic.state_dict()}, p)
    return p

  for it in range(a.iterations):
    Hs, Cs, As, LPs, Vs, Rs, Ds, TAs = [], [], [], [], [], [], [], []
    with torch.no_grad():
      for _ in range(T):
        mu = student(h)
        std = log_std.exp()
        act = mu + std * torch.randn_like(mu)
        lp = (-0.5 * ((act - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        v = critic(o_c).squeeze(-1)
        Hs.append(h); Cs.append(o_c); As.append(act); LPs.append(lp); Vs.append(v); TAs.append(teacher(o_t))
        nxt, rew, term, trunc, _ = env.step(act)
        rew = rew + a.gamma * v * trunc.float()  # bootstrap time-outs (rsl_rl style)
        done = term | trunc
        Rs.append(rew); Ds.append(done.float())
        ep_len += 1
        ep_ret += rew
        if done.any():
          lens += ep_len[done].tolist(); rets += ep_ret[done].tolist()
          ep_len[done] = 0; ep_ret[done] = 0
          falls_n += float(term.sum()); done_n += float(done.sum())
        o_t, o_c = nxt["actor"], nxt["critic"]
        h = hist.push(o_t, done)
      last_v = critic(o_c).squeeze(-1)
      # GAE
      adv = torch.zeros(T, N, device=dev)
      gae = torch.zeros(N, device=dev)
      for t in reversed(range(T)):
        nv = last_v if t == T - 1 else Vs[t + 1]
        nd = 1.0 - Ds[t]
        delta = Rs[t] + a.gamma * nv * nd - Vs[t]
        gae = delta + a.gamma * a.lam * nd * gae
        adv[t] = gae
      V = torch.stack(Vs)
      ret = (adv + V).reshape(-1)
      adv = adv.reshape(-1)
      adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    H, C, A, LP, TA = (torch.cat(x) for x in (Hs, Cs, As, LPs, TAs))
    V = V.reshape(-1)
    bc = a.bc_coef * max(0.0, 1.0 - it / max(1, a.bc_iters))
    train_actor = it >= a.critic_warmup
    stats = {"pg": 0.0, "vf": 0.0, "bc": 0.0, "kl": 0.0, "clip": 0.0}
    nb = 0
    for _ in range(a.epochs):
      perm = torch.randperm(len(H), device=dev)
      kl_stop = False
      for idx in perm.split(len(H) // a.mini_batches):
        v = critic(C[idx]).squeeze(-1)
        v_clip = V[idx] + (v - V[idx]).clamp(-0.2, 0.2)
        vf = torch.max((v - ret[idx]) ** 2, (v_clip - ret[idx]) ** 2).mean()
        opt_c.zero_grad()
        vf.backward()
        nn.utils.clip_grad_norm_(critic.mlp.parameters(), 1.0)
        opt_c.step()
        stats["vf"] += float(vf)
        nb += 1
        if not train_actor:
          continue
        mu = student(H[idx])
        std = log_std.exp()
        lp = (-0.5 * ((A[idx] - mu) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        ratio = (lp - LP[idx]).exp()
        s1, s2 = ratio * adv[idx], ratio.clamp(1 - a.clip, 1 + a.clip) * adv[idx]
        pg = -torch.min(s1, s2).mean()
        bcl = (mu - TA[idx]).square().mean()
        loss = pg + bc * bcl
        opt_a.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(student.mlp.parameters()) + [log_std], 1.0)
        opt_a.step()
        with torch.no_grad():
          log_std.clamp_(math.log(a.min_std), math.log(a.init_std * 1.5))
          kl = float((LP[idx] - lp).mean())
        stats["pg"] += float(pg); stats["bc"] += float(bcl); stats["kl"] += kl
        stats["clip"] += float(((ratio - 1).abs() > a.clip).float().mean())
        if kl > a.max_kl:
          kl_stop = True
          break
      if kl_stop:
        break
    lv = env.scene.terrain.terrain_levels.float()
    ty = env.scene.terrain.terrain_types
    for k, val in stats.items():
      writer.add_scalar(f"ft/{k}", val / max(1, nb), it)
    writer.add_scalar("ft/std", float(log_std.exp().mean()), it)
    writer.add_scalar("curriculum/terrain_level_mean", float(lv.mean()), it)
    writer.add_scalar("curriculum/stairs_up", float(lv[ty == i_up].mean()), it)
    if it % a.log_every == 0 or it == a.iterations - 1:
      fall = falls_n / max(1.0, done_n)
      ml = sum(lens[-500:]) / max(1, len(lens[-500:]))
      mr = sum(rets[-500:]) / max(1, len(rets[-500:]))
      writer.add_scalar("episode/fall_fraction", fall, it)
      writer.add_scalar("episode/length", ml, it)
      writer.add_scalar("episode/return", mr, it)
      print(f"it {it}/{a.iterations} ret {mr:.2f} len {ml:.0f} fall {fall:.3f} level {float(lv.mean()):.2f} "
            f"stairs_up {float(lv[ty == i_up].mean()):.2f} std {float(log_std.exp().mean()):.3f} "
            f"vf {stats['vf'] / max(1, nb):.4f} kl {stats['kl'] / max(1, nb):.4f} bc {bc:.3f} "
            f"{'actor' if train_actor else 'critic-only'} {time.time() - t0:.0f}s", flush=True)
      falls_n, done_n = 0.0, 0.0
      lens, rets = lens[-500:], rets[-500:]
    if (it + 1) % a.save_every == 0 or it == a.iterations - 1:
      save(it)
  last = log_dir / f"student_{a.iterations - 1}.pt"
  export_onnx(str(last), str(log_dir / f"policy_{a.run_name}.onnx"))
  print("DONE", last, flush=True)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--student", required=True, help="distill.py checkpoint to start from")
  ap.add_argument("--teacher", required=True, help="rsl_rl teacher checkpoint (critic warm start + DAgger term)")
  ap.add_argument("--num-envs", type=int, default=2048)
  ap.add_argument("--iterations", type=int, default=3000)
  ap.add_argument("--steps-per-iter", type=int, default=24)
  ap.add_argument("--epochs", type=int, default=5)
  ap.add_argument("--mini-batches", type=int, default=4)
  ap.add_argument("--lr", type=float, default=1e-4)
  ap.add_argument("--critic-lr", type=float, default=5e-4)
  ap.add_argument("--critic-warmup", type=int, default=50, help="iterations that train only the critic")
  ap.add_argument("--init-std", type=float, default=0.3)
  ap.add_argument("--min-std", type=float, default=0.05)
  ap.add_argument("--clip", type=float, default=0.2)
  ap.add_argument("--max-kl", type=float, default=0.03, help="stop the epoch loop when the minibatch KL exceeds it")
  ap.add_argument("--gamma", type=float, default=0.99)
  ap.add_argument("--lam", type=float, default=0.95)
  ap.add_argument("--bc-coef", type=float, default=1.0)
  ap.add_argument("--bc-iters", type=int, default=1000, help="the DAgger term decays linearly to 0 over these")
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--log-every", type=int, default=25)
  ap.add_argument("--save-every", type=int, default=250)
  ap.add_argument("--run-name", default="a2_ft")
  ap.add_argument("--arm", action="store_true")
  ap.add_argument("--recipe", choices=("v2", "v6", "v6c", "v6d"), default="v6d")
  finetune(ap.parse_args())


if __name__ == "__main__":
  main()
