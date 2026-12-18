"""Fixed-size per-env replay buffer and rare-event window archive (from go2-supermimic supermimic/buffer.py,
MIT; the ball-generator state is replaced by the A2 task state: velocity command (3) + episode clock (1) + height-scan bias (1)).

Each slot stores the state *before* the action and the executed (noisy) action. The next state is the
following slot of the same env unless `done` is set.
"""

from __future__ import annotations

import torch

from a2_supermimic import state as st
from a2_supermimic.terrain import SCAN_POINTS

TASK_DIM = st.CMD_DIM + 2  # command, episode clock, height-scan bias


class ReplayBuffer:
  def __init__(self, num_envs: int, length: int, obs_dim: int, device: str):
    self.n, self.L, self.device = num_envs, length, device
    f = lambda *shape: torch.zeros(num_envs, length, *shape, device=device)  # noqa: E731
    self.s = f(st.STATE_DIM)
    self.pose = f(3)
    self.a = f(st.NUM_JOINTS)
    self.a_prev = f(st.NUM_JOINTS)
    self.obs = torch.zeros(num_envs, length, obs_dim, device=device, dtype=torch.float16)
    self.relief = torch.zeros(num_envs, length, SCAN_POINTS, device=device, dtype=torch.float16)
    self.task = f(TASK_DIM)
    self.done = f()
    self.ptr = 0
    self.size = 0

  def add(self, s, pose, a, a_prev, obs, task, done, relief) -> None:
    i = self.ptr
    self.s[:, i], self.pose[:, i], self.a[:, i], self.a_prev[:, i] = s, pose, a, a_prev
    self.relief[:, i] = relief.half()
    self.obs[:, i], self.task[:, i], self.done[:, i] = obs.half(), task, done.float()
    self.ptr = (self.ptr + 1) % self.L
    self.size = min(self.size + 1, self.L)

  def _phys(self, logical: torch.Tensor) -> torch.Tensor:
    start = (self.ptr - self.size) % self.L
    return (start + logical) % self.L

  def sample_windows(self, batch: int, k: int):
    """Random k-step windows: (env_ids, slot indices (B, k+1), valid (B, k))."""
    assert self.size > k + 1, "buffer too small for windows"
    env = torch.randint(0, self.n, (batch,), device=self.device)
    t0 = torch.randint(0, self.size - k, (batch,), device=self.device)
    idx = self._phys(t0.unsqueeze(-1) + torch.arange(k + 1, device=self.device))
    done = self.done[env.unsqueeze(-1), idx[:, :k]]
    valid = torch.cumprod(1.0 - done, dim=1)
    return env, idx, valid

  def sample_states(self, batch: int):
    env = torch.randint(0, self.n, (batch,), device=self.device)
    t = self._phys(torch.randint(0, self.size, (batch,), device=self.device))
    return env, t


WINDOW_KEYS = ("s", "pose", "a", "a_prev", "xi", "valid", "relief")


class WindowArchive:
  """Ring store of k-step windows with rare events (contact changes, flight, falls), kept for a long time."""

  def __init__(self, capacity: int, k: int, context_dim: int, device: str):
    self.cap, self.device = capacity, device
    z = lambda *shape: torch.zeros(capacity, *shape, device=device)  # noqa: E731
    self.data = {
      "s": z(k + 1, st.STATE_DIM), "pose": z(k + 1, 3), "a": z(k, st.NUM_JOINTS),
      "a_prev": z(k, st.NUM_JOINTS), "xi": z(context_dim), "valid": z(k),
      "relief": torch.zeros(capacity, k, SCAN_POINTS, device=device, dtype=torch.float16),
    }
    self.ptr = 0
    self.size = 0

  def add(self, windows: dict[str, torch.Tensor]) -> None:
    n = windows["s"].shape[0]
    if n == 0:
      return
    n = min(n, self.cap)
    idx = (self.ptr + torch.arange(n, device=self.device)) % self.cap
    for k in WINDOW_KEYS:
      self.data[k][idx] = windows[k][:n]
    self.ptr = (self.ptr + n) % self.cap
    self.size = min(self.size + n, self.cap)

  def sample(self, batch: int) -> dict[str, torch.Tensor]:
    idx = torch.randint(0, self.size, (batch,), device=self.device)
    return {k: v[idx] for k, v in self.data.items()}
