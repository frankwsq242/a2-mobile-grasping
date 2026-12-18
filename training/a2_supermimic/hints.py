"""Terrain hints for the student: a few numbers about the ground ahead, with a confidence, from the elevation map.

The blind student only notices a step when a foot hits the riser; at 17.7 cm it climbs 0.48 m where the teacher
(77-point scan) climbs 0.73 m. A hint tells it a little about the ground ahead, the way a LiDAR elevation map on
the robot would, together with how much to trust it:

- ``profile``: ground height ahead of the base minus the ground under it (m, + = higher), at PROFILE_X along the
  heading, then the confidence c (11 values).
- ``stairs``: step features, then c (6 values): p_stairs (an edge >= EDGE_MIN within the look-ahead), distance and
  rise of the first edge, of the second edge (distance clipped to LOOKAHEAD, rise 0 when there is none).

Truth comes from the training height field. What the robot will get is worse, so the hint is corrupted by a
confidence c in [0, 1], redrawn per env every segment (~1 s): the error grows as c falls (height noise, distance
noise, a constant offset), with probability (1 - c) * WRONG_MAX the segment reports a wrong scene (a missed step or
a phantom one), and every hint is LAG 0-100 ms old. With probability MASK the hint is off (c = 0, neutral values):
the student must then walk as a blind one. It learns how far to trust each c; on the robot c must be calibrated to
the same meaning (measured error vs c on recorded data), or a high c on a wrong hint does harm.

Evaluation modes: ``clean`` (truth, c = 1), ``train`` (the training corruption), ``masked`` (always off),
``wrong`` (c = 0.95 but always a wrong scene: the fault test).
"""
from __future__ import annotations

import torch

from a2_supermimic import terrain as tr

PROFILE_X = tuple(0.15 * (i + 1) for i in range(10))  # m ahead of the base along the heading
FINE_DX = 0.05
LOOKAHEAD = 1.5
FINE_X = tuple(FINE_DX * (i + 1) for i in range(int(LOOKAHEAD / FINE_DX)))
EDGE_MIN = 0.04  # m: a change of ground height between two fine samples that counts as a step edge
HEIGHT_CLIP = 0.6
SEGMENT_STEPS = 50  # control steps (1 s) between confidence redraws
MASK = 0.2
WRONG_MAX = 0.4
LAG_MAX = 5  # control steps (100 ms)
DIMS = {"none": 0, "profile": len(PROFILE_X) + 1, "stairs": 6}


def _heights(env, xs: tuple[float, ...]) -> torch.Tensor:
  """Ground at xs ahead along the heading minus the ground under the base, (N, len(xs))."""
  field = getattr(env, "a2_field", None)
  d = env.scene["robot"].data
  base = d.root_link_pos_w[:, :2]
  yaw = d.heading_w
  x = torch.tensor(xs, device=base.device)
  pts = torch.stack([base[:, None, 0] + yaw.cos()[:, None] * x, base[:, None, 1] + yaw.sin()[:, None] * x], -1)
  return (tr.ground(pts, field) - tr.ground(base, field).unsqueeze(-1)).clamp(-HEIGHT_CLIP, HEIGHT_CLIP)


def _edges(h: torch.Tensor):
  """First two step edges in a fine profile h (N, F): (p, d1, r1, d2, r2)."""
  N, F = h.shape
  prev = torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)
  dh = h - prev
  is_edge = dh.abs() > EDGE_MIN
  x = torch.tensor(FINE_X, device=h.device).expand(N, F)
  big = torch.full_like(x, LOOKAHEAD)
  xe = torch.where(is_edge, x, big)
  d1, i1 = xe.min(1)
  has1 = d1 < LOOKAHEAD
  r1 = torch.where(has1, dh.gather(1, i1[:, None])[:, 0], torch.zeros_like(d1))
  xe2 = torch.where(x > d1[:, None] + FINE_DX * 1.5, xe, big)  # the next edge, not the same riser
  d2, i2 = xe2.min(1)
  has2 = d2 < LOOKAHEAD
  r2 = torch.where(has2, dh.gather(1, i2[:, None])[:, 0], torch.zeros_like(d2))
  return has1.float(), d1, r1, d2, r2


def neutral(kind: str, n: int, device) -> torch.Tensor:
  """The 'no information' hint (c = 0)."""
  if kind == "profile":
    return torch.zeros(n, DIMS[kind], device=device)
  return torch.tensor([0.0, LOOKAHEAD, 0.0, LOOKAHEAD, 0.0, 0.0], device=device).expand(n, 6).clone()


class TerrainHint:
  def __init__(self, kind: str, num_envs: int, device, mode: str = "train", seed: int = 0):
    assert kind in ("profile", "stairs") and mode in ("clean", "train", "masked", "wrong")
    self.kind, self.n, self.dev, self.mode = kind, num_envs, device, mode
    self.g = torch.Generator(device=device).manual_seed(seed + 99)
    self.buf = neutral(kind, num_envs, device).unsqueeze(0).repeat(LAG_MAX + 1, 1, 1)  # newest last
    self.step = 0
    self._draw(torch.ones(num_envs, dtype=torch.bool, device=device))

  def _rand(self, *shape):
    return torch.rand(*shape, device=self.dev, generator=self.g)

  def _draw(self, ids: torch.Tensor) -> None:
    """New segment for envs ids (bool mask): confidence, mask, wrong scene, lag, offsets."""
    n = self.n
    if not hasattr(self, "c"):
      self.c = torch.ones(n, device=self.dev)
      self.masked = torch.zeros(n, dtype=torch.bool, device=self.dev)
      self.wrong = torch.zeros(n, dtype=torch.bool, device=self.dev)
      self.lag = torch.zeros(n, dtype=torch.long, device=self.dev)
      self.offset = torch.zeros(n, device=self.dev)
      self.fake_d = torch.full((n,), 0.5, device=self.dev)
      self.fake_r = torch.zeros(n, device=self.dev)
    c = self._rand(n)
    masked = self._rand(n) < MASK
    wrong = self._rand(n) < (1 - c) * WRONG_MAX
    lag = (self._rand(n) * (LAG_MAX + 1)).long().clamp(max=LAG_MAX)
    if self.mode == "clean":
      c, masked, wrong, lag = torch.ones(n, device=self.dev), torch.zeros_like(masked), torch.zeros_like(wrong), lag * 0
    elif self.mode == "masked":
      masked = torch.ones_like(masked)
    elif self.mode == "wrong":
      c, masked, wrong = torch.full((n,), 0.95, device=self.dev), torch.zeros_like(masked), torch.ones_like(wrong)
    self.c = torch.where(ids, c, self.c)
    self.masked = torch.where(ids, masked, self.masked)
    self.wrong = torch.where(ids, wrong, self.wrong)
    self.lag = torch.where(ids, lag, self.lag)
    self.offset = torch.where(ids, (self._rand(n) * 2 - 1) * 0.08 * (1 - self.c), self.offset)
    self.fake_d = torch.where(ids, 0.2 + self._rand(n) * 1.2, self.fake_d)
    self.fake_r = torch.where(ids, (self._rand(n) * 2 - 1) * 0.2, self.fake_r)

  def reset(self, done: torch.Tensor) -> None:
    if done.any():
      self._draw(done)
      self.buf[:, done] = neutral(self.kind, int(done.sum()), self.dev)

  def __call__(self, env) -> torch.Tensor:
    """This control step's hint (N, DIMS[kind])."""
    self.step += 1
    if self.step % SEGMENT_STEPS == 0:
      self._draw(self._rand(self.n) < 0.5)  # half the envs redraw each second
    c = self.c
    noise = 0.01 + 0.10 * (1 - c)
    if self.kind == "profile":
      h = _heights(env, PROFILE_X)
      # wrong scene: a phantom step (or a missed one: the profile flattened)
      phantom = torch.where(torch.tensor(PROFILE_X, device=self.dev)[None] > self.fake_d[:, None],
                            self.fake_r[:, None], torch.zeros_like(h))
      wrong_h = torch.where((self.fake_r > 0)[:, None], phantom, h * 0.0)
      h = torch.where(self.wrong[:, None], wrong_h, h)
      h = h + self.offset[:, None] + torch.randn(h.shape, device=self.dev, generator=self.g) * noise[:, None]
      hint = torch.cat([h, c[:, None]], 1)
    else:
      p, d1, r1, d2, r2 = _edges(_heights(env, FINE_X))
      # wrong scene: no stairs when there are, or a phantom edge when there are none
      fp = (p < 0.5).float()
      p = torch.where(self.wrong, fp, p)
      d1 = torch.where(self.wrong, torch.where(fp > 0, self.fake_d, torch.full_like(d1, LOOKAHEAD)), d1)
      r1 = torch.where(self.wrong, torch.where(fp > 0, self.fake_r, torch.zeros_like(r1)), r1)
      d2 = torch.where(self.wrong, torch.full_like(d2, LOOKAHEAD), d2)
      r2 = torch.where(self.wrong, torch.zeros_like(r2), r2)
      dn = (0.02 + 0.3 * (1 - c))
      rnd = lambda: torch.randn(self.n, device=self.dev, generator=self.g)  # noqa: E731
      d1 = (d1 + rnd() * dn).clamp(0, LOOKAHEAD)
      d2 = (d2 + rnd() * dn).clamp(0, LOOKAHEAD)
      r1 = r1 + rnd() * noise + self.offset
      r2 = r2 + rnd() * noise + self.offset
      hint = torch.stack([p, d1, r1, d2, r2, c], 1)
    hint = torch.where(self.masked[:, None], neutral(self.kind, self.n, self.dev), hint)
    self.buf = torch.cat([self.buf[1:], hint[None]], 0)
    idx = (LAG_MAX - self.lag)  # newest is at LAG_MAX
    return self.buf[idx, torch.arange(self.n, device=self.dev)]
