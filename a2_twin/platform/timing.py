"""Keeping the twin honest about time: the stack's own compute time, and a real-time mode.

A lockstep simulation waits for the stack, so a planner that takes 300 ms costs nothing in simulated time,
while the real robot keeps walking on the old command for those 300 ms. Two remedies:

``ComputeAccounting`` (default, lockstep): the wall time the stack spends between getting control back from
``step()`` and sending its command is measured, scaled to the target computer (``scale``: e.g. 3.0 if the
Jetson is 3x slower than this PC; measure it there), and charged to simulated time: the command takes effect
that much later, and the next ``step()`` does not return before the stack would have finished on the robot.
Catches: a slow planner, a planner whose cost grows with the map.

``RealtimePacer`` (real-time mode): the simulation is paced to the wall clock and the stack runs concurrently
(threads or another process), so callbacks, locks and queues behave as on the robot. Needs a twin that reaches
real time (cameras off or small). Catches: races, stale data from backed-up queues, blocking calls.
"""
from __future__ import annotations

import time
from typing import Callable, List, Optional


class ComputeAccounting:
    def __init__(self, scale: float = 1.0, fixed: Optional[float] = None,
                 clock: Callable[[], float] = time.perf_counter):
        """``scale`` 0 switches it off (commands act immediately); ``fixed`` charges a constant time instead of
        measuring (reproducible runs)."""
        self.scale, self.fixed, self.clock = scale, fixed, clock
        self._wall = None
        self._t = 0.0
        self.busy_until = 0.0  # sim time before which the stack is still 'computing'
        self.charged: List[float] = []

    def released(self, t_sim: float) -> None:
        """``step()`` returned at sim time ``t_sim``: the stack has control from now."""
        self._wall, self._t = self.clock(), t_sim

    def command_time(self, t_sim: float) -> float:
        """The sim time at which a command sent now takes effect (also extends ``busy_until``)."""
        if self.scale <= 0 or self._wall is None:
            return t_sim
        c = self.fixed if self.fixed is not None else (self.clock() - self._wall) * self.scale
        self.charged.append(c)
        self.busy_until = max(self.busy_until, self._t + c)
        return max(t_sim, self._t + c)

    def stats(self) -> dict:
        if not self.charged:
            return {"scale": self.scale, "n": 0}
        s = sorted(self.charged)
        pick = lambda q: round(1000 * s[min(len(s) - 1, int(q * len(s)))], 1)  # noqa: E731
        return {"scale": self.scale, "n": len(s), "ms_p50": pick(0.5), "ms_p95": pick(0.95), "ms_max": round(1000 * s[-1], 1)}


class RealtimePacer:
    """Holds the simulation to the wall clock; reports when it cannot keep up."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter, sleep: Callable[[float], None] = time.sleep):
        self.clock, self.sleep = clock, sleep
        self.start = None
        self.max_lag = 0.0
        self.behind_steps = 0

    def wait(self, t_sim: float) -> float:
        """Call after advancing to ``t_sim``: sleeps until the wall clock catches up. Returns the lag (s, > 0
        when the simulation is slower than real time)."""
        now = self.clock()
        if self.start is None:
            self.start = now - t_sim
        lag = (now - self.start) - t_sim
        if lag < 0:
            self.sleep(-lag)
        else:
            self.max_lag = max(self.max_lag, lag)
            if lag > 0.005:
                self.behind_steps += 1
        return lag

    def stats(self, t_sim: float) -> dict:
        wall = self.clock() - self.start if self.start is not None else 0.0
        return {"real_time_factor": round(t_sim / wall, 3) if wall > 0 else None, "max_lag_s": round(self.max_lag, 3),
                "steps_behind": self.behind_steps}
